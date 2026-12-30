"""Configuration-driven UFACTORY packaging showcase physics execution.

Build a robot-specific movable-gripper scene, physically grasp a red block,
and drop it into the configured open cardboard box.

Usage:
    export NUMBA_CACHE_DIR=~/.cache/numba
    # Windows PowerShell: $env:NUMBA_CACHE_DIR="$env:USERPROFILE\\.cache\\numba"
    ufactory-packaging-showcase --robot xarm6 --mode sim
    ufactory-packaging-showcase --robot lite6 --mode sim --cycles 3
    # Without a Genesis-supported GPU:
    ufactory-packaging-showcase --robot xarm6 --mode sim --backend cpu
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ufactory.config import load_runtime_config, runtime_config_dict
from ufactory.config.loader import config_sha256
from ufactory.config.models import ROBOTIQ_2F_85_PHYSICS_PROFILE, ROBOTIQ_2F_140_PHYSICS_PROFILE
from ufactory.grippers import create_gripper_adapter
from ufactory.kinematics.genesis import solve_home_ik
from ufactory.manipulation.packaging.core import build_packaging_program, packaging_layout
from ufactory.manipulation.packaging.scene import (
    FINGER_FRICTION_MU,
    HOME_RPY_DEG,
    ROBOT_BASE_YAW_DEG,
    build_packaging_scene,
    make_layout,
    resolve_packaging_base_urdf,
)
from ufactory.robots.capabilities import (
    find_end_effector_capability,
    is_calibrated_adaptive_gripper,
    simulation_section_for_gripper,
)
from ufactory.robots.runtime import get_robot_runtime_profile
from ufactory.simulation import (
    G2_PHYSICS_PROFILE,
    GenesisRuntimeManager,
)
from ufactory.simulation.compat import require_genesis_capabilities
from ufactory.trajectory.ik import compile_cartesian_program_to_joint_stream
from ufactory.trajectory.scene import TrajSceneContext, resolve_gripper_control_params
from ufactory.trajectory.sim_executor import SimReport, controller_not_ready_error, replay_sim
from ufactory.visualization.viewer import start_deferred_viewer

if TYPE_CHECKING:
    import torch


def __getattr__(name: str) -> Any:
    if name == "gs":
        import genesis as gs_mod

        globals()["gs"] = gs_mod
        return gs_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _genesis() -> Any:
    existing = globals().get("gs")
    return existing if existing is not None else __getattr__("gs")


SIM_DT = 1.0 / 250.0
SETTLE_STEPS = 200


@dataclass
class ShowcaseRobotCtx:
    ik_link: object
    left_finger: object
    right_finger: object
    arm_dof_idx: list[int]
    gripper_dof_idx: list[int]
    all_gripper_dof_idx: list[int]
    down_quat: torch.Tensor
    home_pos: list[float]
    home_qpos_saved: torch.Tensor
    finger_z_offset: float = 0.0
    grasp_drive: float = 0.0
    gripper_open_drive: float = 0.0
    gripper_open_dof_idx: list[int] | None = None
    gripper_initial_open_dof_idx: list[int] | None = None
    gripper_initial_open_clearance_m: float = 0.0
    home_settle_steps: int = SETTLE_STEPS
    sim_gripper: object | None = None
    g2_controller: object | None = None
    robotiq_controller: object | None = None
    sim_dt: float = SIM_DT
    arm_controller: object | None = None
    arm_servo: object | None = None
    arm_feedforward: bool = False
    arm_collision_monitor: object | None = None
    arm_torque_adapter: object | None = None
    left_contact_sensor: object | None = None
    right_contact_sensor: object | None = None
    kinematics_yaml_path: str | None = None
    calibration_sha256: str | None = None


def _resolve_sim_robot_model(config: Any, calibration: Path | None) -> tuple[Path, str, str | None]:
    from ufactory.manipulation.commands import model_and_hashes

    base_urdf = Path(resolve_packaging_base_urdf(config))
    urdf_path, _urdf_hash, calibration_hash = model_and_hashes(
        config,
        calibration,
        None,
        base_urdf=base_urdf,
    )
    yaml_path = None if calibration is None else str(Path(calibration).expanduser().resolve())
    return urdf_path, calibration_hash, yaml_path


def _scale_steps(steps: int, speed: float) -> int:
    return max(1, int(round(steps / max(0.25, speed))))


def _world_home(layout) -> list[float]:
    rx, ry = layout.robot_xy
    bx, by, bz = layout.home_position_base
    yaw = math.radians(ROBOT_BASE_YAW_DEG)
    c, s = math.cos(yaw), math.sin(yaw)
    wx = bx * c - by * s
    wy = bx * s + by * c
    return [rx + wx, ry + wy, layout.table_top_z + bz]


def _world_down_quat() -> torch.Tensor:
    """TCP RPY in base frame → world quat (accounts for ROBOT_BASE_YAW_DEG)."""
    import torch
    from genesis.utils.geom import transform_quat_by_quat, xyz_to_quat

    gs = _genesis()
    base_yaw_quat = xyz_to_quat(
        torch.tensor([[0.0, 0.0, ROBOT_BASE_YAW_DEG]], device=gs.device, dtype=gs.tc_float),
        rpy=True,
        degrees=True,
    )
    tcp_base_quat = xyz_to_quat(
        torch.tensor([list(HOME_RPY_DEG)], device=gs.device, dtype=gs.tc_float),
        rpy=True,
        degrees=True,
    )
    return transform_quat_by_quat(tcp_base_quat, base_yaw_quat)


def _setup_robot(
    robot,
    layout,
    config,
    *,
    calibrated_g2: bool = True,
    dynamics_profile: str | None = None,
):
    gripper = config.gripper
    if gripper is None:
        raise RuntimeError(f"{config.robot.key} packaging showcase requires a configured gripper")
    import torch

    from ufactory.simulation import JointServoDrive

    gs = _genesis()
    ik_link = robot.get_link(config.robot.ee_link)
    left_finger = robot.get_link(gripper.finger_link_names[0])
    right_finger = robot.get_link(gripper.finger_link_names[1])
    left_finger.set_friction(float(FINGER_FRICTION_MU))
    right_finger.set_friction(float(FINGER_FRICTION_MU))

    arm_dof_idx = [robot.get_joint(name).dofs_idx_local[0] for name in config.robot.joint_names]
    gripper_dof_idx = [robot.get_joint(gripper.drive_joint).dofs_idx_local[0]]
    all_gripper_dof_idx = [robot.get_joint(name).dofs_idx_local[0] for name in gripper.all_joint_names]
    opening_gripper_dof_idx = (
        list(gripper_dof_idx)
        if calibrated_g2 or not is_calibrated_adaptive_gripper(gripper.adapter)
        else [gripper_dof_idx[0], all_gripper_dof_idx[3]]
    )
    JointServoDrive.configure_entity(
        robot,
        arm_dof_idx,
        runtime_profile=config,
        dynamics_profile=dynamics_profile,
    )
    robot.set_dofs_kp(
        torch.full((len(opening_gripper_dof_idx),), gripper.kp, device=gs.device, dtype=gs.tc_float),
        opening_gripper_dof_idx,
    )
    robot.set_dofs_kv(
        torch.full((len(opening_gripper_dof_idx),), gripper.kv, device=gs.device, dtype=gs.tc_float),
        opening_gripper_dof_idx,
    )
    robot.set_dofs_force_range(
        torch.full((len(opening_gripper_dof_idx),), gripper.force_lower_n, device=gs.device, dtype=gs.tc_float),
        torch.full((len(opening_gripper_dof_idx),), gripper.force_upper_n, device=gs.device, dtype=gs.tc_float),
        opening_gripper_dof_idx,
    )
    n_grip = len(all_gripper_dof_idx)
    robot.set_dofs_damping(
        torch.full((n_grip,), gripper.damping, device=gs.device, dtype=gs.tc_float),
        all_gripper_dof_idx,
    )
    robot.set_dofs_frictionloss(
        torch.full((n_grip,), gripper.frictionloss, device=gs.device, dtype=gs.tc_float),
        all_gripper_dof_idx,
    )

    cap = find_end_effector_capability(gripper.adapter)
    backend_kind = cap.contact_collision_backend if cap is not None else None
    if calibrated_g2 and backend_kind == "g2":
        from ufactory.simulation.g2_adapter import configure_g2_drive

        configure_g2_drive(
            robot,
            kp=gripper.kp,
            kv=gripper.kv,
            damping=gripper.damping,
            frictionloss=gripper.frictionloss,
        )
    elif calibrated_g2 and backend_kind == "robotiq":
        from ufactory.simulation.robotiq_adapter import configure_robotiq_drive

        configure_robotiq_drive(
            robot,
            gripper.adapter,
            kp=gripper.kp,
            kv=gripper.kv,
            damping=gripper.damping,
            frictionloss=gripper.frictionloss,
        )
    elif gripper.adapter == "lite6":
        from ufactory.grippers.lite6 import configure_lite6_gripper_drive

        configure_lite6_gripper_drive(
            robot,
            gripper_dof_idx,
            all_gripper_dof_idx,
            kp=gripper.kp,
            kv=gripper.kv,
            force_lower_n=gripper.force_lower_n,
            force_upper_n=gripper.force_upper_n,
            damping=gripper.damping,
            frictionloss=gripper.frictionloss,
        )
    down_quat = _world_down_quat()

    return ik_link, left_finger, right_finger, arm_dof_idx, gripper_dof_idx, all_gripper_dof_idx, down_quat


def _init_home_qpos(
    robot,
    ik_link,
    arm_dof_idx,
    all_gripper_dof_idx,
    down_quat,
    home_pos,
    *,
    gripper_open_drive: float,
    arm_controller=None,
    target_pos_base=None,
    default_qpos_rad=None,
):
    import torch

    gs = _genesis()
    home_link6_pos = torch.tensor([home_pos], device=gs.device, dtype=gs.tc_float)
    init_qpos = torch.zeros(1, robot.n_dofs, device=gs.device, dtype=gs.tc_float)
    home_qpos_result = solve_home_ik(
        robot,
        ik_link,
        home_link6_pos,
        down_quat,
        arm_dof_idx=arm_dof_idx,
        init_qpos=init_qpos,
        arm_controller=arm_controller,
        target_pos_base=target_pos_base,
        default_qpos_rad=default_qpos_rad,
    )
    for i, idx in enumerate(arm_dof_idx):
        init_qpos[:, idx] = home_qpos_result[0, arm_dof_idx[i]]
    for idx in all_gripper_dof_idx:
        init_qpos[:, idx] = gripper_open_drive
    robot.set_qpos(init_qpos)
    return init_qpos.clone()


def _measure_finger_offset(ik_link, left_finger, right_finger):
    link6_pos = ik_link.get_pos()[0]
    fc_pos = ((left_finger.get_pos() + right_finger.get_pos()) / 2)[0]
    return (link6_pos[2] - fc_pos[2]).item()


def init_showcase_robot(
    robot,
    layout,
    scene,
    *,
    runtime_config=None,
    calibrated_g2: bool = True,
    arm_servo_delay: bool = False,
    arm_servo_integral: bool = True,
    arm_feedforward: bool = False,
    dynamics_profile: str | None = None,
    collision_sensitivity: int = 0,
    collision_rebound: bool = False,
    kinematics_yaml_path: str | None = None,
    calibration_sha256: str | None = None,
) -> ShowcaseRobotCtx:
    """Apply PD gains, set home qpos via IK, and prime finger geometry."""
    if isinstance(collision_sensitivity, bool) or not isinstance(collision_sensitivity, int):
        raise ValueError("collision_sensitivity must be an integer in [0, 5]")
    if not (0 <= collision_sensitivity <= 5):
        raise ValueError(f"collision_sensitivity must lie in [0, 5], got {collision_sensitivity}")
    if not isinstance(collision_rebound, bool):
        raise TypeError("collision_rebound must be a bool")
    from ufactory.simulation import JointServoDrive, build_arm_torque_adapter, reset_arm_servo

    gs = _genesis()
    config = runtime_config or load_runtime_config(layout.robot_key, task="packaging_showcase")
    resolved_dynamics_profile = dynamics_profile or config.arm.dynamics_profile
    task_layout = packaging_layout(config)
    gripper = config.gripper
    if gripper is None:
        raise RuntimeError(f"{config.robot.key} packaging showcase requires a configured gripper")
    ik_link, left_finger, right_finger, arm_dof_idx, gripper_dof_idx, all_gripper_dof_idx, down_quat = _setup_robot(
        robot,
        layout,
        config,
        calibrated_g2=calibrated_g2,
        dynamics_profile=resolved_dynamics_profile,
    )
    from ufactory.robots.capabilities import GripperActuationKind
    from ufactory.simulation.g2_adapter import G2GenesisController
    from ufactory.simulation.g2_model import G2Model
    from ufactory.simulation.pneumatic_gripper import Lite6PneumaticSimGripper
    from ufactory.simulation.robotiq_adapter import RobotiqGenesisController
    from ufactory.simulation.robotiq_model import RobotiqModel

    cap = find_end_effector_capability(gripper.adapter)
    backend_kind = cap.contact_collision_backend if cap is not None else None
    is_g2 = bool(calibrated_g2 and backend_kind == "g2")
    is_robotiq = bool(calibrated_g2 and backend_kind == "robotiq")
    if is_g2:
        open_drive = G2Model.load().linkage.drive_for_gap_m(gripper.open_gap_m)
    elif is_robotiq:
        open_drive = RobotiqModel.load(gripper.adapter).linkage.drive_for_gap_m(gripper.open_gap_m)
    else:
        open_drive = float(gripper.open_drive)
    home_pos = _world_home(layout)
    home_pos_base = (
        float(layout.home_position_base[0]),
        float(layout.home_position_base[1]),
        float(layout.home_position_base[2]),
    )
    urdf_model_path = getattr(robot, "_ufactory_model_path", "")
    arm_controller = None
    if urdf_model_path:
        from ufactory.control import ArmController

        arm_controller = ArmController.from_robot(
            config.robot.key,
            urdf_path=urdf_model_path,
            servo_rate_hz=float(config.motion.rate_hz),
            has_ft_sensor=bool(getattr(config.robot, "has_ft_sensor", False)),
            allow_approx_motion=bool(config.motion.allow_approx_motion),
            dynamics_profile=resolved_dynamics_profile,
        )
    home_qpos_saved = _init_home_qpos(
        robot,
        ik_link,
        arm_dof_idx,
        all_gripper_dof_idx,
        down_quat,
        home_pos,
        gripper_open_drive=open_drive,
        arm_controller=arm_controller,
        target_pos_base=home_pos_base,
        default_qpos_rad=config.arm.default_qpos_rad,
    )
    scene.step()
    finger_z_offset = _measure_finger_offset(ik_link, left_finger, right_finger)
    grasp_drive = create_gripper_adapter(gripper).gap_to_drive(task_layout.grasp_gap_m)

    adapter = (
        G2GenesisController(robot, left_finger, right_finger, axis_link=ik_link, kp=gripper.kp, kv=gripper.kv)
        if is_g2
        else None
    )
    robotiq_adapter = (
        RobotiqGenesisController(
            robot,
            left_finger,
            right_finger,
            variant=gripper.adapter,
            axis_link=ik_link,
            kp=gripper.kp,
            kv=gripper.kv,
        )
        if is_robotiq
        else None
    )
    left_contact_sensor, right_contact_sensor = getattr(robot, "_ufactory_finger_contact_sensors", (None, None))
    sim_gripper: object | None = adapter or robotiq_adapter
    if sim_gripper is None and cap is not None and cap.actuation_kind is GripperActuationKind.PNEUMATIC_BINARY:
        sim_gripper = Lite6PneumaticSimGripper(
            robot,
            gripper_dof_idx,
            all_gripper_dof_idx,
            left_finger=left_finger,
            right_finger=right_finger,
            left_contact_sensor=left_contact_sensor,
            right_contact_sensor=right_contact_sensor,
            open_pos=float(gripper.open_drive),
            close_pos=float(gripper.closed_drive),
            open_gap_m=float(gripper.open_gap_m),
            closed_gap_m=float(gripper.closed_gap_m),
            open_dof_idx=list(all_gripper_dof_idx),
        )
    arm_servo = JointServoDrive.from_runtime_profile(
        config,
        enable_delay=bool(arm_servo_delay),
        enable_integral=bool(arm_servo_integral),
        num_envs=1,
        device=gs.device,
        dtype=gs.tc_float,
    )
    reset_arm_servo(arm_servo, home_qpos_saved[0, arm_dof_idx], arm_controller=arm_controller)
    arm_collision_monitor = None
    if collision_sensitivity > 0:
        if arm_controller is None:
            raise RuntimeError("collision_sensitivity > 0 requires a robot URDF and ArmController")
        from ufactory.simulation import ArmCollisionMonitor, ArmCollisionMonitorConfig

        arm_collision_monitor = ArmCollisionMonitor(
            robot,
            arm_dof_idx,
            arm_controller,
            ArmCollisionMonitorConfig(
                sensitivity=int(collision_sensitivity),
                rebound_enabled=bool(collision_rebound),
            ),
        )
    arm_torque_adapter = build_arm_torque_adapter(robot, arm_dof_idx, arm_controller)
    return ShowcaseRobotCtx(
        ik_link=ik_link,
        left_finger=left_finger,
        right_finger=right_finger,
        arm_dof_idx=arm_dof_idx,
        gripper_dof_idx=gripper_dof_idx,
        all_gripper_dof_idx=all_gripper_dof_idx,
        down_quat=down_quat,
        home_pos=home_pos,
        home_qpos_saved=home_qpos_saved,
        finger_z_offset=finger_z_offset,
        grasp_drive=grasp_drive,
        gripper_open_drive=open_drive,
        gripper_open_dof_idx=list(gripper_dof_idx),
        gripper_initial_open_dof_idx=[],
        gripper_initial_open_clearance_m=0.0,
        sim_gripper=sim_gripper,
        g2_controller=adapter,
        robotiq_controller=robotiq_adapter,
        home_settle_steps=max(1, int(round(task_layout.simulation_home_settle_s * config.simulation.rate_hz))),
        sim_dt=1.0 / float(config.simulation.rate_hz),
        arm_controller=arm_controller,
        arm_servo=arm_servo,
        arm_feedforward=bool(arm_feedforward),
        arm_collision_monitor=arm_collision_monitor,
        arm_torque_adapter=arm_torque_adapter,
        left_contact_sensor=left_contact_sensor,
        right_contact_sensor=right_contact_sensor,
        kinematics_yaml_path=kinematics_yaml_path,
        calibration_sha256=calibration_sha256,
    )


def _ensure_packaging_controller_ready(ctx: ShowcaseRobotCtx, *, robot: Any | None = None) -> None:
    monitor = getattr(ctx, "arm_collision_monitor", None)
    effective_ctrl = getattr(ctx, "arm_controller", None) or getattr(monitor, "arm_controller", None)
    blocked = controller_not_ready_error(effective_ctrl)
    if blocked is not None:
        _code, msg = blocked
        arm_servo = getattr(ctx, "arm_servo", None)
        if monitor is not None:
            monitor.hold_stopped(arm_servo=arm_servo)
        elif robot is not None:
            from ufactory.simulation.collision_monitor import hold_arm_stopped

            hold_arm_stopped(
                robot,
                ctx.arm_dof_idx,
                arm_servo=arm_servo,
                arm_controller=effective_ctrl,
            )
        raise RuntimeError(msg)


def hold_robot_home(robot, scene, ctx: ShowcaseRobotCtx, *, steps: int = 1) -> None:
    _ensure_packaging_controller_ready(ctx, robot=robot)
    import torch

    from ufactory.simulation import step_arm_servo

    gs = _genesis()
    target_qpos = ctx.home_qpos_saved
    gripper_open = torch.full((1, 1), ctx.gripper_open_drive, device=gs.device, dtype=gs.tc_float)
    step_dt = float(getattr(ctx, "sim_dt", SIM_DT))
    arm_servo = getattr(ctx, "arm_servo", None)
    arm_controller = getattr(ctx, "arm_controller", None)
    arm_feedforward = bool(getattr(ctx, "arm_feedforward", False))
    arm_collision_monitor = getattr(ctx, "arm_collision_monitor", None)
    zero_qd = np.zeros(len(ctx.arm_dof_idx), dtype=np.float64)
    from ufactory.simulation.gripper_protocol import GripperSetpointCommand
    from ufactory.simulation.linkage_gripper import LinkageGenesisController

    sim_gripper = getattr(ctx, "sim_gripper", None) or ctx.g2_controller or ctx.robotiq_controller
    if isinstance(sim_gripper, LinkageGenesisController):
        sim_gripper.send_command(GripperSetpointCommand(gap_mm=sim_gripper.open_gap_mm))
    for step_idx in range(steps):
        _ensure_packaging_controller_ready(ctx, robot=robot)
        step_arm_servo(
            robot,
            ctx.arm_dof_idx,
            target_qpos[:, ctx.arm_dof_idx],
            dt_s=step_dt,
            arm_servo=arm_servo,
            target_qd=zero_qd,
            arm_controller=arm_controller,
            enable_feedforward=arm_feedforward,
        )
        if isinstance(sim_gripper, LinkageGenesisController):
            sim_gripper.apply(step_dt)
        elif ctx.gripper_dof_idx:
            robot.control_dofs_position(gripper_open, ctx.gripper_dof_idx)
        scene.step()
        if arm_collision_monitor is not None:
            arm_collision_monitor.observe_and_raise(
                scene,
                dt_s=step_dt,
                arm_servo=arm_servo,
                arm_feedforward=arm_feedforward,
                phase="hold-home",
                tick=step_idx,
                substep=1,
                substeps_per_tick=1,
                substep_dt_s=step_dt,
            )
        else:
            _ensure_packaging_controller_ready(ctx, robot=robot)


def _reset_block(block, layout) -> None:
    import torch

    gs = _genesis()
    pos = torch.tensor(
        [[layout.obj_spawn_xy[0], layout.obj_spawn_xy[1], layout.table_top_z + layout.obj_spawn_center_z]],
        device=gs.device,
        dtype=gs.tc_float,
    )
    block.set_pos(pos, zero_velocity=True)
    block.set_quat(
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=gs.device, dtype=gs.tc_float),
        zero_velocity=True,
    )


def prepare_packaging_cycle(
    scene,
    robot,
    block,
    layout,
    ctx: ShowcaseRobotCtx,
    *,
    speed: float = 1.0,
) -> None:
    """Restore the cube and passive release joint, then settle at home."""
    _ensure_packaging_controller_ready(ctx, robot=robot)
    import torch

    from ufactory.simulation import reset_arm_servo

    gs = _genesis()
    arm_collision_monitor = getattr(ctx, "arm_collision_monitor", None)
    if arm_collision_monitor is not None:
        arm_collision_monitor.reset()
    arm_torque_adapter = getattr(ctx, "arm_torque_adapter", None)
    if arm_torque_adapter is not None:
        arm_torque_adapter.reset()
    release_only_dof_idx = [idx for idx in ctx.all_gripper_dof_idx if idx not in ctx.gripper_dof_idx]
    robot.control_dofs_force(
        torch.zeros((1, len(release_only_dof_idx)), device=gs.device, dtype=gs.tc_float),
        release_only_dof_idx,
    )
    sim_gripper = (
        getattr(ctx, "sim_gripper", None)
        or getattr(ctx, "g2_controller", None)
        or getattr(ctx, "robotiq_controller", None)
    )
    if sim_gripper is not None:
        sim_gripper.reset()
    arm_servo = getattr(ctx, "arm_servo", None)
    if arm_servo is not None:
        reset_arm_servo(
            arm_servo,
            ctx.home_qpos_saved[0, ctx.arm_dof_idx],
            arm_controller=getattr(ctx, "arm_controller", None),
        )
    _reset_block(block, layout)
    hold_robot_home(robot, scene, ctx, steps=_scale_steps(getattr(ctx, "home_settle_steps", SETTLE_STEPS), speed))


def _with_sim_release_timing(program, *, speed: float, task_layout=None):
    """Return a copy with YAML-configured packaging-simulation release timing."""
    if task_layout is None:
        task_layout = packaging_layout(load_runtime_config("xarm6", task="packaging_showcase"))
    speed_scale = max(0.25, float(speed))
    duration = task_layout.simulation_release_duration_s / speed_scale
    relax_duration = task_layout.simulation_pre_release_relax_duration_s / speed_scale
    relax_gap = task_layout.simulation_pre_release_relax_gap_m
    segments = []
    for segment in program.segments:
        if segment.label == "pre-release-settle" and relax_duration > 0.0:
            # Preserve the configured stationary hold so the cube can settle
            # after the long transit.  Then ease the clamp preload in a
            # separate Genesis-only phase before the full release target.
            segments.append(segment)
            tuned = replace(
                segment,
                label="pre-release-relax",
                gap_end=relax_gap,
                duration=relax_duration,
            )
        elif segment.label == "release":
            tuned = replace(
                segment,
                gap_start=relax_gap if relax_duration > 0.0 else segment.gap_start,
                duration=duration,
            )
        else:
            segments.append(segment)
            continue
        _, samples_count = tuned.samples(program.rate)
        segments.append(replace(tuned, samples_count=samples_count))
    return replace(program, segments=segments)


def _speed_config(robot_key: str, speed: float, config_path: Path | None = None, *, base_config=None):
    """Scale the resolved task without reloading or losing user overrides."""
    mult = max(0.25, float(speed))
    base = base_config or load_runtime_config(robot_key, task="packaging_showcase", config_path=config_path)
    p = base.task.parameters
    scaled = replace(
        base,
        motion=replace(
            base.motion,
            joint_speed_rad_s=base.motion.joint_speed_rad_s * mult,
            joint_acceleration_rad_s2=base.motion.joint_acceleration_rad_s2 * mult,
            cartesian_speed_m_s=base.motion.cartesian_speed_m_s * mult,
            cartesian_acceleration_m_s2=base.motion.cartesian_acceleration_m_s2 * mult,
            gripper_duration_s=base.motion.gripper_duration_s / mult,
        ),
        task=replace(
            base.task,
            parameters={
                **p,
                "grasp_settle_s": float(p["grasp_settle_s"]) / mult,
                "pre_release_settle_s": float(p["pre_release_settle_s"]) / mult,
                "post_release_settle_s": float(p["post_release_settle_s"]) / mult,
            },
        ),
    )
    return replace(scaled, sha256=config_sha256(runtime_config_dict(scaled, include_provenance=False)))


def trajectory_context(
    scene,
    robot,
    block,
    layout,
    ctx: ShowcaseRobotCtx,
    config,
) -> TrajSceneContext:
    from ufactory.simulation import build_arm_torque_adapter

    task_layout = packaging_layout(config)
    gripper_name = config.gripper.adapter if config.gripper is not None else None
    runtime = get_robot_runtime_profile(config.robot.key, gripper=gripper_name)
    gripper = resolve_gripper_control_params(runtime.gripper, config)
    if gripper is None:
        raise RuntimeError(f"{config.robot.key} packaging showcase requires a configured gripper")
    left = ctx.left_finger.get_pos()[0]
    right = ctx.right_finger.get_pos()[0]
    finger_span = max(abs(float(left[0] - right[0])), abs(float(left[1] - right[1])))
    home_pos_base = list(task_layout.home_position_m)
    arm_controller = getattr(ctx, "arm_controller", None)
    arm_torque_adapter = getattr(ctx, "arm_torque_adapter", None)
    if arm_torque_adapter is None and arm_controller is not None:
        arm_torque_adapter = build_arm_torque_adapter(robot, ctx.arm_dof_idx, arm_controller)
    return TrajSceneContext(
        scene=scene,
        robot=robot,
        obj=block,
        target_marker=None,
        ik_link=ctx.ik_link,
        left_finger=ctx.left_finger,
        right_finger=ctx.right_finger,
        arm_dof_idx=ctx.arm_dof_idx,
        gripper_dof_idx=ctx.gripper_dof_idx,
        all_gripper_dof_idx=ctx.all_gripper_dof_idx,
        down_quat=ctx.down_quat,
        home_qpos=ctx.home_qpos_saved[0].detach().cpu().numpy().astype(np.float64),
        base_pos_world=(layout.robot_xy[0], layout.robot_xy[1], layout.table_top_z),
        base_yaw_rad=math.radians(ROBOT_BASE_YAW_DEG),
        gripper_open_dof_idx=list(ctx.gripper_open_dof_idx or ctx.gripper_dof_idx),
        gripper_initial_open_dof_idx=list(ctx.gripper_initial_open_dof_idx or ()),
        gripper_initial_open_clearance_m=ctx.gripper_initial_open_clearance_m,
        gripper_binary_commands=gripper.family == "lite6",
        visual_model="glb",
        finger_z_offset=ctx.finger_z_offset,
        finger_y_gap=finger_span,
        grasp_link6_z=task_layout.grasp_link6_z_m,
        pre_grasp_link6_z=task_layout.grasp_link6_z_m + task_layout.pregrasp_clearance_m,
        lift_link6_z=task_layout.release_link6_z_m,
        robot_key=config.robot.key,
        gripper=gripper,
        home_pos_base=home_pos_base,
        table_height=layout.table_top_z,
        obj_xy=task_layout.object_position_m[:2],
        place_xy=task_layout.target_position_m[:2],
        obj_size=task_layout.object_size_m,
        obj_mass_kg=task_layout.object_mass_kg,
        obj_pos_base=task_layout.object_position_m,
        place_pos_base=task_layout.target_position_m,
        robot_urdf_path=getattr(robot, "_ufactory_model_path", ""),
        kinematics_yaml_path=getattr(ctx, "kinematics_yaml_path", None),
        g2_settings=config.simulation.g2,
        sim_gripper=getattr(ctx, "sim_gripper", None),
        g2_controller=ctx.g2_controller,
        robotiq_settings=config.simulation.robotiq,
        robotiq_controller=ctx.robotiq_controller,
        simulation_parameters={
            "rate_hz": config.motion.rate_hz,
            "sim_rate_hz": float(config.simulation.rate_hz),
            "substeps": config.simulation.substeps,
            "constraint_time_constant_s": config.simulation.constraint_time_constant_s,
            "constraint_solver": config.simulation.constraint_solver,
            "solver_iterations": config.simulation.solver_iterations,
            "noslip_iterations": config.simulation.noslip_iterations,
            "friction_cone": config.simulation.friction_cone,
            "contact_resolution": config.simulation.contact_resolution,
            "use_gjk_collision": config.simulation.use_gjk_collision,
        },
        sim_rate_hz=float(config.simulation.rate_hz),
        arm_controller=arm_controller,
        arm_servo=getattr(ctx, "arm_servo", None),
        arm_feedforward=bool(getattr(ctx, "arm_feedforward", False)),
        arm_collision_monitor=getattr(ctx, "arm_collision_monitor", None),
        arm_torque_adapter=arm_torque_adapter,
        tcp_offset_flange_m=task_layout.tcp_offset_flange_m,
        left_contact_sensor=getattr(ctx, "left_contact_sensor", None),
        right_contact_sensor=getattr(ctx, "right_contact_sensor", None),
    )


def build_packaging_context(config: Any, urdf: Path, *, show_viewer: bool = False) -> TrajSceneContext:
    """Build a Genesis packaging showcase scene + trajectory context for real-mode mirroring."""
    scene, robot, block, display_layout = build_packaging_scene(
        sim_dt=1.0 / float(config.simulation.rate_hz),
        show_viewer=show_viewer,
        robot_urdf_path=str(urdf),
        runtime_config=config,
    )
    showcase_ctx = init_showcase_robot(
        robot,
        display_layout,
        scene,
        runtime_config=config,
        calibrated_g2=False,
    )
    return trajectory_context(
        scene,
        robot,
        block,
        display_layout,
        showcase_ctx,
        config,
    )


def run_pick_place_cycle(
    scene,
    robot,
    block,
    layout,
    *,
    speed: float = 1.0,
    ctx: ShowcaseRobotCtx | None = None,
    stop_after_phase0: bool = False,
    capture_hook: callable | None = None,
    config_path: Path | None = None,
    robot_key: str | None = None,
    executor: str = "servo_cartesian",
    runtime_config=None,
    csv_path: Path | None = None,
    sim_report_path: Path | None = None,
    check_report_path: Path | None = None,
) -> SimReport | None:
    """Replay the shared physical trajectory without kinematic object carry."""
    selected_robot = robot_key or layout.robot_key
    if ctx is None:
        base_config = runtime_config or load_runtime_config(
            selected_robot, task="packaging_showcase", config_path=config_path
        )
        ctx = init_showcase_robot(robot, layout, scene, runtime_config=base_config)
        runtime_config = base_config
    if stop_after_phase0:
        _ensure_packaging_controller_ready(ctx, robot=robot)
        hold_robot_home(robot, scene, ctx, steps=_scale_steps(SETTLE_STEPS, speed))
        if capture_hook is not None:
            capture_hook("Home")
        return None

    config = _speed_config(selected_robot, speed, config_path, base_config=runtime_config)
    task_layout = packaging_layout(config)
    traj_ctx = trajectory_context(scene, robot, block, layout, ctx, config)
    if executor == "servo_j":
        q_home = traj_ctx.home_qpos[traj_ctx.arm_dof_idx]
        source = build_packaging_program(config, q_home=q_home)
        program = compile_cartesian_program_to_joint_stream(source, traj_ctx)
    elif executor == "servo_cartesian":
        program = build_packaging_program(
            config,
            q_home=traj_ctx.home_qpos[traj_ctx.arm_dof_idx],
        )
    else:
        raise ValueError(f"unknown packaging executor: {executor}")
    if is_calibrated_adaptive_gripper(config.gripper.adapter):
        from ufactory.trajectory.g2_confirmation import prepare_linkage_program

        sim_section = simulation_section_for_gripper(config.gripper.adapter)
        program = prepare_linkage_program(
            program,
            getattr(config.simulation, sim_section),
            family=config.gripper.adapter,
        )
    else:
        program = _with_sim_release_timing(program, speed=speed, task_layout=task_layout)

    # Check the exact built model and executable trajectory program.
    from ufactory.manipulation.commands import build_packaging_backends, nominal_calibration_sha256, write_json
    from ufactory.manipulation.packaging.core import packaging_scene_sha256
    from ufactory.trajectory.g2_replay import save_sim_report
    from ufactory.trajectory.trajectory_check import create_safety_gate

    urdf = Path(traj_ctx.robot_urdf_path)
    kinematics, collision = build_packaging_backends(
        config,
        urdf,
        calibrated_g2=(ctx.g2_controller is not None or ctx.robotiq_controller is not None),
    )
    calibration_hash = getattr(ctx, "calibration_sha256", None) or nominal_calibration_sha256(config.robot.key)
    gate = create_safety_gate(
        config,
        kinematics=kinematics,
        collision=collision,
        calibration_sha256=calibration_hash,
        scene_sha256=packaging_scene_sha256(config),
        urdf_path=urdf,
    )
    check_report = gate.check_trajectory(program, executor=executor)
    write_json(check_report_path, check_report.to_dict())
    if not check_report.passed:
        report = SimReport(completed=False, failure_reason="trajectory check failed", timing_passed=False)
        save_sim_report(report, csv_path, sim_report_path)
        return report
    approved = gate.approve_simulation(program, check_report)

    def _on_phase(status, segment) -> None:
        obj = tuple(value / 1000.0 for value in status.obj_pos_mm)
        link6 = tuple(value / 1000.0 for value in status.link6_mm)
        print(
            f"  [{status.label:20s}] link6=[{link6[0]:.3f}, {link6[1]:.3f}, {link6[2]:.3f}]  "
            f"block=[{obj[0]:.3f}, {obj[1]:.3f}, {obj[2]:.3f}]  "
            f"end_err={status.eside_arm_mm:.1f} mm"
        )
        if capture_hook is not None:
            capture_hook(segment.label or segment.kind)

    print("\n[Physical packaging trajectory]")
    print(
        f"  release object-bottom clearance={task_layout.release_object_bottom_clearance_m * 1000.0:.0f} mm  "
        f"grasp gap={task_layout.grasp_gap_m * 1000.0:.0f} mm"
    )
    from ufactory.trajectory.execution import execute_sim

    report = execute_sim(
        approved,
        lambda checked: replay_sim(
            checked,
            traj_ctx,
            stabilize_grasp_weld=False,
            on_phase=_on_phase,
            csv_path=csv_path,
            sim_report_path=sim_report_path,
        ),
    )
    ok = _cycle_failure_reason(report, layout, task_layout) is None
    print(
        f"\n  Place error: {report.place_error_mm:.1f} mm  "
        f"Home drift: {report.home_drift_mm:.1f} mm  {'OK' if ok else 'CHECK'}"
    )
    if is_calibrated_adaptive_gripper(config.gripper.adapter):
        print(
            f"  completed={report.completed} timing={'PASS' if report.timing_passed else 'FAIL'} "
            f"transport={'PASS' if report.transport_passed else 'FAIL'}"
        )
    return report


def _cycle_failure_reason(report: SimReport, layout, task_layout) -> str | None:
    if not report.completed:
        return report.failure_reason or "simulation incomplete"
    if not report.timing_passed:
        return "timing acceptance failed"
    if (
        report.physics_profile in {G2_PHYSICS_PROFILE, ROBOTIQ_2F_85_PHYSICS_PROFILE, ROBOTIQ_2F_140_PHYSICS_PROFILE}
        and not report.transport_passed
    ):
        return "transport acceptance failed"
    phases = {phase.label: phase for phase in report.phases}
    lift = phases.get("lift")
    lift_clearance_m = float(getattr(task_layout, "lift_success_clearance_m", 0.100))
    min_lift_z_mm = (layout.table_top_z + lift_clearance_m) * 1000.0
    if lift is None or lift.obj_pos_mm[2] <= min_lift_z_mm:
        actual_z_mm = float("nan") if lift is None else lift.obj_pos_mm[2]
        return f"grasp/lift failed: block_z={actual_z_mm:.1f} mm, required>{min_lift_z_mm:.1f} mm"
    home_limit_mm = float(getattr(task_layout, "home_success_distance_m", 0.010)) * 1000.0
    if report.home_drift_mm >= home_limit_mm:
        return f"home drift {report.home_drift_mm:.1f} mm exceeds {home_limit_mm:.1f} mm"
    return None


def _hold_final_view(scene) -> None:
    visualizer = getattr(scene, "visualizer", None)
    viewer = getattr(visualizer, "viewer", None) if visualizer is not None else None
    if viewer is None:
        return
    gs = _genesis()
    try:
        while True:
            scene.step()
            time.sleep(0.02)
    except gs.GenesisException as exc:
        if "Viewer closed" not in str(exc):
            raise


def _cycle_limit(cycles: int | None) -> int:
    """Return the finite cycle count. The default is one cycle."""

    return 1 if cycles is None else cycles


def _cycle_indices(cycle_limit: int) -> Iterator[int]:
    yield from range(1, cycle_limit + 1)


@dataclass(frozen=True)
class PackagingSimulationOptions:
    speed: float = 1.0
    executor: str = "servo_j"
    cycles: int | None = None
    table_height: float | None = None
    visual: bool = False
    csv: Path | None = None
    sim_report: Path | None = None
    report: Path | None = None
    arm_servo_delay: bool = False
    arm_feedforward: bool = False
    collision_sensitivity: int = 0
    collision_rebound: bool = False
    calibration: Path | None = None


def run_packaging_simulation(options: PackagingSimulationOptions, runtime_config) -> int:
    """Execute a resolved command without parsing arguments or reloading YAML."""
    if not math.isfinite(options.speed) or options.speed <= 0:
        raise ValueError("speed must be finite and positive")
    if options.cycles is not None and options.cycles < 1:
        raise ValueError("cycles must be at least 1")
    if isinstance(options.collision_sensitivity, bool) or not isinstance(options.collision_sensitivity, int):
        raise ValueError("collision_sensitivity must be an integer in [0, 5]")
    if not (0 <= options.collision_sensitivity <= 5):
        raise ValueError("collision_sensitivity must lie in [0, 5]")
    if runtime_config.gripper is None:
        raise ValueError("packaging requires a configured gripper")
    if is_calibrated_adaptive_gripper(runtime_config.gripper.adapter):
        sim_section = simulation_section_for_gripper(runtime_config.gripper.adapter)
        if getattr(runtime_config.simulation, sim_section).speed_percent <= 0:
            label = "Robotiq" if sim_section == "robotiq" else "G2"
            raise ValueError(f"automatic {label} manipulation requires speed_percent > 0")
    urdf_path, calibration_sha256, kinematics_yaml_path = _resolve_sim_robot_model(runtime_config, options.calibration)
    require_genesis_capabilities(_genesis(), pbr=True, deferred_viewer=True)
    with GenesisRuntimeManager(runtime_config.simulation):
        return _run_packaging_sim_body(
            options,
            runtime_config,
            robot_urdf_path=urdf_path,
            calibration_sha256=calibration_sha256,
            kinematics_yaml_path=kinematics_yaml_path,
        )


def _cycle_path(path: Path | None, cycle: int, limit: int) -> Path | None:
    return path.with_name(f"{path.stem}.cycle-{cycle}{path.suffix}") if path is not None and limit > 1 else path


def _run_packaging_sim_body(
    args: PackagingSimulationOptions,
    runtime_config,
    *,
    robot_urdf_path: Path | None = None,
    calibration_sha256: str | None = None,
    kinematics_yaml_path: str | None = None,
) -> int:
    if robot_urdf_path is None:
        robot_urdf_path, calibration_sha256, kinematics_yaml_path = _resolve_sim_robot_model(
            runtime_config, args.calibration
        )
    elif calibration_sha256 is None:
        from ufactory.manipulation.commands import nominal_calibration_sha256

        calibration_sha256 = nominal_calibration_sha256(runtime_config.robot.key)
    table_top_z = (
        args.table_height if args.table_height is not None else make_layout(runtime_config=runtime_config).table_top_z
    )
    scene, robot, block, layout = build_packaging_scene(
        table_top_z,
        sim_dt=1.0 / float(runtime_config.simulation.rate_hz),
        build_scene=True,
        show_viewer=False,
        robot_urdf_path=str(robot_urdf_path),
        runtime_config=runtime_config,
    )

    print(f"{runtime_config.robot.key} packaging showcase — Ctrl+C to exit")
    print(f"  simulation.backend={runtime_config.simulation.backend}")
    if kinematics_yaml_path is not None:
        print(f"  calibration={kinematics_yaml_path} sha256={calibration_sha256[:12]}")
    cycle_limit = _cycle_limit(args.cycles)
    task_layout = packaging_layout(runtime_config)
    print(f"  table_top_z={layout.table_top_z:.2f}m  speed={args.speed}  cycles={cycle_limit}")

    ctx = init_showcase_robot(
        robot,
        layout,
        scene,
        runtime_config=runtime_config,
        arm_servo_delay=bool(args.arm_servo_delay),
        arm_feedforward=bool(args.arm_feedforward),
        collision_sensitivity=int(args.collision_sensitivity),
        collision_rebound=bool(args.collision_rebound),
        kinematics_yaml_path=kinematics_yaml_path,
        calibration_sha256=calibration_sha256,
    )
    hold_robot_home(robot, scene, ctx, steps=_scale_steps(SETTLE_STEPS, args.speed))

    if args.visual:
        start_deferred_viewer(scene)

    failed = False
    cycle = 0
    try:
        for cycle in _cycle_indices(cycle_limit):
            total = str(cycle_limit)
            print(f"\n=== Cycle {cycle}/{total} ===")
            prepare_packaging_cycle(scene, robot, block, layout, ctx, speed=args.speed)
            report = run_pick_place_cycle(
                scene,
                robot,
                block,
                layout,
                speed=args.speed,
                ctx=ctx,
                robot_key=runtime_config.robot.key,
                executor=args.executor,
                runtime_config=runtime_config,
                csv_path=_cycle_path(args.csv, cycle, cycle_limit),
                sim_report_path=_cycle_path(args.sim_report, cycle, cycle_limit),
                check_report_path=_cycle_path(args.report, cycle, cycle_limit),
            )
            assert report is not None
            failure_reason = _cycle_failure_reason(report, layout, task_layout)
            if failure_reason is not None:
                failed = True
                print(f"\nCycle {cycle}/{total} FAILED: {failure_reason}")
                break
            print(f"Cycle {cycle}/{total} complete.")

        if args.visual:
            if failed:
                print("No further cycles will run. Viewer stays open for inspection.")
            else:
                print(f"\nCompleted {cycle_limit} cycle(s). Viewer stays open.")
            _hold_final_view(scene)
        elif failed:
            print("No further cycles will run.")
        else:
            print(f"\nCompleted {cycle_limit} cycle(s).")
    except KeyboardInterrupt:
        return 1 if failed else 0
    return 1 if failed else 0

"""Unified, configuration-driven pick-place command."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ufactory.cli.args import (
    EXECUTION_MODES,
    EXECUTOR_CHOICES,
    PICK_PLACE_GRIPPER_CHOICES,
    add_backend_arg,
    add_confirm_real_arg,
    add_gripper_arg,
    add_ip_arg,
    add_robot_arg,
    add_viewer_arg,
    canonical_robot_name,
    resolve_ip,
)
from ufactory.config import (
    dump_runtime_config,
    load_runtime_config,
    resolve_pick_place_object_spec,
)
from ufactory.hardware import XArmTransport
from ufactory.kinematics import get_robot_sn, read_tcp_offset
from ufactory.kinematics.orientation import GRIPPER_DOWN_QUAT_XYZW
from ufactory.manipulation.commands import (
    build_arm_controller,
    build_manipulation_backends,
    prepare_real_gripper_sender,
    prime_first_movej_sample,
    print_real_execution_summary,
    print_sdk_sim_failures,
    sdk_evidence_path,
    shutdown_real_gripper,
)
from ufactory.manipulation.commands import (
    connect as _connect,
)
from ufactory.manipulation.commands import (
    ensure_cartesian_program_start as _ensure_cartesian_program_start,
)
from ufactory.manipulation.commands import (
    ensure_program_start as _ensure_program_start,
)
from ufactory.manipulation.commands import (
    model_and_hashes as _model_and_hashes,
)
from ufactory.manipulation.commands import (
    paced_start_hold as _paced_start_hold,
)
from ufactory.manipulation.commands import (
    print_ik_compile_complete as _print_ik_compile_complete,
)
from ufactory.manipulation.commands import (
    print_preflight_complete as _print_preflight_complete,
)
from ufactory.manipulation.commands import (
    print_preflight_start as _print_preflight_start,
)
from ufactory.manipulation.commands import (
    print_preflight_violation_summary as _print_preflight_violation_summary,
)
from ufactory.manipulation.commands import (
    print_summary as _print_summary,
)
from ufactory.manipulation.commands import (
    read_q as _read_q,
)
from ufactory.manipulation.commands import (
    sdk_sim_feedback as _sdk_sim_feedback,
)
from ufactory.manipulation.commands import (
    validate_robot_identity as _validate_robot_identity,
)
from ufactory.manipulation.commands import (
    write_json as _write_json,
)
from ufactory.manipulation.tcp import check_controller_tcp_offset, resolve_tool_tcp_spec
from ufactory.manipulation.workflow import (
    CompiledManipulationProgram,
    ManipulationWorkflowHooks,
    ManipulationWorkflowRequest,
    real_gripper_error,
    run_manipulation_workflow,
)
from ufactory.robots.assembly import supports_end_effector
from ufactory.robots.capabilities import (
    GripperActuationKind,
    find_end_effector_capability,
    gripper_mode_error,
    is_calibrated_adaptive_gripper,
    simulation_section_for_gripper,
    supported_robot_names_for_end_effector,
)
from ufactory.safety import validate_sdk_simulation
from ufactory.safety.adapters import EnvironmentObstacle
from ufactory.safety.gate import program_sha256, sha256_file
from ufactory.simulation import GenesisRuntimeManager, override_simulation_backend
from ufactory.simulation.compat import require_genesis_capabilities
from ufactory.trajectory.execution import execute_real, execute_sim
from ufactory.trajectory.ik import (
    ArmIKContext,
    compile_cartesian_program_to_joint_stream,
    solve_arm_home_q,
)
from ufactory.trajectory.planner import (
    CartesianWaypoint,
    JointWaypoint,
    TrajectoryPlannerConfig,
    plan_mixed_waypoints,
)
from ufactory.trajectory.preflight import create_safety_gate
from ufactory.types import FloatArray

G2_GRIP_SETTLE_S = 0.5
LITE6_GRIPPER_DURATION_S = 0.5
LITE6_PLACE_SETTLE_S = 0.18
# Keep in sync with ufactory.trajectory.scene grasp-gap defaults.
DEFAULT_GRIPPER_GRASP_GAP_M = 0.022
LITE6_DEFAULT_GRIPPER_GRASP_GAP_M = 0.020
OBJECT_RELOCATED_STAGES = (
    "place-descend",
    "place-settle",
    "release",
    "retreat",
    "return-home",
)


def _json_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=list).encode()).hexdigest()


def _vec3(values: Sequence[float]) -> tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


def _backends(config: Any, urdf: Path, *, calibrated_g2: bool = False) -> tuple[Any, Any]:
    params = config.task.parameters
    object_size = _vec3(params["object_size_m"])
    object_position = _vec3(params["fixed_object_position_m"])
    target_position = _vec3(params["fixed_target_position_m"])
    obstacles = (
        EnvironmentObstacle("table", (1.2, 1.2, 0.05), (0.3, 0.0, -0.025)),
        EnvironmentObstacle("object", object_size, object_position),
    )
    return build_manipulation_backends(
        config,
        urdf,
        obstacles=obstacles,
        spawn_center_m=object_position,
        place_center_m=target_position,
        relocated_stages=OBJECT_RELOCATED_STAGES,
        object_width_m=object_size[1],
        calibrated_g2=calibrated_g2,
    )


def _build_program(config: Any, kinematics: Any | None = None, *, q_home: FloatArray | None = None) -> Any:
    """Build the v0.2.4-style pick-place program starting at Cartesian home.

    ``start_xyz`` is always the flange position above the pick point at ``home_z``
    (not FK of ``default_qpos``). Task pick/place coordinates are expressed in
    TCP space and converted to flange (``link6``) waypoints via
    :func:`~ufactory.manipulation.tcp.resolve_tool_tcp_spec`.
    When ``q_home`` is provided, a zero-length MoveJ seed is prepended for
    ``servo_j`` compilation/preposition. Otherwise, if ``kinematics`` is
    provided, exact IK seeds a MoveJ at home for ``servo_cartesian`` preflight.
    """

    params = config.task.parameters
    object_pos = np.asarray(params["fixed_object_position_m"], dtype=np.float64)
    target_pos = np.asarray(params["fixed_target_position_m"], dtype=np.float64)
    tool_tcp = resolve_tool_tcp_spec(config)
    grasp_tcp_z = tool_tcp.grasp_tcp_z_m
    place_clearance_m = float(params.get("place_object_bottom_clearance_m", 0.001))
    grasp_flange = tool_tcp.tcp_to_flange_xyz([float(object_pos[0]), float(object_pos[1]), grasp_tcp_z])
    place_flange = tool_tcp.tcp_to_flange_xyz(
        [float(target_pos[0]), float(target_pos[1]), grasp_tcp_z + place_clearance_m]
    )
    is_lite6 = str(getattr(config.gripper, "adapter", "")) == "lite6"
    obj_x, obj_y = float(grasp_flange[0]), float(grasp_flange[1])
    place_x, place_y = float(place_flange[0]), float(place_flange[1])
    grasp_z = float(grasp_flange[2])
    pre_grasp_z = grasp_z + 0.10
    place_grasp_z = float(place_flange[2])
    default_ee_z = float(params["default_ee_position_m"][2])
    lift_z = max(default_ee_z, pre_grasp_z) if bool(getattr(config.robot, "has_ft_sensor", False)) else default_ee_z
    home_z = lift_z
    open_gap = float(config.gripper.open_gap_m)
    close_gap = _close_gap_m(config)
    gripper_duration_s = LITE6_GRIPPER_DURATION_S if is_lite6 else float(config.motion.gripper_duration_s)

    pre_grasp = [obj_x, obj_y, pre_grasp_z]
    grasp = [obj_x, obj_y, grasp_z]
    lift = [obj_x, obj_y, lift_z]
    place_top = [place_x, place_y, lift_z]
    place_grasp = [place_x, place_y, place_grasp_z]
    retreat = [place_x, place_y, lift_z]
    home = [obj_x, obj_y, home_z]

    grip_head: list[Any] = [
        {
            "type": "gripper",
            "gap_start": open_gap,
            "gap_end": close_gap,
            "duration": gripper_duration_s,
            "label": "grip",
        },
    ]
    if not is_lite6:
        grip_head.append(
            {
                "type": "gripper",
                "gap_start": close_gap,
                "gap_end": close_gap,
                "duration": G2_GRIP_SETTLE_S,
                "label": "grip-settle",
            }
        )

    place_tail: list[Any] = [
        CartesianWaypoint(place_grasp, label="place-descend"),
    ]
    if is_lite6:
        place_tail.append(
            {
                "type": "gripper",
                "gap_start": close_gap,
                "gap_end": close_gap,
                "duration": LITE6_PLACE_SETTLE_S,
                "label": "place-settle",
            }
        )
    place_tail.extend(
        [
            {
                "type": "gripper",
                "gap_start": close_gap,
                "gap_end": open_gap,
                "duration": gripper_duration_s,
                "label": "release",
            },
            CartesianWaypoint(retreat, label="retreat"),
            CartesianWaypoint(home, label="return-home"),
        ]
    )

    planner = TrajectoryPlannerConfig(
        robot_key=config.robot.key,
        rate=config.motion.rate_hz,
        speed_rad_s=config.motion.joint_speed_rad_s,
        mvacc_rad_s2=config.motion.joint_acceleration_rad_s2,
        linear_speed_m_s=config.motion.cartesian_speed_m_s,
        linear_acc_m_s2=config.motion.cartesian_acceleration_m_s2,
        z_min_m=config.safety.z_min_m,
        runtime_config=config,
    )
    waypoints: list[Any] = [
        CartesianWaypoint(pre_grasp, label="home->pregrasp"),
        CartesianWaypoint(grasp, label="descend"),
        *grip_head,
        CartesianWaypoint(lift, label="lift"),
        CartesianWaypoint(place_top, label="transit"),
        *place_tail,
    ]
    start_q: FloatArray | None = None
    if q_home is not None:
        q_home_arr = np.asarray(q_home, dtype=np.float64).reshape(-1)
        waypoints.insert(0, JointWaypoint(q_home_arr, label="start"))
        start_q = q_home_arr
    elif kinematics is not None:
        seed = np.asarray(config.arm.default_qpos_rad, dtype=np.float64).reshape(-1)
        home_pose = np.concatenate(
            (np.asarray(home, dtype=np.float64), np.asarray(GRIPPER_DOWN_QUAT_XYZW, dtype=np.float64))
        )
        q_at_home = np.asarray(kinematics.inverse(home_pose, seed), dtype=np.float64)
        waypoints.insert(0, JointWaypoint(q_at_home, label="start"))
        start_q = q_at_home
    return plan_mixed_waypoints(
        planner,
        waypoints,
        start_q=start_q,
        start_xyz=home,
    )


def _home_xyz_m(config: Any) -> FloatArray:
    params = config.task.parameters
    object_pos = np.asarray(params["fixed_object_position_m"], dtype=np.float64)
    tool_tcp = resolve_tool_tcp_spec(config)
    flange_xy = tool_tcp.tcp_to_flange_xyz([float(object_pos[0]), float(object_pos[1]), 0.0])[:2]
    default_ee_z = float(params["default_ee_position_m"][2])
    if bool(getattr(config.robot, "has_ft_sensor", False)):
        grasp_z = float(
            tool_tcp.tcp_to_flange_xyz([float(object_pos[0]), float(object_pos[1]), tool_tcp.grasp_tcp_z_m])[2]
        )
        home_z = max(default_ee_z, grasp_z + 0.10)
    else:
        home_z = default_ee_z
    return np.asarray([float(flange_xy[0]), float(flange_xy[1]), home_z], dtype=np.float64)


def _arm_q_from_scene(ctx: Any) -> FloatArray:
    q_full = np.asarray(ctx.home_qpos, dtype=np.float64).reshape(-1)
    arm_idx = list(ctx.arm_dof_idx)
    return q_full[arm_idx].copy()


def _build_ik_scene(
    config: Any,
    *,
    calibration: Path | None,
    show_viewer: bool = False,
    calibrated_g2: bool = False,
    arm_controller: Any | None = None,
    arm_servo_delay: bool = False,
    arm_feedforward: bool = False,
    collision_sensitivity: int = 0,
    collision_rebound: bool = False,
) -> Any:
    from ufactory.trajectory.scene import build_scene

    gripper_name = config.gripper.adapter if config.gripper is not None else None
    tool_tcp = resolve_tool_tcp_spec(config)
    has_xy_offset = any(abs(v) > 1e-9 for v in tool_tcp.tcp_offset_flange_m[:2])
    home_xy = _home_xyz_m(config)
    home_xy_base = (float(home_xy[0]), float(home_xy[1])) if has_xy_offset else None
    return build_scene(
        robot_key=config.robot.key,
        rate=config.simulation.rate_hz,
        show_viewer=show_viewer,
        substeps=config.simulation.substeps,
        constraint_solver=config.simulation.constraint_solver,
        solver_iterations=config.simulation.solver_iterations,
        noslip_iterations=config.simulation.noslip_iterations,
        friction_cone=config.simulation.friction_cone,
        contact_resolution=config.simulation.contact_resolution,
        constraint_timeconst=config.simulation.constraint_time_constant_s,
        use_gjk_collision=config.simulation.use_gjk_collision,
        kinematics_yaml=str(calibration) if calibration is not None else None,
        calibrated_g2=calibrated_g2,
        g2_settings=config.simulation.g2,
        robotiq_settings=config.simulation.robotiq,
        gripper=gripper_name,
        excluded_geometry_pairs=config.gripper.excluded_geometry_pairs if config.gripper is not None else (),
        arm_controller=arm_controller,
        home_xy_base=home_xy_base,
        arm_servo_delay=arm_servo_delay,
        arm_feedforward=arm_feedforward,
        dynamics_profile=getattr(getattr(config, "arm", None), "dynamics_profile", None),
        servo_rate_hz=float(config.motion.rate_hz),
        allow_approx_motion=bool(getattr(config.motion, "allow_approx_motion", False)),
        collision_sensitivity=collision_sensitivity,
        collision_rebound=collision_rebound,
        home_z=float(home_xy[2]),
        lift_z=float(home_xy[2]),
        ft_sensor=getattr(config.robot, "ft_sensor", None),
        runtime_config=config,
        **_scene_layout_kwargs(config),
    )


def _mirror_attach_dist_m(config: Any) -> float | None:
    """Return mirror carry latch distance override, disabling carry for empty Bio G2 / vacuum runs."""
    cap = find_end_effector_capability(getattr(config.gripper, "adapter", None))
    if cap is not None and cap.mirror_disable_carry:
        return 0.0
    return None


def _open_sim_viewer(ctx: Any, *, warmup_steps: int = 3) -> None:
    """Settle the scene, then open the interactive viewer at the home pose."""

    from ufactory.visualization import start_deferred_viewer

    scene = ctx.scene
    for _ in range(max(0, int(warmup_steps))):
        scene.step()
    start_deferred_viewer(scene)


def _compile_servo_j_offline(
    config: Any,
    *,
    kinematics: Any,
    urdf: Path,
    calibration: Path | None = None,
    serial: str | None = None,
) -> tuple[Any, FloatArray]:
    """Compile the Cartesian pick-place program to a joint stream without starting Genesis."""

    q_home = solve_arm_home_q(
        kinematics,
        _home_xyz_m(config),
        default_qpos_rad=config.arm.default_qpos_rad,
    )
    seeded = _build_program(config, q_home=q_home)
    ik_ctx = ArmIKContext(
        arm_controller=kinematics,
        robot_key=config.robot.key,
        robot_urdf_path=str(urdf),
        kinematics_yaml_path=str(calibration) if calibration is not None else None,
        kinematics_suffix=serial,
    )
    compiled = compile_cartesian_program_to_joint_stream(seeded, ik_ctx)
    return compiled, q_home


def _close_gap_m(config: Any) -> float:
    adapter = str(getattr(config.gripper, "adapter", ""))
    if adapter == "lite6":
        return LITE6_DEFAULT_GRIPPER_GRASP_GAP_M
    cap = find_end_effector_capability(adapter)
    if cap is not None and cap.zero_dof:
        return float(getattr(config.gripper, "closed_gap_m", 0.0))
    closed_gap = float(getattr(config.gripper, "closed_gap_m", 0.0))
    return max(DEFAULT_GRIPPER_GRASP_GAP_M, closed_gap)


def _scene_layout_kwargs(config: Any) -> dict[str, Any]:
    """Map runtime task layout into ``build_scene`` kwargs (base frame)."""

    params = config.task.parameters
    object_pos = tuple(map(float, params["fixed_object_position_m"]))
    target_pos = tuple(map(float, params["fixed_target_position_m"]))
    object_spec = resolve_pick_place_object_spec(config)
    return {
        "obj_pos_base": object_pos,
        "place_pos_base": target_pos,
        "obj_size": object_spec.size_m,
        "obj_mass_kg": object_spec.mass_kg,
    }


def _hold_mirror_at_program_start(mirror: Any, *, hold_s: float) -> None:
    _paced_start_hold(mirror, hold_s)


def _warm_real_visual_tracker(tracker: Any) -> None:
    """Warm lazy Genesis mirror kernels before hardware motion is enabled."""

    print("[visual-warmup] compiling kinematic mirror object updates...")
    started = time.monotonic()
    tracker.warm_up()
    print(f"[visual-warmup] complete elapsed_s={time.monotonic() - started:.2f}")


def _hold_viewer(ctx: Any, on_step: Any = None) -> None:
    """Keep the viewer open until Ctrl+C; re-teleport when ``on_step`` is set."""

    visualizer = getattr(ctx.scene, "visualizer", None)
    viewer = getattr(visualizer, "viewer", None)
    if viewer is None:
        raise RuntimeError("viewer is unavailable")

    print("Viewer open. Press Ctrl+C to exit...")
    try:
        while viewer.is_alive():
            started = time.monotonic()
            try:
                if on_step is not None:
                    on_step()
                else:
                    ctx.scene.step()
            except Exception:
                if not viewer.is_alive():
                    break
                raise
            if on_step is not None:
                # Kinematic real mirrors deliberately disable Genesis' own
                # scene-time pacer. Keep the post-run hold responsive without
                # hammering the renderer as fast as the CPU allows.
                sleep_s = (1.0 / 30.0) - (time.monotonic() - started)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass


# Flags the dedicated Bio G2 replay cannot honor (it has its own arm, gripper and step model).
_BIO_SIM_UNSUPPORTED_FLAGS = (
    ("calibration", "--calibration"),
    ("position_mm", "--position-mm"),
    ("allow_approx_motion", "--allow-approx-motion"),
    ("arm_servo_delay", "--arm-servo-delay"),
    ("arm_feedforward", "--arm-feedforward"),
    ("collision_sensitivity", "--collision-sensitivity"),
    ("collision_rebound", "--collision-rebound"),
)
# Bio G2 replay parameters; other grippers have no equivalent and would silently ignore them.
_BIO_ONLY_FLAGS = (
    ("speed_mm_s", "--speed-mm-s"),
    ("transport_speed_mm_s", "--transport-speed-mm-s"),
)


def _bio_sim_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, Any]:
    """Validate Bio G2 replay flags at parse time; ``None`` values take the replay defaults."""

    unsupported = [flag for name, flag in _BIO_SIM_UNSUPPORTED_FLAGS if getattr(args, name) not in (None, False)]
    if unsupported:
        parser.error(f"Bio Gripper G2 simulation does not support {', '.join(unsupported)}")
    if args.speed_mm_s is not None and args.speed_percent is not None:
        parser.error("Provide at most one of --speed-mm-s or --speed-percent")
    from ufactory.simulation.bio_g2_model import (
        MAX_SPEED_MM_S,
        MIN_SPEED_MM_S,
        bio_g2_speed_mm_s_from_percent,
        bounded,
        finger_force_n,
    )

    speed_mm_s: float | None = None
    transport_speed_mm_s: float | None = None
    force_percent = 50.0 if args.force_percent is None else float(args.force_percent)
    try:
        if args.speed_mm_s is not None:
            speed_mm_s = bounded(args.speed_mm_s, MIN_SPEED_MM_S, MAX_SPEED_MM_S, "speed_mm_s")
        elif args.speed_percent is not None:
            if args.speed_percent <= 0:
                raise ValueError("automatic Bio Gripper G2 manipulation requires --speed-percent > 0")
            speed_mm_s = bio_g2_speed_mm_s_from_percent(args.speed_percent)
        finger_force_n(force_percent)
        if args.transport_speed_mm_s is not None:
            transport_speed_mm_s = float(args.transport_speed_mm_s)
            if not np.isfinite(transport_speed_mm_s) or transport_speed_mm_s <= 0:
                raise ValueError("transport_speed_mm_s must be finite and positive")
    except ValueError as exc:
        parser.error(str(exc))
    return {
        "speed_mm_s": speed_mm_s,
        "transport_speed_mm_s": transport_speed_mm_s,
        "force_percent": force_percent,
    }


def _run_bio_sim(args: argparse.Namespace, config: Any, options: dict[str, Any]) -> int:
    """Run Bio G2 simulation through the SafetyGate preflight and approved sim pipeline."""

    from ufactory.simulation.bio_g2_collision import BioG2WorkstationCollisionBackend
    from ufactory.simulation.bio_g2_workstation import BioG2TaskFrames
    from ufactory.trajectory import bio_g2_replay as replay

    def _or_default(value: Any, default: Any) -> Any:
        return default if value is None else value

    executor = str(args.executor or "servo_cartesian")
    speed_mm_s = float(_or_default(options["speed_mm_s"], replay.DEFAULT_PICK_PLACE_SPEED_MM_S))
    transport_speed_mm_s = float(_or_default(options["transport_speed_mm_s"], replay.DEFAULT_TRANSPORT_SPEED_MM_S))
    substeps = int(config.simulation.substeps)
    force_percent = float(options["force_percent"])

    frames = BioG2TaskFrames.load(config.robot.robot_name, ft_sensor=config.robot.ft_sensor)
    phases = replay.default_phases(transport_speed_mm_s)
    safety_config = replay.bio_g2_safety_config(config, transport_speed_mm_s=transport_speed_mm_s)
    kinematics = build_arm_controller(safety_config, frames.urdf_path)
    collision = BioG2WorkstationCollisionBackend(frames)
    program = replay.build_bio_g2_program(
        frames,
        phases,
        executor=executor,
        transport_speed_mm_s=transport_speed_mm_s,
        speed_mm_s=speed_mm_s,
        force_percent=force_percent,
        kinematics=kinematics,
        substeps=substeps,
    )
    scene_hash = _json_sha256(
        {
            "task": "bio_g2_microplate",
            "ft_sensor": config.robot.ft_sensor,
            "transport_speed_mm_s": transport_speed_mm_s,
            "speed_mm_s": speed_mm_s,
            "force_percent": force_percent,
            "substeps": substeps,
        }
    )
    gate = create_safety_gate(
        safety_config,
        kinematics=kinematics,
        collision=collision,
        calibration_sha256="",
        scene_sha256=scene_hash,
        urdf_path=frames.urdf_path,
    )
    _print_summary(safety_config)
    _print_preflight_start(program, safety_config)
    preflight = gate.preflight(program, executor=executor)
    _write_json(args.report, preflight.to_dict())
    print(f"program_sha256={preflight.program_sha256}")
    print(f"preflight={'PASS' if preflight.passed else 'FAIL'}")
    _print_preflight_complete(preflight)
    if not preflight.passed:
        _print_preflight_violation_summary(preflight, args.report)
        return 1

    approved = gate.approve_simulation(program, preflight)
    from ufactory.trajectory.sim_executor import replay_sim

    sim_ctx = replay.BioG2SimContext(
        backend=config.simulation.backend,
        headless=not (bool(args.visual) or bool(config.simulation.show_viewer)),
        preflight_sha256=preflight.program_sha256,
        has_ft_sensor=bool(getattr(config.robot, "has_ft_sensor", False)),
        ft_sensor=config.robot.ft_sensor,
    )
    sim_report = execute_sim(
        approved,
        lambda checked: replay_sim(
            checked,
            sim_ctx,
            csv_path=args.csv,
            sim_report_path=args.sim_report,
        ),
    )
    metrics = sim_report.acceptance.get("metrics", {})
    if "place_xy_error_mm" in metrics and "home_return_error_mm" in metrics:
        print(
            f"place_error_mm={metrics['place_xy_error_mm']:.3f} "
            f"home_drift_mm={metrics['home_return_error_mm']:.3f} "
            f"completed={sim_report.completed}"
        )
    return 0 if sim_report.completed else 1


class _PickPlaceMirrorSession:
    """In-process async kinematic mirror lifecycle for real pick-place runs."""

    def __init__(
        self,
        *,
        genesis_ctx: Any,
        mirror_ctx: Any,
        tracker: Any,
        mirror: Any,
        bridge: Any,
    ) -> None:
        self._genesis_ctx = genesis_ctx
        self._mirror_ctx = mirror_ctx
        self._tracker = tracker
        self._mirror = mirror
        self._bridge = bridge

    @property
    def on_tick(self) -> Any:
        return self._bridge.on_tick

    def after_prime(self, program: Any) -> None:
        self._mirror.prime_to_first_arm_segment_start(program)

    def hold_after_execution(self) -> None:
        _hold_viewer(self._mirror_ctx, on_step=self._tracker.hold_step)

    def close(self) -> None:
        try:
            self._bridge.close()
        finally:
            if self._genesis_ctx is not None:
                self._genesis_ctx.__exit__(None, None, None)


def _start_real_mirror(
    args: argparse.Namespace,
    config: Any,
    approved: Any,
    kinematics: Any,
) -> _PickPlaceMirrorSession:
    from ufactory.trajectory.mirror_executor import (
        AsyncMirrorBridge,
        KinematicCarryTracker,
        TrajKinematicMirror,
    )
    from ufactory.visualization import start_deferred_viewer

    genesis_for_ik = GenesisRuntimeManager(config.simulation)
    genesis_for_ik.__enter__()
    try:
        mirror_ctx = _build_ik_scene(
            config,
            calibration=args.calibration,
            show_viewer=False,
            arm_controller=kinematics,
        )
        attach_dist_m = _mirror_attach_dist_m(config)
        carry_note = (
            "empty grasp; cube not carried" if attach_dist_m == 0.0 else "cube kinematically carried while gripped"
        )
        base_mm = [v * 1000.0 for v in mirror_ctx.base_pos_world]
        print(
            f"\n[mirror] robot={mirror_ctx.robot_key} gripper={mirror_ctx.gripper.family} "
            f"rate={config.motion.rate_hz}Hz visual_model={mirror_ctx.visual_model} "
            f"base=[{base_mm[0]:.0f},{base_mm[1]:.0f},{base_mm[2]:.0f}]mm "
            f"kinematic open-loop; {carry_note} "
            f"(no contact physics; async mirror off servo critical path)"
        )
        mirror = TrajKinematicMirror(mirror_ctx, approved.program)
        mirror.prime_to_home()
        start_deferred_viewer(mirror_ctx.scene, kinematic_mirror=True)
        _hold_mirror_at_program_start(mirror, hold_s=args.visual_start_hold_s)
        tracker_kwargs: dict[str, Any] = {
            "grasp_gap_m": _close_gap_m(config),
            "grasp_segment_label": "grip",
            "release_segment_label": "release",
            "approach_freeze_labels": ("descend",),
        }
        if attach_dist_m is not None:
            tracker_kwargs["attach_dist_m"] = attach_dist_m
        tracker = KinematicCarryTracker(mirror, **tracker_kwargs)
        _warm_real_visual_tracker(tracker)
        bridge = AsyncMirrorBridge(tracker)
    except Exception:
        genesis_for_ik.__exit__(None, None, None)
        raise
    return _PickPlaceMirrorSession(
        genesis_ctx=genesis_for_ik,
        mirror_ctx=mirror_ctx,
        tracker=tracker,
        mirror=mirror,
        bridge=bridge,
    )


def _run_sim(args: argparse.Namespace, config: Any) -> int:
    """Run Genesis physics pick-place simulation with safety preflight."""

    from ufactory.trajectory.g2_confirmation import prepare_linkage_program
    from ufactory.trajectory.sim_executor import replay_sim

    _print_summary(config)
    urdf, _urdf_hash, calibration_hash = _model_and_hashes(config, args.calibration, None)
    collision_sensitivity = int(args.collision_sensitivity)
    arm_controller = build_arm_controller(config, urdf) if urdf.is_file() else None
    genesis_for_ik = GenesisRuntimeManager(config.simulation)
    genesis_for_ik.__enter__()
    try:
        ik_ctx = _build_ik_scene(
            config,
            calibration=args.calibration,
            calibrated_g2=True,
            arm_controller=arm_controller,
            arm_servo_delay=bool(args.arm_servo_delay),
            arm_feedforward=bool(args.arm_feedforward),
            collision_sensitivity=0,
            collision_rebound=False,
        )
        urdf = Path(ik_ctx.robot_urdf_path)
        sha256_file(urdf)
        kinematics, collision = _backends(config, urdf, calibrated_g2=True)
        if callable(getattr(ik_ctx, "rebind_arm_controller", None)):
            ik_ctx.rebind_arm_controller(kinematics)
        else:
            ik_ctx.arm_controller = kinematics
        if collision_sensitivity > 0:
            from ufactory.simulation import ArmCollisionMonitor, ArmCollisionMonitorConfig

            ik_ctx.arm_collision_monitor = ArmCollisionMonitor(
                ik_ctx.robot,
                ik_ctx.arm_dof_idx,
                kinematics,
                ArmCollisionMonitorConfig(
                    sensitivity=collision_sensitivity,
                    rebound_enabled=bool(args.collision_rebound),
                ),
            )
        q_home = _arm_q_from_scene(ik_ctx)
        program = _build_program(config, q_home=q_home)
        if config.gripper is not None and is_calibrated_adaptive_gripper(config.gripper.adapter):
            sim_sec = simulation_section_for_gripper(config.gripper.adapter)
            program = prepare_linkage_program(
                program,
                getattr(config.simulation, sim_sec),
                family=config.gripper.adapter,
            )
        if args.executor == "servo_j":
            program = compile_cartesian_program_to_joint_stream(program, ik_ctx)

        scene_hash = _json_sha256(
            {"task": dict(config.task.parameters), "contacts": dict(config.task.allowed_contacts)}
        )
        gate = create_safety_gate(
            config,
            kinematics=kinematics,
            collision=collision,
            calibration_sha256=calibration_hash,
            scene_sha256=scene_hash,
            urdf_path=urdf,
        )
        _print_preflight_start(program, config)
        preflight = gate.preflight(program, executor=args.executor)
        _write_json(args.report, preflight.to_dict())
        print(f"program_sha256={preflight.program_sha256}")
        print(f"preflight={'PASS' if preflight.passed else 'FAIL'}")
        _print_preflight_complete(preflight)
        if not preflight.passed:
            _print_preflight_violation_summary(preflight, args.report)
            return 1

        approved = gate.approve_simulation(program, preflight)
        show_viewer = bool(args.visual) or bool(config.simulation.show_viewer)
        if show_viewer:
            _open_sim_viewer(ik_ctx)
        sim_report = execute_sim(
            approved,
            lambda checked: replay_sim(checked, ik_ctx, csv_path=args.csv, sim_report_path=args.sim_report),
        )
        if show_viewer:
            _hold_viewer(ik_ctx)
        print(
            f"place_error_mm={sim_report.place_error_mm:.3f} "
            f"home_drift_mm={sim_report.home_drift_mm:.3f} "
            f"metric_settle_ticks={sim_report.metric_settle_ticks}"
        )
        calibrated_adaptive = config.gripper is not None and is_calibrated_adaptive_gripper(config.gripper.adapter)
        if calibrated_adaptive:
            print(
                f"completed={sim_report.completed} timing={'PASS' if sim_report.timing_passed else 'FAIL'} "
                f"transport={'PASS' if sim_report.transport_passed else 'FAIL'}"
            )
        if getattr(sim_report, "error_code", 0):
            print(f"error_code={sim_report.error_code}")
        if sim_report.failure_reason:
            print(sim_report.failure_reason)
        return (
            0
            if sim_report.completed
            and sim_report.timing_passed
            and (not calibrated_adaptive or sim_report.transport_passed)
            and sim_report.place_error_mm < 50.0
            and sim_report.home_drift_mm < 10.0
            else 1
        )
    finally:
        genesis_for_ik.__exit__(None, None, None)


def _compile_pick_place_program(
    executor: str,
    calibration: Path | None,
    config: Any,
    kinematics: Any,
    urdf: Path,
    serial: str | None,
) -> CompiledManipulationProgram:
    if executor == "servo_j":
        print(
            "[ik-compile] compiling servo_j trajectory with ArmController...",
            flush=True,
        )
        ik_started = time.perf_counter()
        program, q_home = _compile_servo_j_offline(
            config,
            kinematics=kinematics,
            urdf=urdf,
            calibration=calibration,
            serial=serial,
        )
        _print_ik_compile_complete(program, elapsed_s=time.perf_counter() - ik_started)
        return CompiledManipulationProgram(program=program, q_home=q_home)
    return CompiledManipulationProgram(program=_build_program(config, kinematics))


def _scene_hash(config: Any) -> str:
    return _json_sha256({"task": dict(config.task.parameters), "contacts": dict(config.task.allowed_contacts)})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ufactory-pick-place", allow_abbrev=False)
    add_robot_arg(parser, default="xarm6")
    add_gripper_arg(
        parser,
        choices=PICK_PLACE_GRIPPER_CHOICES,
        default="default",
        help=(
            "Select end-effector variant "
            "(bio_gripper_g2, robotiq_2f_85, robotiq_2f_140, vacuum_gripper support xarm5/6/7 and uf850)"
        ),
    )
    parser.add_argument(
        "--vacuum-hardware-version",
        type=int,
        choices=(1, 2),
        default=1,
        help="Vacuum gripper hardware version (1: plug-in TGPIO 0/1, 2: contact TGPIO 3/4)",
    )
    parser.add_argument("--mode", default="sim", choices=EXECUTION_MODES)
    parser.add_argument("--executor", default=None, choices=EXECUTOR_CHOICES)
    parser.add_argument("--config", type=Path)
    add_backend_arg(
        parser,
        default=None,
        help="Override simulation.backend for Genesis (use cpu without a supported GPU)",
    )
    parser.add_argument("--print-config", action="store_true")
    add_ip_arg(parser)
    parser.add_argument("--calibration", type=Path)
    add_confirm_real_arg(parser)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--csv", type=Path, help="Simulation execution samples")
    parser.add_argument("--sim-report", type=Path, help="Simulation execution report")
    parser.add_argument("--position-mm", type=float)
    parser.add_argument("--speed-percent", type=float)
    parser.add_argument("--speed-mm-s", type=float)
    parser.add_argument("--transport-speed-mm-s", type=float)
    parser.add_argument("--force-percent", type=float)
    parser.add_argument(
        "--allow-approx-motion",
        action="store_true",
        help="Enable firmware-aligned DLS singularity avoidance (mirrors set_allow_approx_motion(True))",
    )
    add_viewer_arg(
        parser,
        default_open=False,
        help="Sim: force Genesis viewer; real: open kinematic mirror viewer (async, off servo path)",
    )
    parser.add_argument(
        "--visual-start-hold-s",
        type=float,
        default=0.5,
        help="With --visual on real mode: hold the initial mirror pose before streaming (seconds)",
    )
    parser.add_argument(
        "--arm-servo-delay",
        action="store_true",
        help="Sim: enable per-joint servo lag presets (delay_ms + lpf_tau_ms) on JointServoDrive",
    )
    parser.add_argument(
        "--arm-feedforward",
        action="store_true",
        help="Sim: enable ArmController gravity feedforward torque port alongside JointServoDrive",
    )
    parser.add_argument(
        "--collision-sensitivity",
        type=int,
        choices=range(6),
        default=0,
        help="Sim: enable C31 current-dynamics collision detection (0=off, 1..5=sensitivity)",
    )
    parser.add_argument(
        "--collision-rebound",
        action="store_true",
        help="Sim: execute post-collision joint rebound when C31 triggers",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    robot_name = canonical_robot_name(args.robot)
    if args.visual_start_hold_s < 0.0:
        parser.error("--visual-start-hold-s must be non-negative")
    if args.visual and args.mode in {"dry-run", "sdk-sim"}:
        parser.error("--visual is only supported with --mode sim or --mode real")
    if args.mode != "sim" and (args.collision_sensitivity > 0 or args.collision_rebound):
        parser.error("--collision-sensitivity and --collision-rebound require --mode sim")

    mode_error = gripper_mode_error("pick_place", robot_name, args.gripper, args.mode)
    if mode_error is not None:
        parser.error(mode_error)

    # Refuse before any configuration, controller connection or SDK simulation.
    if args.mode == "real" and not args.confirm_real:
        parser.error("real pick-place motion requires --confirm-real")

    bio_sim_options: dict[str, Any] | None = None
    selected_cap = find_end_effector_capability(args.gripper)
    if selected_cap is not None and selected_cap.actuation_kind is GripperActuationKind.LEAD_SCREW_PARALLEL:
        if not supports_end_effector(robot_name, selected_cap.name):
            supported_robots = supported_robot_names_for_end_effector(selected_cap.name)
            robot_list = (
                f"{', '.join(supported_robots[:-1])} or {supported_robots[-1]}"
                if len(supported_robots) > 1
                else supported_robots[0]
            )
            parser.error(f"--gripper {selected_cap.name} requires --robot {robot_list}")
        if args.mode == "sim":
            bio_sim_options = _bio_sim_options(parser, args)
        elif (
            any(
                getattr(args, name) is not None
                for name in (
                    "position_mm",
                    "speed_percent",
                    "force_percent",
                    "speed_mm_s",
                    "transport_speed_mm_s",
                )
            )
            or args.csv
            or args.sim_report
        ):
            parser.error("Bio Gripper G2 simulation speed/force/record flags require --mode sim")
    else:
        bio_only = [flag for name, flag in _BIO_ONLY_FLAGS if getattr(args, name) is not None]
        if bio_only:
            parser.error(f"{', '.join(bio_only)}: only supported with --gripper bio_gripper_g2")

    if args.executor is None:
        args.executor = (
            selected_cap.default_sim_executor if bio_sim_options is not None and selected_cap is not None else "servo_j"
        )
    sim_section = simulation_section_for_gripper(args.gripper)
    # Bio G2 replay speed/force flags are replay parameters, not runtime-config overrides.
    gripper_overrides = (
        {}
        if bio_sim_options is not None
        else {
            f"simulation.{sim_section}.{name}": getattr(args, name)
            for name in ("position_mm", "speed_percent", "force_percent")
            if getattr(args, name) is not None
        }
    )
    if args.mode != "sim" and (gripper_overrides or args.csv or args.sim_report):
        parser.error("percentage commands and execution records require --mode sim")
    cli_overrides: dict[str, Any] = dict(gripper_overrides)
    if args.allow_approx_motion:
        cli_overrides["motion.allow_approx_motion"] = True
    selected_gripper = None if args.gripper == "default" else args.gripper
    try:
        config = load_runtime_config(
            robot_name,
            gripper=selected_gripper,
            config_path=args.config,
            overrides=cli_overrides,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.mode == "sim" and config.gripper is not None and is_calibrated_adaptive_gripper(config.gripper.adapter):
        cfg_section = simulation_section_for_gripper(config.gripper.adapter)
        if getattr(config.simulation, cfg_section).speed_percent <= 0:
            label = "Robotiq" if cfg_section == "robotiq" else "G2"
            parser.error(f"automatic {label} manipulation requires --speed-percent > 0")
    if args.backend is not None:
        config = override_simulation_backend(config, args.backend)
    if args.print_config:
        print(dump_runtime_config(config), end="")
        return 0
    if bio_sim_options is not None:
        return _run_bio_sim(args, config, bio_sim_options)
    if args.mode == "real":
        gripper_error = real_gripper_error(config, task_label="pick-place")
        if gripper_error is not None:
            parser.error(gripper_error)
    if args.mode == "sim" or args.visual:
        require_genesis_capabilities(
            pbr=True,
            deferred_viewer=bool(args.visual) or bool(config.simulation.show_viewer),
        )
    if args.mode == "sim":
        return _run_sim(args, config)

    ip = None
    if args.mode in {"sdk-sim", "real"}:
        ip = resolve_ip(
            args.ip,
            parser=parser,
            required=True,
            message="--ip or XARM_IP is required for sdk-sim/real",
        )
        if args.calibration is None:
            parser.error("--calibration is required for sdk-sim/real")

    request = ManipulationWorkflowRequest(
        config=config,
        task_label="pick-place",
        mode=args.mode,
        executor=args.executor,
        ip=ip,
        calibration=args.calibration,
        report=args.report,
        default_sdk_evidence_path=Path("reports") / f"sdk_sim_{config.robot.key}.json",
        confirm_real=bool(args.confirm_real),
        visual=bool(args.visual),
        vacuum_hardware_version=int(args.vacuum_hardware_version),
    )
    hooks = ManipulationWorkflowHooks(
        build_backends=lambda cfg, urdf: _backends(cfg, urdf),
        compile_program=lambda cfg, kinematics, urdf, serial: _compile_pick_place_program(
            args.executor,
            args.calibration,
            cfg,
            kinematics,
            urdf,
            serial,
        ),
        scene_sha256=_scene_hash,
        home_xyz_m=_home_xyz_m,
        start_mirror=lambda approved, kinematics, _urdf: _start_real_mirror(
            args,
            config,
            approved,
            kinematics,
        ),
        print_summary=_print_summary,
        connect=_connect,
        get_robot_sn=get_robot_sn,
        validate_robot_identity=_validate_robot_identity,
        model_and_hashes=_model_and_hashes,
        create_safety_gate=create_safety_gate,
        print_preflight_start=_print_preflight_start,
        print_preflight_complete=_print_preflight_complete,
        print_preflight_violation_summary=_print_preflight_violation_summary,
        write_json=_write_json,
        read_tcp_offset=read_tcp_offset,
        check_controller_tcp_offset=check_controller_tcp_offset,
        resolve_tool_tcp_spec=resolve_tool_tcp_spec,
        transport_factory=XArmTransport,
        ensure_program_start=_ensure_program_start,
        ensure_cartesian_program_start=_ensure_cartesian_program_start,
        sdk_sim_feedback=_sdk_sim_feedback,
        validate_sdk_simulation=validate_sdk_simulation,
        program_sha256=program_sha256,
        resolve_sdk_evidence_path=lambda report, default: sdk_evidence_path(report, default=default),
        print_sdk_sim_failures=print_sdk_sim_failures,
        read_q=_read_q,
        prime_first_movej_sample=prime_first_movej_sample,
        prepare_real_gripper_sender=prepare_real_gripper_sender,
        execute_real=execute_real,
        shutdown_real_gripper=shutdown_real_gripper,
        print_real_execution_summary=print_real_execution_summary,
    )
    return run_manipulation_workflow(request, hooks)


if __name__ == "__main__":
    raise SystemExit(main())

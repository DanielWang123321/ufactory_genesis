"""Shared Genesis GLB viewer helpers for UFACTORY robots."""

from __future__ import annotations

import time

import numpy as np
import torch

from ufactory.simulation import (
    GenesisRuntimeManager,
    configure_cache_environment,
    forward_kinematics,
    make_rigid_options,
)

configure_cache_environment()

import genesis as gs

from ufactory.grippers.bio_g2 import BioGripperG2, bio_gripper_g2_defaults
from ufactory.grippers.g2 import g2_gripper_defaults
from ufactory.grippers.lite6 import lite6_gripper_defaults
from ufactory.grippers.robotiq import get_robotiq_spec
from ufactory.robots.paths import robot_urdf
from ufactory.robots.registry import RobotModelSpec, joint_names
from ufactory.robots.runtime import get_robot_runtime_profile
from ufactory.simulation.collision import configure_lite6_collision_filters
from ufactory.visualization.demo_settings import check_demo_settings, default_demo_position_mm
from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface
from ufactory.visualization.gripper_demo_cycle import setup_bio_g2_pd
from ufactory.visualization.gripper_g2_viewer import (
    control_gripper_pose,
    get_g2_demo_cycle,
    gripper_dof_indices,
    set_gripper_pose,
    setup_gripper_pd,
    step_gripper_demo_target,
)
from ufactory.visualization.lite6_gripper_viewer import (
    control_lite6_gripper_pose,
    get_lite6_gripper_demo_cycle,
    lite6_gripper_dof_indices,
    set_lite6_gripper_pose,
    setup_lite6_gripper_pd,
    step_lite6_gripper_demo_target,
)
from ufactory.visualization.robotiq_viewer import (
    control_robotiq_pose,
    get_robotiq_demo_cycle,
    robotiq_dof_indices,
    set_robotiq_pose,
    setup_robotiq_pd,
    step_robotiq_demo_target,
)
from ufactory.visualization.viewer import start_deferred_viewer

TCP_MARKER_RADIUS = 0.008


def resolve_robot_link(robot, name: str):
    available = {link.name.split("/")[-1]: link for link in robot.links}
    if name not in available:
        raise KeyError(f"Link not found: {name}. Available: {sorted(available)}")
    return available[name]


def add_tcp_marker(scene):
    """Red sphere at DH TCP (EE flange); visual only, no collision."""
    return scene.add_entity(
        gs.morphs.Sphere(
            radius=TCP_MARKER_RADIUS,
            fixed=True,
            collision=False,
        ),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ColorTexture(color=(1.0, 0.0, 0.0)),
        ),
    )


def add_base_axes(scene, *, length: float = 0.25, radius: float = 0.004) -> list:
    """Temporary robot-base RGB axes at the origin (X red / Y green / Z blue)."""
    half = 0.5 * float(length)
    specs = (
        ((half, 0.0, 0.0), (0.0, 90.0, 0.0), (1.0, 0.0, 0.0)),  # +X
        ((0.0, half, 0.0), (-90.0, 0.0, 0.0), (0.0, 1.0, 0.0)),  # +Y
        ((0.0, 0.0, half), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),  # +Z
    )
    markers = []
    for pos, euler, color in specs:
        markers.append(
            scene.add_entity(
                gs.morphs.Cylinder(
                    height=float(length),
                    radius=float(radius),
                    pos=pos,
                    euler=euler,
                    fixed=True,
                    collision=False,
                ),
                surface=gs.surfaces.Rough(
                    diffuse_texture=gs.textures.ColorTexture(color=color),
                ),
            )
        )
    return markers


def update_tcp_marker(marker, ee_link) -> None:
    marker.set_pos(ee_link.get_pos())


def setup_arm_pd(
    robot,
    dof_idx: list[int],
    profile: RobotModelSpec,
    *,
    dynamics_profile: str | None = None,
):
    from ufactory.dynamics.calibration import apply_arm_joint_dynamics

    runtime = get_robot_runtime_profile(profile.key)
    if hasattr(torch, "Tensor"):
        from ufactory.simulation import JointServoDrive

        JointServoDrive.configure_entity(
            robot,
            dof_idx,
            runtime_profile=runtime,
            dynamics_profile=dynamics_profile,
        )
        return JointServoDrive.from_runtime_profile(
            runtime,
            enable_delay=False,
            enable_integral=True,
            num_envs=max(1, int(getattr(robot, "n_envs", 0))),
            device=getattr(gs, "device", "cpu"),
            dtype=getattr(gs, "tc_float", torch.float32),
        )
    robot.set_dofs_kp(np.array(runtime.arm.kp), dof_idx)
    robot.set_dofs_kv(np.array(runtime.arm.kv), dof_idx)
    robot.set_dofs_force_range(
        np.array(runtime.arm.force_lower),
        np.array(runtime.arm.force_upper),
        dof_idx,
    )
    apply_arm_joint_dynamics(robot, dof_idx, runtime, dynamics_profile=dynamics_profile)
    return None


def _hold_viewer_arm(
    robot,
    arm_dof_idx: list[int],
    target_q: np.ndarray,
    *,
    arm_servo: object | None,
    dt_s: float,
) -> None:
    if arm_servo is not None and all(
        hasattr(robot, attr) for attr in ("get_dofs_position", "get_dofs_velocity", "control_dofs_position_velocity")
    ):
        from ufactory.simulation import step_arm_servo

        step_arm_servo(
            robot,
            arm_dof_idx,
            target_q,
            dt_s=dt_s,
            arm_servo=arm_servo,
            target_qd=np.zeros(len(arm_dof_idx), dtype=np.float64),
        )
    else:
        robot.control_dofs_position(target_q, arm_dof_idx)


def _to_numpy3(pos) -> np.ndarray:
    if hasattr(pos, "cpu"):
        pos = pos.cpu().numpy()
    return np.asarray(pos).reshape(-1)[:3]


def _link_world_positions(robot, link_names: tuple[str, ...]) -> dict[str, list[float]]:
    available = {link.name.split("/")[-1]: link for link in robot.links}
    out = {}
    for name in link_names:
        if name not in available:
            continue
        arr = _to_numpy3(available[name].get_pos())
        out[name] = [float(x) for x in arr]
    return out


def _fk_link_pos(robot, ee_link, qpos_np: np.ndarray) -> np.ndarray:
    qpos_t = torch.tensor(qpos_np, dtype=torch.float32, device=gs.device)
    links_pos, _ = forward_kinematics(robot, qpos_t)
    idx = int(ee_link.idx_local)
    if links_pos.ndim == 2:
        return links_pos[idx].cpu().numpy()
    return links_pos[0, idx].cpu().numpy()


def run_glb_diagnose(profile: RobotModelSpec, glb_path: str, *, backend: str = "gpu") -> None:
    """Headless diagnostic: arm link poses of the GLB visual URDF ``glb_path`` against the STL URDF.

    ``glb_path`` is the bare arm or a combo from ``robot_visual_glb_urdf`` (end effector, camera,
    F/T sensor, mounting plate); only the arm links are compared.
    """
    stl_path = robot_urdf(profile.key)
    link_names = tuple(["link_base"] + [f"link{i}" for i in range(1, profile.dof + 1)])

    with GenesisRuntimeManager.for_backend(backend):

        def load_robot(urdf_path: str, use_glb: bool = False):
            scene = gs.Scene(
                show_viewer=False,
                sim_options=gs.options.SimOptions(dt=1.0 / 250.0, substeps=2),
                rigid_options=make_rigid_options(gs),
            )
            morph = gs.morphs.URDF(file=urdf_path, pos=(0.0, 0.0, 0.0), fixed=True)
            if use_glb:
                with glb_pbr_surfaces():
                    robot = scene.add_entity(morph, surface=glb_view_surface())
            else:
                robot = scene.add_entity(morph)
            configure_lite6_collision_filters(robot)
            scene.build()
            return robot, scene, _link_world_positions(robot, link_names)

        _, _, stl_pos = load_robot(stl_path)
        robot, scene, glb_pos = load_robot(glb_path, use_glb=True)

        max_delta_mm = 0.0
        for link in set(stl_pos) & set(glb_pos):
            delta = float(np.linalg.norm(np.array(stl_pos[link]) - np.array(glb_pos[link])) * 1000)
            max_delta_mm = max(max_delta_mm, delta)
        print(f"max link pose delta STL vs GLB: {max_delta_mm:.3f} mm")

        runtime = get_robot_runtime_profile(profile.key)
        joint_map = {j.name.split("/")[-1]: j for j in robot.joints}
        arm_dof_idx = [joint_map[n].dofs_idx_local[0] for n in runtime.arm.joint_names if n in joint_map]
        if arm_dof_idx:
            home = np.asarray(runtime.arm.home_qpos, dtype=np.float64)
            robot.set_dofs_position(home[: len(arm_dof_idx)], arm_dof_idx)
            for _ in range(5):
                scene.step()
        ee_link = resolve_robot_link(robot, runtime.arm.ee_link)
        qpos = robot.get_dofs_position()
        if hasattr(qpos, "cpu"):
            qpos = qpos.cpu().numpy()
        fk_pos = _fk_link_pos(robot, ee_link, np.asarray(qpos).reshape(-1))
        ee_pos = _to_numpy3(ee_link.get_pos())
        fk_delta_mm = float(np.linalg.norm(fk_pos - ee_pos) * 1000)
        print(f"{runtime.arm.ee_link} get_pos vs forward_kinematics: {fk_delta_mm:.4f} mm")


def _set_gripper_kinematic(robot, all_gripper_dof_idx: list[int], value: float) -> None:
    if not all_gripper_dof_idx:
        return
    robot.set_dofs_position(
        np.full(len(all_gripper_dof_idx), value),
        all_gripper_dof_idx,
        zero_velocity=True,
    )


def _disable_robot_pd(robot, dof_idx: list[int]) -> None:
    """Zero PD gains so scene.step() does not apply position control forces."""
    if not dof_idx:
        return
    n = len(dof_idx)
    zeros = np.zeros(n)
    robot.set_dofs_kp(zeros, dof_idx)
    robot.set_dofs_kv(zeros, dof_idx)
    robot.set_dofs_force_range(zeros, zeros, dof_idx)


def _apply_kinematic_hold(
    robot,
    arm_dof_idx: list[int],
    arm_q: np.ndarray,
    *,
    hold_arm: bool,
    hold_gripper: bool,
    all_gripper_dof_idx: list[int],
    all_lite6_gripper_dof_idx: list[int],
    all_bio_gripper_g2_dof_idx: list[int],
    bio_gripper: BioGripperG2 | None = None,
    all_robotiq_dof_idx: list[int] | None = None,
    robotiq_open_drive: float | None = None,
) -> None:
    """Visual-only hold: teleport joints after physics step, no PD."""
    if hold_arm and arm_dof_idx:
        robot.set_dofs_position(arm_q[: len(arm_dof_idx)], arm_dof_idx, zero_velocity=True)
    if not hold_gripper:
        return
    if all_gripper_dof_idx:
        _set_gripper_kinematic(robot, all_gripper_dof_idx, g2_gripper_defaults().open_drive)
    elif all_robotiq_dof_idx and robotiq_open_drive is not None:
        _set_gripper_kinematic(robot, all_robotiq_dof_idx, robotiq_open_drive)
    elif all_lite6_gripper_dof_idx:
        _set_gripper_kinematic(robot, all_lite6_gripper_dof_idx, lite6_gripper_defaults().open_drive)
    elif all_bio_gripper_g2_dof_idx and bio_gripper is not None:
        # Bio Gripper G2 mirrors the left finger (-1), so hold the open pose through the
        # controller rather than writing the same value to both finger DOFs.
        bio_gripper.set_pose(bio_gripper_g2_defaults().open_drive)


def _kinematic_step(
    scene,
    robot,
    *,
    arm_kinematic_hold: bool,
    idle_gripper_kinematic_hold: bool,
    arm_dof_idx: list[int],
    home: np.ndarray,
    all_gripper_dof_idx: list[int],
    all_lite6_gripper_dof_idx: list[int],
    all_bio_gripper_g2_dof_idx: list[int],
    bio_gripper: BioGripperG2 | None = None,
    all_robotiq_dof_idx: list[int] | None = None,
    robotiq_open_drive: float | None = None,
    arm_target: np.ndarray | None = None,
) -> None:
    """Advance sim one step; held DOFs are teleported immediately before and after."""
    hold_needed = arm_kinematic_hold or idle_gripper_kinematic_hold
    if hold_needed:
        _apply_kinematic_hold(
            robot,
            arm_dof_idx,
            home if arm_target is None else arm_target,
            hold_arm=arm_kinematic_hold,
            hold_gripper=idle_gripper_kinematic_hold,
            all_gripper_dof_idx=all_gripper_dof_idx,
            all_lite6_gripper_dof_idx=all_lite6_gripper_dof_idx,
            all_bio_gripper_g2_dof_idx=all_bio_gripper_g2_dof_idx,
            bio_gripper=bio_gripper,
            all_robotiq_dof_idx=all_robotiq_dof_idx,
            robotiq_open_drive=robotiq_open_drive,
        )
        scene.step(update_visualizer=False)
        _apply_kinematic_hold(
            robot,
            arm_dof_idx,
            home if arm_target is None else arm_target,
            hold_arm=arm_kinematic_hold,
            hold_gripper=idle_gripper_kinematic_hold,
            all_gripper_dof_idx=all_gripper_dof_idx,
            all_lite6_gripper_dof_idx=all_lite6_gripper_dof_idx,
            all_bio_gripper_g2_dof_idx=all_bio_gripper_g2_dof_idx,
            bio_gripper=bio_gripper,
            all_robotiq_dof_idx=all_robotiq_dof_idx,
            robotiq_open_drive=robotiq_open_drive,
        )
        visualizer = getattr(scene, "visualizer", None)
        if getattr(visualizer, "viewer", None) is not None:
            visualizer.update(force=False)
    else:
        scene.step()


# Genesis viewer joint demo: smooth playback at 50°/s equivalent in rad/s.
_ARM_DEMO_SPEED_RAD_S = float(np.radians(50.0))
_ARM_DEMO_DT = 0.01


def _step_joint_toward(current: np.ndarray, goal: np.ndarray, max_step: float) -> np.ndarray:
    delta = goal - current
    max_abs = float(np.max(np.abs(delta)))
    if max_abs <= max_step:
        return goal.copy()
    return current + delta * (max_step / max_abs)


class _ArmJointDemo:
    """Smooth joint-space waypoint playback (kinematic), not stiff PD tracking."""

    def __init__(self, poses: list[np.ndarray], n_dof: int, *, dt_s: float = _ARM_DEMO_DT) -> None:
        self._poses = poses
        self._n = n_dof
        self._idx = 0
        self._max_step = _ARM_DEMO_SPEED_RAD_S * float(dt_s)
        self.current = poses[0][:n_dof].copy()
        self.goal = poses[0][:n_dof].copy()
        self.finished = len(poses) <= 1

    def step(self) -> tuple[np.ndarray, np.ndarray, bool]:
        if self.finished:
            return self.current.copy(), self.current.copy(), True
        prev = self.current.copy()
        self.current = _step_joint_toward(self.current, self.goal, self._max_step)
        if np.allclose(self.current, self.goal, atol=1e-4):
            if self._idx >= len(self._poses) - 1:
                self.finished = True
                return prev, self.current.copy(), True
            self._idx += 1
            self.goal = self._poses[self._idx][: self._n].copy()
        return prev, self.current.copy(), False


def run_glb_viewer(
    profile: RobotModelSpec,
    urdf_path: str,
    *,
    headless: bool = False,
    pd_demo: bool = False,
    gripper_demo: bool = False,
    show_tcp: bool = False,
    show_base_axes: bool = False,
    backend: str = "gpu",
    position_mm: float | None = None,
    speed_percent: float = 50,
    force_percent: float = 50,
    speed_mm_s: float | None = None,
    headless_steps: int = 3000,
    floor_z: float = 0.0,
) -> dict | None:
    import xml.etree.ElementTree as ET

    urdf_root = ET.parse(urdf_path).getroot()
    has_ft_sensor = any((link.get("name") or "").startswith("ft_sensor_") for link in urdf_root.findall("link"))
    calibrated_g2 = gripper_demo and urdf_root.find("./joint[@name='drive_joint']") is not None
    calibrated_robotiq = None
    if gripper_demo:
        if urdf_root.find("./joint[@name='robotiq_2f_85_drive_joint']") is not None:
            calibrated_robotiq = "robotiq_2f_85"
        elif urdf_root.find("./joint[@name='robotiq_2f_140_drive_joint']") is not None:
            calibrated_robotiq = "robotiq_2f_140"
    calibrated_bio_g2 = (
        gripper_demo and urdf_root.find("./joint[@name='bio_gripper_g2_right_finger_joint']") is not None
    )
    calibrated_dynamic = calibrated_g2 or calibrated_bio_g2 or calibrated_robotiq is not None
    demo_gripper = (
        "gripper_g2" if calibrated_g2 else calibrated_robotiq or ("bio_gripper_g2" if calibrated_bio_g2 else None)
    )
    if demo_gripper is None:
        resolved_position_mm = 0.0 if position_mm is None else float(position_mm)
    else:
        resolved_position_mm = float(default_demo_position_mm(demo_gripper) if position_mm is None else position_mm)
        check_demo_settings(
            demo_gripper,
            position_mm=resolved_position_mm,
            speed_percent=speed_percent,
            force_percent=force_percent,
            speed_mm_s=speed_mm_s,
        )
    with GenesisRuntimeManager.for_backend(backend, show_viewer=not headless):
        return _run_glb_viewer_in_session(
            profile=profile,
            urdf_path=urdf_path,
            headless=headless,
            pd_demo=pd_demo,
            gripper_demo=gripper_demo,
            show_tcp=show_tcp,
            show_base_axes=show_base_axes,
            resolved_position_mm=resolved_position_mm,
            speed_percent=speed_percent,
            force_percent=force_percent,
            speed_mm_s=speed_mm_s,
            headless_steps=headless_steps,
            floor_z=floor_z,
            calibrated_g2=calibrated_g2,
            calibrated_robotiq=calibrated_robotiq,
            calibrated_bio_g2=calibrated_bio_g2,
            calibrated_dynamic=calibrated_dynamic,
            has_ft_sensor=has_ft_sensor,
        )


def _run_glb_viewer_in_session(
    *,
    profile: RobotModelSpec,
    urdf_path: str,
    headless: bool,
    pd_demo: bool,
    gripper_demo: bool,
    show_tcp: bool,
    show_base_axes: bool,
    resolved_position_mm: float,
    speed_percent: float,
    force_percent: float,
    speed_mm_s: float | None,
    headless_steps: int,
    floor_z: float,
    calibrated_g2: bool,
    calibrated_robotiq: str | None,
    calibrated_bio_g2: bool,
    calibrated_dynamic: bool,
    has_ft_sensor: bool = False,
) -> dict | None:
    from ufactory.config.models import resolve_firmware_control_rate_hz

    step_dt = 1.0 / resolve_firmware_control_rate_hz(has_ft_sensor=has_ft_sensor)
    scene = gs.Scene(
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.5, -1.5, 1.5),
            camera_lookat=(0.0, 0.0, 0.4),
            camera_fov=40,
            refresh_rate=60,
        ),
        sim_options=gs.options.SimOptions(dt=step_dt, substeps=2),
        rigid_options=(
            make_rigid_options(gs, constraint_timeconst=max(0.005, step_dt))
            if calibrated_dynamic
            else make_rigid_options(gs)
        ),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", pos=(0.0, 0.0, float(floor_z)), fixed=True))
    with glb_pbr_surfaces():
        robot = scene.add_entity(
            gs.morphs.URDF(
                file=urdf_path,
                pos=(0.0, 0.0, 0.0),
                fixed=True,
            ),
            surface=glb_view_surface(),
        )
    robot._ufactory_viewer_dt_s = step_dt
    tcp_marker = None
    if show_tcp and not headless:
        tcp_marker = add_tcp_marker(scene)
    if show_base_axes and not headless:
        add_base_axes(scene)
        print("Base axes: X=red, Y=green, Z=blue (robot base origin)")
    configure_lite6_collision_filters(robot)
    if calibrated_dynamic:
        scene.build(n_envs=1)
    else:
        scene.build()

    jnames = joint_names(profile)
    home = np.zeros(profile.dof)
    joint_map = {j.name.split("/")[-1]: j for j in robot.joints}
    arm_dof_idx = [joint_map[n].dofs_idx_local[0] for n in jnames if n in joint_map]
    if calibrated_dynamic:
        from ufactory.kinematics.genesis import solve_link6_ik

        # Neutral xArm poses put gripper fingers through the ground. Initialize a
        # reachable gripper-down pose before starting physical opening/closing.
        home_z = 0.40 if calibrated_robotiq == "robotiq_2f_140" else 0.35
        home = solve_link6_ik(
            robot,
            resolve_robot_link(robot, profile.ee_link),
            (0.30, 0.0, home_z),
            arm_dof_idx=arm_dof_idx,
            init_qpos=np.asarray(get_robot_runtime_profile(profile.key).arm.default_qpos),
        )
    gripper_dof_idx, all_gripper_dof_idx = gripper_dof_indices(robot)
    robotiq_variant, robotiq_dof_idx, all_robotiq_dof_idx = robotiq_dof_indices(robot)
    robotiq_open_drive = (
        get_robotiq_spec(robotiq_variant).linkage.drive_lower_rad if robotiq_variant is not None else None
    )
    lite6_gripper_dof_idx, all_lite6_gripper_dof_idx = lite6_gripper_dof_indices(robot)
    # Use BioGripperG2 class for discovery and control (preferred API).
    bio_gripper = BioGripperG2(robot, demo_dt=step_dt)
    bio_gripper_g2_dof_idx = bio_gripper.drive_dof_idx
    all_bio_gripper_g2_dof_idx = bio_gripper.all_dof_idx
    arm_kinematic_hold = not pd_demo and not calibrated_dynamic
    idle_gripper_kinematic_hold = not gripper_demo

    ee_link = None
    if tcp_marker is not None:
        ee_link = resolve_robot_link(robot, profile.ee_link)
        print(f"TCP marker: {profile.ee_link} (DH flange, no tool)")

    held_dof_idx: list[int] = []
    if arm_kinematic_hold:
        held_dof_idx.extend(arm_dof_idx)
    if idle_gripper_kinematic_hold:
        held_dof_idx.extend(
            all_gripper_dof_idx or all_robotiq_dof_idx or all_lite6_gripper_dof_idx or all_bio_gripper_g2_dof_idx
        )
    if held_dof_idx:
        _disable_robot_pd(robot, sorted(set(held_dof_idx)))
    if arm_kinematic_hold or idle_gripper_kinematic_hold:
        _apply_kinematic_hold(
            robot,
            arm_dof_idx,
            home,
            hold_arm=arm_kinematic_hold,
            hold_gripper=idle_gripper_kinematic_hold,
            all_gripper_dof_idx=all_gripper_dof_idx,
            all_lite6_gripper_dof_idx=all_lite6_gripper_dof_idx,
            all_bio_gripper_g2_dof_idx=all_bio_gripper_g2_dof_idx,
            bio_gripper=bio_gripper,
            all_robotiq_dof_idx=all_robotiq_dof_idx,
            robotiq_open_drive=robotiq_open_drive,
        )
    arm_servo = None
    if pd_demo and arm_dof_idx:
        arm_servo = setup_arm_pd(robot, arm_dof_idx, profile)
        robot.set_dofs_position(home[: len(arm_dof_idx)], arm_dof_idx)
        if arm_servo is not None:
            from ufactory.simulation import reset_arm_servo

            reset_arm_servo(arm_servo, home[: len(arm_dof_idx)])
        _hold_viewer_arm(robot, arm_dof_idx, home[: len(arm_dof_idx)], arm_servo=arm_servo, dt_s=step_dt)
    elif calibrated_dynamic and arm_dof_idx:
        # A dynamic gripper needs a physically held arm. Zeroing arm effort
        # and teleporting it after each tick injects acceleration into the
        # compliant mimic linkage during every intermediate substep.
        arm_servo = setup_arm_pd(robot, arm_dof_idx, profile)
        robot.set_dofs_position(home[: len(arm_dof_idx)], arm_dof_idx, zero_velocity=True)
        if arm_servo is not None:
            from ufactory.simulation import reset_arm_servo

            reset_arm_servo(arm_servo, home[: len(arm_dof_idx)])
        _hold_viewer_arm(robot, arm_dof_idx, home[: len(arm_dof_idx)], arm_servo=arm_servo, dt_s=step_dt)
    if gripper_demo and gripper_dof_idx:
        robot._ufactory_g2_demo_settings = (resolved_position_mm, speed_percent, force_percent)
        setup_gripper_pd(robot, gripper_dof_idx, all_gripper_dof_idx)
        set_gripper_pose(robot, gripper_dof_idx, all_gripper_dof_idx, g2_gripper_defaults().open_drive)
    elif gripper_demo and robotiq_variant is not None and robotiq_dof_idx:
        assert robotiq_open_drive is not None
        robot._ufactory_robotiq_demo_settings = (resolved_position_mm, speed_percent, force_percent)
        setup_robotiq_pd(robot, robotiq_variant, robotiq_dof_idx, all_robotiq_dof_idx)
        set_robotiq_pose(robot, robotiq_variant, robotiq_dof_idx, all_robotiq_dof_idx, robotiq_open_drive)
    elif gripper_demo and lite6_gripper_dof_idx:
        setup_lite6_gripper_pd(robot, lite6_gripper_dof_idx, all_lite6_gripper_dof_idx)
        set_lite6_gripper_pose(
            robot,
            lite6_gripper_dof_idx,
            all_lite6_gripper_dof_idx,
            lite6_gripper_defaults().open_drive,
        )
    elif gripper_demo and bio_gripper_g2_dof_idx:
        robot._ufactory_bio_g2_demo_settings = (
            resolved_position_mm,
            speed_percent,
            force_percent,
            speed_mm_s,
        )
        setup_bio_g2_pd(robot, bio_gripper)
        bio_gripper.set_pose(bio_gripper_g2_defaults().open_drive)

    warmup_steps = 3 if arm_kinematic_hold or calibrated_dynamic else 100
    for _ in range(warmup_steps):
        if calibrated_g2:
            control_gripper_pose(robot, gripper_dof_idx, all_gripper_dof_idx, g2_gripper_defaults().open_drive)
        elif calibrated_robotiq is not None and robotiq_open_drive is not None:
            control_robotiq_pose(robot, calibrated_robotiq, robotiq_dof_idx, all_robotiq_dof_idx, robotiq_open_drive)
        elif calibrated_bio_g2:
            bio_gripper.control_pose(bio_gripper_g2_defaults().open_drive)
        if pd_demo and arm_dof_idx:
            _hold_viewer_arm(robot, arm_dof_idx, home[: len(arm_dof_idx)], arm_servo=arm_servo, dt_s=step_dt)
        if tcp_marker is not None and ee_link is not None:
            update_tcp_marker(tcp_marker, ee_link)
        _kinematic_step(
            scene,
            robot,
            arm_kinematic_hold=arm_kinematic_hold,
            idle_gripper_kinematic_hold=idle_gripper_kinematic_hold,
            arm_dof_idx=arm_dof_idx,
            home=home,
            all_gripper_dof_idx=all_gripper_dof_idx,
            all_lite6_gripper_dof_idx=all_lite6_gripper_dof_idx,
            all_bio_gripper_g2_dof_idx=all_bio_gripper_g2_dof_idx,
            bio_gripper=bio_gripper,
            all_robotiq_dof_idx=all_robotiq_dof_idx,
            robotiq_open_drive=robotiq_open_drive,
        )

    if headless and not calibrated_dynamic and not gripper_demo:
        return None
    if not headless:
        start_deferred_viewer(scene)

    if gripper_demo:
        print(f"Viewer: {profile.key} — gripper open/close demo")
    elif pd_demo:
        print(f"Viewer: {profile.key} — joint motion demo ({_ARM_DEMO_SPEED_RAD_S:.4f} rad/s, once)")
    else:
        print(f"Viewer: {profile.key} ({profile.dof} DOF). Close window or Ctrl+C to exit.")

    joint_demo = (
        _ArmJointDemo(_demo_poses(profile), len(arm_dof_idx), dt_s=step_dt) if pd_demo and arm_dof_idx else None
    )
    demo_done_announced = False
    step = 0
    last_gripper_phase: str | None = None
    g2_gaps = []
    while True:
        tick_start = time.perf_counter()
        arm_target = None
        if joint_demo is not None and not joint_demo.finished:
            _, q, _ = joint_demo.step()
            robot.set_dofs_position(q, arm_dof_idx, zero_velocity=True)
            arm_target = q
        elif joint_demo is not None:
            if not demo_done_announced:
                print("  Joint motion demo complete.")
                demo_done_announced = True
            robot.set_dofs_position(joint_demo.current, arm_dof_idx, zero_velocity=True)
            arm_target = joint_demo.current
        active_cycle = None
        if gripper_demo and gripper_dof_idx:
            active_cycle = get_g2_demo_cycle(robot, dt=step_dt)
            target_drive, label = step_gripper_demo_target(robot, dt=step_dt)
            if label != last_gripper_phase:
                print(f"  Gripper target: {label}")
                last_gripper_phase = label
            control_gripper_pose(
                robot,
                gripper_dof_idx,
                all_gripper_dof_idx,
                target_drive,
            )
        elif gripper_demo and robotiq_variant is not None and robotiq_dof_idx:
            active_cycle = get_robotiq_demo_cycle(robot, robotiq_variant, dt=step_dt)
            target_drive, label = step_robotiq_demo_target(robot, robotiq_variant, dt=step_dt)
            if label != last_gripper_phase:
                print(f"  Robotiq gripper target: {label}")
                last_gripper_phase = label
            control_robotiq_pose(
                robot,
                robotiq_variant,
                robotiq_dof_idx,
                all_robotiq_dof_idx,
                target_drive,
            )
        elif gripper_demo and lite6_gripper_dof_idx:
            active_cycle = get_lite6_gripper_demo_cycle(robot, lite6_gripper_dof_idx, dt=step_dt)
            target_drive, label = step_lite6_gripper_demo_target(robot, lite6_gripper_dof_idx, dt=step_dt)
            if label != last_gripper_phase:
                print(f"  Lite6 gripper target: {label}")
                last_gripper_phase = label
            control_lite6_gripper_pose(
                robot,
                lite6_gripper_dof_idx,
                all_lite6_gripper_dof_idx,
                target_drive,
            )
        elif gripper_demo and bio_gripper_g2_dof_idx:
            active_cycle = bio_gripper
            target_drive, label = bio_gripper.step_demo_target()
            if label != last_gripper_phase:
                print(f"  Bio Gripper G2 target: {label}")
                last_gripper_phase = label
            bio_gripper.control_pose(target_drive)
        if tcp_marker is not None and ee_link is not None:
            update_tcp_marker(tcp_marker, ee_link)
        _kinematic_step(
            scene,
            robot,
            arm_kinematic_hold=arm_kinematic_hold,
            idle_gripper_kinematic_hold=idle_gripper_kinematic_hold,
            arm_dof_idx=arm_dof_idx,
            home=home,
            all_gripper_dof_idx=all_gripper_dof_idx,
            all_lite6_gripper_dof_idx=all_lite6_gripper_dof_idx,
            all_bio_gripper_g2_dof_idx=all_bio_gripper_g2_dof_idx,
            bio_gripper=bio_gripper,
            all_robotiq_dof_idx=all_robotiq_dof_idx,
            robotiq_open_drive=robotiq_open_drive,
            arm_target=arm_target,
        )
        step += 1
        if calibrated_g2:
            g2_gaps.append(robot._ufactory_g2_controller.gap_mm())
        elif calibrated_robotiq is not None:
            g2_gaps.append(robot._ufactory_robotiq_controller.gap_mm())
        elif calibrated_bio_g2:
            g2_gaps.append(bio_gripper.gap_mm())
        if active_cycle is not None:
            active_cycle.on_step_completed(robot)
        if headless and (
            step >= headless_steps
            or (headless_steps == 3000 and active_cycle is not None and active_cycle.completed_cycles >= 1)
        ):
            break
        if not headless:
            elapsed = time.perf_counter() - tick_start
            if elapsed < step_dt:
                time.sleep(step_dt - elapsed)
    if calibrated_dynamic:
        return {
            "min_gap_mm": min(g2_gaps),
            "max_gap_mm": max(g2_gaps),
            "final_gap_mm": g2_gaps[-1],
            "ticks": step,
            "max_step_delta_mm": max((abs(b - a) for a, b in zip(g2_gaps, g2_gaps[1:], strict=False)), default=0.0),
        }
    return None


def _lite6_demo_poses_deg() -> list[list[float]]:
    """Lite6 PD preview: J1 cycles 0→-90→0°, then J3 cycles 0→90→0° (other joints at 0)."""
    home = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        home,
        [-90.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        home,
        [0.0, 0.0, 90.0, 0.0, 0.0, 0.0],
        home,
    ]


def _sdk_move_joint_poses_deg(dof: int) -> list[list[float]]:
    """Joint targets from xArm-Python-SDK example/wrapper/*/2001-move_joint.py (degrees)."""
    if dof == 5:
        return [
            [90, 0, 0, 0, 0],
            [90, 0, -60, 0, 0],
            [90, -30, -60, 0, 0],
            [0, -30, -60, 0, 0],
            [0, 0, -60, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    if dof == 7:
        return [
            [90, 0, 0, 0, 0, 0, 0],
            [90, -60, 0, 0, 0, 0, 0],
            [90, -60, -30, 0, 0, 0, 0],
            [0, -60, -30, 0, 0, 0, 0],
            [0, -60, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    return [
        [90, 0, 0, 0, 0, 0],
        [90, 0, -60, 0, 0, 0],
        [90, -30, -60, 0, 0, 0],
        [0, -30, -60, 0, 0, 0],
        [0, 0, -60, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]


def _demo_poses(profile: RobotModelSpec) -> list[np.ndarray]:
    """PD preview joint targets (radians). Lite6 uses J1/J3 sweep; others use SDK 2001-move_joint."""
    if profile.key == "lite6":
        rows = _lite6_demo_poses_deg()
    else:
        rows = _sdk_move_joint_poses_deg(profile.dof)
    return [np.radians(row[: profile.dof], dtype=float) for row in rows]

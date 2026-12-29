"""Shared Genesis loop and tool registry for standalone end-effector previews."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import count

from ufactory.robots.assembly import get_mounting_plate
from ufactory.robots.capabilities import GripperActuationKind, get_end_effector_capability
from ufactory.robots.paths import (
    bio_gripper_g2_movable_visual_urdf,
    ft_sensor_ai1500_urdf,
    gripper_g2_movable_visual_urdf,
    lite6_gripper_movable_visual_urdf,
    lite6_mounting_plate_urdf,
    lite6_vacuum_gripper_visual_glb_urdf,
    robotiq_2f_85_movable_visual_urdf,
    robotiq_2f_140_movable_visual_urdf,
    robotiq_mounting_urdf,
    uf850_mounting_plate_urdf,
    vacuum_gripper_urdf,
    xarm_mounting_plate_urdf,
)
from ufactory.simulation import make_rigid_options
from ufactory.simulation.collision import configure_lite6_collision_filters
from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface
from ufactory.visualization.viewer import start_deferred_viewer

CAMERA_POS = (0.22, -0.28, 0.18)
CAMERA_LOOKAT = (0.0, 0.0, 0.14)
CAMERA_FOV = 35
PLATE_CAMERA_POS = (0.24, -0.30, 0.22)
PLATE_CAMERA_LOOKAT = (0.0, 0.0, 0.005)
ADAPTER_CAMERA_POS = (0.14, -0.18, 0.13)
ADAPTER_CAMERA_LOOKAT = (0.0, 0.0, 0.008)
# Same as the view_robot.py warm-up for calibrated grippers.
VIEWER_WARMUP_STEPS = 3
# Mounted at home on an arm: flange / adapter turned 180 deg about X (flange up, tool tip down).
MOUNTED_QUAT_WXYZ = (0.0, 1.0, 0.0, 0.0)
# Mounting plates sit upright on the floor (top mounting surface facing +Z).
UPRIGHT_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class StandaloneToolSpec:
    """Configuration for previewing one standalone flange tool or mounting plate."""

    name: str
    description: str
    urdf_loader: Callable[[], str]
    base_pos: tuple[float, float, float]
    base_quat: tuple[float, float, float, float] = MOUNTED_QUAT_WXYZ
    controller: Callable[[object], Callable[[int], None]] | None = None
    calibrated_g2: bool = False
    calibrated_bio_g2: bool = False
    calibrated_robotiq: str | None = None
    camera_pos: tuple[float, float, float] = CAMERA_POS
    camera_lookat: tuple[float, float, float] = CAMERA_LOOKAT


def _gripper_g2_controller(robot: object) -> Callable[[int], None]:
    from ufactory.visualization.gripper_g2_viewer import (
        control_gripper_pose,
        gripper_dof_indices,
        setup_gripper_pd,
        step_gripper_demo_target,
    )

    step_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0))
    drive_idx, all_idx = gripper_dof_indices(robot)
    setup_gripper_pd(robot, drive_idx, all_idx)
    return lambda _step: control_gripper_pose(
        robot,
        drive_idx,
        all_idx,
        step_gripper_demo_target(robot, dt=step_dt)[0],
        dt=step_dt,
    )


def _bio_gripper_g2_controller(robot: object) -> Callable[[int], None]:
    from ufactory.grippers.bio_g2 import BioGripperG2
    from ufactory.visualization.gripper_demo_cycle import setup_bio_g2_pd

    step_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0))
    gripper = setup_bio_g2_pd(robot, BioGripperG2(robot, demo_dt=step_dt))
    return lambda _step: gripper.control_pose(gripper.step_demo_target()[0], dt=step_dt)


def _lite6_gripper_controller(robot: object) -> Callable[[int], None]:
    from ufactory.grippers.lite6 import lite6_gripper_defaults
    from ufactory.visualization.lite6_gripper_viewer import (
        control_lite6_gripper_pose,
        lite6_gripper_dof_indices,
        set_lite6_gripper_pose,
        setup_lite6_gripper_pd,
        step_lite6_gripper_demo_target,
    )

    step_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0))
    drive_idx, all_idx = lite6_gripper_dof_indices(robot)
    setup_lite6_gripper_pd(robot, drive_idx, all_idx)
    set_lite6_gripper_pose(robot, drive_idx, all_idx, lite6_gripper_defaults().open_drive)
    return lambda _step: control_lite6_gripper_pose(
        robot,
        drive_idx,
        all_idx,
        step_lite6_gripper_demo_target(robot, drive_idx, dt=step_dt)[0],
    )


def _robotiq_controller(variant: str) -> Callable[[object], Callable[[int], None]]:
    def _setup(robot: object) -> Callable[[int], None]:
        from ufactory.visualization.robotiq_viewer import (
            control_robotiq_pose,
            robotiq_dof_indices,
            setup_robotiq_pd,
            step_robotiq_demo_target,
        )

        step_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0))
        resolved, drive_idx, all_idx = robotiq_dof_indices(robot, variant)
        assert resolved is not None
        setup_robotiq_pd(robot, resolved, drive_idx, all_idx)
        return lambda _step: control_robotiq_pose(
            robot,
            resolved,
            drive_idx,
            all_idx,
            step_robotiq_demo_target(robot, resolved, dt=step_dt)[0],
            dt=step_dt,
        )

    return _setup


def _ee_tool_spec(
    name: str,
    description: str,
    urdf_loader: Callable[[], str],
    base_pos: tuple[float, float, float],
    controller: Callable[[object], Callable[[int], None]] | None = None,
) -> StandaloneToolSpec:
    cap = get_end_effector_capability(name)
    return StandaloneToolSpec(
        name=name,
        description=description,
        urdf_loader=urdf_loader,
        base_pos=base_pos,
        controller=controller,
        calibrated_g2=bool(cap.calibrated_adaptive and cap.sim_section == "g2"),
        calibrated_bio_g2=cap.actuation_kind is GripperActuationKind.LEAD_SCREW_PARALLEL,
        calibrated_robotiq=cap.name if cap.calibrated_adaptive and cap.sim_section == "robotiq" else None,
    )


def _plate_tool_spec(name: str, description: str, urdf_loader: Callable[[], str]) -> StandaloneToolSpec:
    plate = get_mounting_plate(name)
    return StandaloneToolSpec(
        name=name,
        description=description,
        urdf_loader=urdf_loader,
        base_pos=(0.0, 0.0, plate.thickness_m),
        base_quat=UPRIGHT_QUAT_WXYZ,
        camera_pos=PLATE_CAMERA_POS,
        camera_lookat=PLATE_CAMERA_LOOKAT,
    )


STANDALONE_TOOL_SPECS: dict[str, StandaloneToolSpec] = {
    "gripper_g2": _ee_tool_spec(
        "gripper_g2",
        "Gripper G2 open/close demo (standalone)",
        gripper_g2_movable_visual_urdf,
        (0.0, 0.0, 0.35),
        _gripper_g2_controller,
    ),
    "robotiq_2f_85": _ee_tool_spec(
        "robotiq_2f_85",
        "Robotiq 2F-85 open/close demo (standalone)",
        robotiq_2f_85_movable_visual_urdf,
        (0.0, 0.0, 0.35),
        _robotiq_controller("robotiq_2f_85"),
    ),
    "robotiq_2f_140": _ee_tool_spec(
        "robotiq_2f_140",
        "Robotiq 2F-140 open/close demo (standalone)",
        robotiq_2f_140_movable_visual_urdf,
        (0.0, 0.0, 0.40),
        _robotiq_controller("robotiq_2f_140"),
    ),
    "robotiq_mounting": StandaloneToolSpec(
        name="robotiq_mounting",
        description="xArm/UF850-to-Robotiq 11 mm flange adapter static preview (standalone)",
        urdf_loader=robotiq_mounting_urdf,
        base_pos=(0.0, 0.0, 0.0056),
        base_quat=UPRIGHT_QUAT_WXYZ,
        camera_pos=ADAPTER_CAMERA_POS,
        camera_lookat=ADAPTER_CAMERA_LOOKAT,
    ),
    "ft_sensor_ai1500": StandaloneToolSpec(
        name="ft_sensor_ai1500",
        description="UFACTORY AI1500 six-axis force/torque sensor static preview (standalone)",
        urdf_loader=ft_sensor_ai1500_urdf,
        base_pos=(0.0, 0.0, 0.005),
        base_quat=UPRIGHT_QUAT_WXYZ,
        camera_pos=(0.18, -0.22, 0.14),
        camera_lookat=(0.0, 0.0, 0.03),
    ),
    "bio_gripper_g2": _ee_tool_spec(
        "bio_gripper_g2",
        "Bio Gripper G2 open/close demo (standalone)",
        bio_gripper_g2_movable_visual_urdf,
        (0.0, 0.0, 0.29),
        _bio_gripper_g2_controller,
    ),
    "lite6_gripper": _ee_tool_spec(
        "lite6_gripper",
        "Lite6 gripper open/close demo (standalone)",
        lite6_gripper_movable_visual_urdf,
        (0.0, 0.0, 0.30),
        _lite6_gripper_controller,
    ),
    "vacuum_gripper": _ee_tool_spec(
        "vacuum_gripper",
        "Vacuum gripper static preview (standalone)",
        vacuum_gripper_urdf,
        (0.0, 0.0, 0.20),
    ),
    "lite6_vacuum_gripper": _ee_tool_spec(
        "lite6_vacuum_gripper",
        "Lite6 vacuum gripper static preview (standalone)",
        lite6_vacuum_gripper_visual_glb_urdf,
        (0.0, 0.0, 0.17),
    ),
    "xarm_mounting_plate": _plate_tool_spec(
        "xarm_mounting_plate",
        "xArm5/6/7 mounting plate static preview (standalone)",
        xarm_mounting_plate_urdf,
    ),
    "uf850_mounting_plate": _plate_tool_spec(
        "uf850_mounting_plate",
        "UF850 mounting plate static preview (standalone)",
        uf850_mounting_plate_urdf,
    ),
    "lite6_mounting_plate": _plate_tool_spec(
        "lite6_mounting_plate",
        "Lite 6 mounting plate static preview (standalone)",
        lite6_mounting_plate_urdf,
    ),
}


def _open_viewer(scene) -> None:
    """Warm up, then open the window through the deferred viewer.

    A window opened at scene construction shows black or undefined frames until the scene renders.
    The deferred viewer only presents complete frames, and the first shows the initial tool pose.
    The warm-up steps leave the demo unchanged: the gripper holds the PD target set by its setup.
    """
    for _ in range(VIEWER_WARMUP_STEPS):
        scene.step()
    start_deferred_viewer(scene)


def _run_standalone_viewer(
    urdf_path: str,
    controller: Callable[[object], Callable[[int], None]] | None,
    *,
    backend: str,
    headless: bool,
    headless_steps: int,
    calibrated_g2: bool = False,
    calibrated_bio_g2: bool = False,
    calibrated_robotiq: str | None = None,
    base_pos: tuple[float, float, float] | None = None,
    base_quat: tuple[float, float, float, float] | None = None,
    position_mm: float | None = None,
    speed_percent: float = 50.0,
    speed_mm_s: float | None = None,
    force_percent: float = 50.0,
    camera_pos: tuple[float, float, float] = CAMERA_POS,
    camera_lookat: tuple[float, float, float] = CAMERA_LOOKAT,
) -> dict | None:
    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager.for_backend(backend, logging_level="error", show_viewer=not headless):
        return _run_standalone_viewer_in_session(
            urdf_path,
            controller,
            headless=headless,
            headless_steps=headless_steps,
            calibrated_g2=calibrated_g2,
            calibrated_bio_g2=calibrated_bio_g2,
            calibrated_robotiq=calibrated_robotiq,
            base_pos=base_pos,
            base_quat=base_quat,
            position_mm=position_mm,
            speed_percent=speed_percent,
            speed_mm_s=speed_mm_s,
            force_percent=force_percent,
            camera_pos=camera_pos,
            camera_lookat=camera_lookat,
        )


def _run_standalone_viewer_in_session(
    urdf_path: str,
    controller: Callable[[object], Callable[[int], None]] | None,
    *,
    headless: bool,
    headless_steps: int,
    calibrated_g2: bool,
    calibrated_bio_g2: bool,
    calibrated_robotiq: str | None,
    base_pos: tuple[float, float, float] | None,
    base_quat: tuple[float, float, float, float] | None,
    position_mm: float | None,
    speed_percent: float,
    speed_mm_s: float | None,
    force_percent: float,
    camera_pos: tuple[float, float, float],
    camera_lookat: tuple[float, float, float],
) -> dict | None:
    import genesis as gs

    calibrated = calibrated_g2 or calibrated_bio_g2 or calibrated_robotiq is not None
    sim_dt = 1.0 / 250.0
    scene = gs.Scene(
        show_viewer=False,
        sim_options=gs.options.SimOptions(dt=sim_dt, substeps=2),
        rigid_options=make_rigid_options(gs, constraint_timeconst=0.005),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=camera_pos, camera_lookat=camera_lookat, camera_fov=CAMERA_FOV
        ),
    )
    scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
    pose: dict[str, tuple[float, ...]] = {}
    if base_pos is not None:
        pose["pos"] = base_pos
    if base_quat is not None:
        pose["quat"] = base_quat
    with glb_pbr_surfaces():
        robot = scene.add_entity(gs.morphs.URDF(file=urdf_path, fixed=True, **pose), surface=glb_view_surface())
    configure_lite6_collision_filters(robot)
    robot._ufactory_viewer_dt_s = sim_dt
    scene.build()
    if calibrated_g2:
        robot._ufactory_g2_demo_settings = (0.0 if position_mm is None else position_mm, speed_percent, force_percent)
    elif calibrated_robotiq is not None:
        robot._ufactory_robotiq_demo_settings = (
            0.0 if position_mm is None else position_mm,
            speed_percent,
            force_percent,
        )
    elif calibrated_bio_g2:
        robot._ufactory_bio_g2_demo_settings = (
            71.0 if position_mm is None else position_mm,
            speed_percent,
            force_percent,
            speed_mm_s,
        )

    step_controller = controller(robot) if controller is not None else None
    if not headless:
        _open_viewer(scene)
    gaps: list[float] = []
    target_steps = headless_steps if controller is not None else min(headless_steps, 10)
    for step in count():
        if step_controller is not None:
            step_controller(step)
        scene.step()
        if calibrated_g2:
            gaps.append(robot._ufactory_g2_controller.gap_mm())
        elif calibrated_robotiq is not None:
            gaps.append(robot._ufactory_robotiq_controller.gap_mm())
        elif calibrated_bio_g2:
            gaps.append(robot._ufactory_bio_g2_controller.gap_mm())
        demo_cycle = (
            getattr(robot, "_ufactory_g2_demo_cycle", None)
            or getattr(robot, "_ufactory_robotiq_demo_cycle", None)
            or getattr(robot, "_ufactory_bio_g2_demo_cycle", None)
            or getattr(robot, "_ufactory_lite6_demo_cycle", None)
        )
        if demo_cycle is not None:
            demo_cycle.on_step_completed(robot)
        if headless and (
            step + 1 >= target_steps
            or (
                controller is not None
                and headless_steps == 3000
                and demo_cycle is not None
                and demo_cycle.completed_cycles >= 1
            )
        ):
            break
    if calibrated:
        return {
            "min_gap_mm": min(gaps),
            "max_gap_mm": max(gaps),
            "final_gap_mm": gaps[-1],
            "ticks": len(gaps),
            "max_step_delta_mm": max((abs(b - a) for a, b in zip(gaps, gaps[1:], strict=False)), default=0.0),
        }
    return None


def run_standalone_tool(
    tool_name: str,
    *,
    backend: str = "gpu",
    headless: bool = False,
    headless_steps: int = 3000,
    position_mm: float | None = None,
    speed_percent: float | None = None,
    speed_mm_s: float | None = None,
    force_percent: float | None = None,
) -> dict | None:
    """Run the standalone viewer for ``tool_name`` without CLI parsing."""
    spec = STANDALONE_TOOL_SPECS[tool_name]
    return _run_standalone_viewer(
        spec.urdf_loader(),
        spec.controller,
        backend=backend,
        headless=headless,
        headless_steps=headless_steps,
        calibrated_g2=spec.calibrated_g2,
        calibrated_bio_g2=spec.calibrated_bio_g2,
        calibrated_robotiq=spec.calibrated_robotiq,
        base_pos=spec.base_pos,
        base_quat=spec.base_quat,
        position_mm=position_mm,
        speed_percent=50.0 if speed_percent is None else speed_percent,
        speed_mm_s=speed_mm_s,
        force_percent=50.0 if force_percent is None else force_percent,
        camera_pos=spec.camera_pos,
        camera_lookat=spec.camera_lookat,
    )

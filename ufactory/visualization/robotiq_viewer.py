"""Robotiq 2F-85 and 2F-140 open/close demo helpers for Genesis viewers."""

from __future__ import annotations

import numpy as np

from ufactory.grippers.robotiq import RobotiqSpec, get_robotiq_spec
from ufactory.visualization.gripper_demo_cycle import (
    ArrivalHoldDemoCycle,
    is_servo_controller_at_target,
)

ROBOTIQ_HOLD_STEPS = 200
ROBOTIQ_DEMO_HOLD_S = 0.5
ROBOTIQ_ARRIVAL_TOL_MM = 1.0


class RobotiqDemoCycle(ArrivalHoldDemoCycle):
    """State machine that switches between closed and open after holding at target for ``hold_s``."""

    def __init__(
        self,
        variant: str = "robotiq_2f_85",
        *,
        dt: float = 0.02,
        hold_s: float = ROBOTIQ_DEMO_HOLD_S,
        arrival_tol_mm: float = ROBOTIQ_ARRIVAL_TOL_MM,
    ) -> None:
        self.spec: RobotiqSpec = get_robotiq_spec(variant)
        self.variant = self.spec.adapter
        self.arrival_tol_mm = float(arrival_tol_mm)
        super().__init__(
            closed_drive=self.spec.linkage.drive_upper_rad,
            open_drive=self.spec.linkage.drive_lower_rad,
            dt=dt,
            hold_s=hold_s,
        )

    def _is_at_target(self, robot) -> bool:
        return is_servo_controller_at_target(
            robot,
            phase=self.phase,
            settings_attr="_ufactory_robotiq_demo_settings",
            controller_attr="_ufactory_robotiq_controller",
            open_gap_mm=self.spec.open_gap_mm,
            arrival_tol_mm=self.arrival_tol_mm,
        )


def detect_robotiq_variant(robot) -> str | None:
    joint_names = {j.name.split("/")[-1] for j in robot.joints}
    for variant in ("robotiq_2f_85", "robotiq_2f_140"):
        if f"{variant}_drive_joint" in joint_names:
            return variant
    return None


def robotiq_dof_indices(robot, variant: str | None = None) -> tuple[str | None, list[int], list[int]]:
    resolved = variant or detect_robotiq_variant(robot)
    if resolved is None:
        return None, [], []
    spec = get_robotiq_spec(resolved)
    joint_map = {j.name.split("/")[-1]: j for j in robot.joints}
    if spec.drive_joint_name not in joint_map:
        return None, [], []
    drive_idx = [joint_map[spec.drive_joint_name].dofs_idx_local[0]]
    all_idx = [joint_map[name].dofs_idx_local[0] for name in spec.joint_names if name in joint_map]
    return spec.adapter, drive_idx, all_idx


def setup_robotiq_pd(
    robot,
    variant: str,
    gripper_dof_idx: list[int],
    all_gripper_dof_idx: list[int],
) -> None:
    from ufactory.simulation.robotiq_adapter import (
        RobotiqGenesisController,
        configure_robotiq_drive,
        configure_robotiq_mimic_constraints,
    )

    spec = get_robotiq_spec(variant)
    configure_robotiq_mimic_constraints(robot, spec.adapter)
    configure_robotiq_drive(robot, spec.adapter)
    robot._ufactory_robotiq_controller = RobotiqGenesisController(
        robot,
        robot.get_link(f"{spec.prefix}_left_finger"),
        robot.get_link(f"{spec.prefix}_right_finger"),
        variant=spec.adapter,
    )
    demo_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0))
    robot._ufactory_robotiq_demo_cycle = RobotiqDemoCycle(spec.adapter, dt=demo_dt)
    set_robotiq_pose(robot, spec.adapter, gripper_dof_idx, all_gripper_dof_idx, spec.linkage.drive_lower_rad)


def get_robotiq_demo_cycle(robot, variant: str, *, dt: float = 0.02) -> RobotiqDemoCycle:
    cycle = getattr(robot, "_ufactory_robotiq_demo_cycle", None)
    if cycle is None:
        cycle = RobotiqDemoCycle(variant, dt=dt)
        robot._ufactory_robotiq_demo_cycle = cycle
    return cycle


def step_robotiq_demo_target(robot, variant: str, *, dt: float = 0.02) -> tuple[float, str]:
    """Return ``(target_drive, phase_label)`` for the arrival-confirmed 0.5 s hold demo cycle."""
    return get_robotiq_demo_cycle(robot, variant, dt=dt).step_command(robot)


def set_robotiq_pose(
    robot,
    variant: str,
    gripper_dof_idx: list[int],
    all_gripper_dof_idx: list[int],
    value: float,
) -> None:
    spec = get_robotiq_spec(variant)
    active = all_gripper_dof_idx or gripper_dof_idx
    adapter = getattr(robot, "_ufactory_robotiq_controller", None)
    if adapter is not None:
        gap_mm = 1000.0 * spec.sim_drive_to_gap_m(value)
        robot.set_dofs_position(np.full(len(active), value), active)
        adapter.reset(gap_mm)
        adapter.command(gap_mm)
        adapter.apply(float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0)))
        return
    target = np.full(len(active), value)
    robot.set_dofs_position(target, active)
    robot.control_dofs_position(target, active)


def control_robotiq_pose(
    robot,
    variant: str,
    gripper_dof_idx: list[int],
    all_gripper_dof_idx: list[int],
    value: float,
    dt: float | None = None,
) -> None:
    del gripper_dof_idx, all_gripper_dof_idx
    spec = get_robotiq_spec(variant)
    adapter = robot._ufactory_robotiq_controller
    position, speed, force = getattr(robot, "_ufactory_robotiq_demo_settings", (0.0, 50.0, 50.0))
    step_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0)) if dt is None else float(dt)
    adapter.command(position if value > spec.linkage.drive_lower_rad else spec.open_gap_mm, speed, force)
    adapter.apply(step_dt)

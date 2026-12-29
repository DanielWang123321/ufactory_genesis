"""Gripper G2 open/close demo helpers for Genesis viewers."""

from __future__ import annotations

import numpy as np

from ufactory.grippers.g2 import (
    G2_JOINT_NAMES,
    g2_gripper_defaults,
    gripper_g2_sim_drive_to_gap_m,
)
from ufactory.visualization.gripper_demo_cycle import (
    ArrivalHoldDemoCycle,
    is_servo_controller_at_target,
)

GRIPPER_HOLD_STEPS = 200
GRIPPER_DEMO_HOLD_S = 0.5
GRIPPER_G2_ARRIVAL_TOL_MM = 1.0


class G2DemoCycle(ArrivalHoldDemoCycle):
    """State machine that switches between closed and open after holding at target for ``hold_s``."""

    def __init__(
        self,
        *,
        dt: float = 0.02,
        hold_s: float = GRIPPER_DEMO_HOLD_S,
        arrival_tol_mm: float = GRIPPER_G2_ARRIVAL_TOL_MM,
    ) -> None:
        cfg = g2_gripper_defaults()
        self.arrival_tol_mm = float(arrival_tol_mm)
        self._open_gap_mm = cfg.open_gap_m * 1000.0
        super().__init__(closed_drive=cfg.closed_drive, open_drive=cfg.open_drive, dt=dt, hold_s=hold_s)

    def _is_at_target(self, robot) -> bool:
        return is_servo_controller_at_target(
            robot,
            phase=self.phase,
            settings_attr="_ufactory_g2_demo_settings",
            controller_attr="_ufactory_g2_controller",
            open_gap_mm=self._open_gap_mm,
            arrival_tol_mm=self.arrival_tol_mm,
        )


def gripper_dof_indices(robot) -> tuple[list[int], list[int]]:
    joint_map = {j.name.split("/")[-1]: j for j in robot.joints}
    if "drive_joint" not in joint_map:
        return [], []
    drive_idx = [joint_map["drive_joint"].dofs_idx_local[0]]
    all_idx = [joint_map[n].dofs_idx_local[0] for n in G2_JOINT_NAMES if n in joint_map]
    return drive_idx, all_idx


def setup_gripper_pd(robot, gripper_dof_idx: list[int], all_gripper_dof_idx: list[int]) -> None:
    from ufactory.simulation import configure_g2_mimic_constraints
    from ufactory.simulation.g2_adapter import G2GenesisController, configure_g2_drive

    configure_g2_mimic_constraints(robot)
    configure_g2_drive(robot)
    robot._ufactory_g2_controller = G2GenesisController(
        robot, robot.get_link("left_finger"), robot.get_link("right_finger")
    )
    demo_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0))
    robot._ufactory_g2_demo_cycle = G2DemoCycle(dt=demo_dt)
    set_gripper_pose(robot, gripper_dof_idx, all_gripper_dof_idx, g2_gripper_defaults().open_drive)


def get_g2_demo_cycle(robot, *, dt: float = 0.02) -> G2DemoCycle:
    cycle = getattr(robot, "_ufactory_g2_demo_cycle", None)
    if cycle is None:
        cycle = G2DemoCycle(dt=dt)
        robot._ufactory_g2_demo_cycle = cycle
    return cycle


def step_gripper_demo_target(robot, *, dt: float = 0.02) -> tuple[float, str]:
    """Return ``(target_drive, phase_label)`` for the arrival-confirmed 0.5 s hold demo cycle."""
    return get_g2_demo_cycle(robot, dt=dt).step_command(robot)


def set_gripper_pose(robot, gripper_dof_idx: list[int], all_gripper_dof_idx: list[int], value: float) -> None:
    # All mimic joints must be set explicitly in Genesis visual preview.
    active = all_gripper_dof_idx or gripper_dof_idx
    adapter = getattr(robot, "_ufactory_g2_controller", None)
    if adapter is not None:
        gap_mm = 1000 * gripper_g2_sim_drive_to_gap_m(value)
        robot.set_dofs_position(np.full(len(active), value), active)
        adapter.reset(gap_mm)
        adapter.command(gap_mm)
        adapter.apply(float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0)))
        return
    target = np.full(len(active), value)
    robot.set_dofs_position(target, active)
    robot.control_dofs_position(target, active)


def control_gripper_pose(
    robot,
    gripper_dof_idx: list[int],
    all_gripper_dof_idx: list[int],
    value: float,
    dt: float | None = None,
) -> None:
    adapter = robot._ufactory_g2_controller
    cfg = g2_gripper_defaults()
    position, speed, force = getattr(robot, "_ufactory_g2_demo_settings", (0, 50, 50))
    step_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0)) if dt is None else float(dt)
    adapter.command(position if value > cfg.open_drive else cfg.open_gap_m * 1000.0, speed, force)
    adapter.apply(step_dt)


def gripper_demo_target(step: int) -> float:
    cfg = g2_gripper_defaults()
    phase = (step // GRIPPER_HOLD_STEPS) % 2
    return cfg.closed_drive if phase else cfg.open_drive

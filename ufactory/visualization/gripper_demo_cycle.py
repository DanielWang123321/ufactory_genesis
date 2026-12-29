"""Shared arrival-confirmed hold demo cycle and Bio G2 viewer PD setup helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ufactory.grippers.bio_g2 import BioGripperG2


class ArrivalHoldDemoCycle:
    """State machine that switches between closed and open after holding at target for ``hold_s``."""

    def __init__(
        self,
        *,
        closed_drive: float,
        open_drive: float,
        dt: float = 0.02,
        hold_s: float = 0.5,
    ) -> None:
        self._closed_drive = float(closed_drive)
        self._open_drive = float(open_drive)
        self.dt = float(dt)
        self.hold_s = float(hold_s)
        self.hold_steps_required = max(1, int(round(self.hold_s / self.dt)))
        self.phase: str = "closed"
        self.hold_steps: int = 0
        self.completed_cycles: int = 0
        self._pending_observation: bool = False

    @property
    def target_drive(self) -> float:
        return self._closed_drive if self.phase == "closed" else self._open_drive

    def step_command(self, robot: Any) -> tuple[float, str]:
        if self._pending_observation:
            self.on_step_completed(robot)
        self._pending_observation = True
        return self.target_drive, self.phase

    def on_step_completed(self, robot: Any) -> None:
        if not self._pending_observation:
            return
        self._pending_observation = False
        if self._is_at_target(robot):
            self.hold_steps += 1
            if self.hold_steps >= self.hold_steps_required:
                self.hold_steps = 0
                if self.phase == "open":
                    self.completed_cycles += 1
                    self.phase = "closed"
                else:
                    self.phase = "open"
        else:
            self.hold_steps = 0

    def _is_at_target(self, robot: Any) -> bool:
        del robot
        return True


def is_servo_controller_at_target(
    robot: Any,
    *,
    phase: str,
    settings_attr: str,
    controller_attr: str,
    open_gap_mm: float,
    arrival_tol_mm: float,
) -> bool:
    """Confirm arrival for calibrated linkage servo controllers (G2 / Robotiq)."""
    settings = getattr(robot, settings_attr, (0.0, 50.0, 50.0))
    closed_gap_mm = float(settings[0])
    speed_percent = float(settings[1])
    if speed_percent <= 0.0:
        return False
    target_gap_mm = closed_gap_mm if phase == "closed" else float(open_gap_mm)
    adapter = getattr(robot, controller_attr, None)
    if adapter is None or not callable(getattr(adapter, "gap_mm", None)):
        return True
    measured_gap_mm = float(adapter.gap_mm())
    inner = getattr(adapter, "controller", None)
    if inner is not None and hasattr(inner, "reference_gap_mm"):
        ref_gap_mm = float(np.asarray(inner.reference_gap_mm).reshape(-1)[0])
        if abs(ref_gap_mm - target_gap_mm) > 1e-4:
            return False
    return abs(measured_gap_mm - target_gap_mm) <= float(arrival_tol_mm)


def setup_bio_g2_pd(robot: Any, bio_gripper: BioGripperG2 | None = None) -> BioGripperG2:
    """Configure Bio Gripper G2 mimic constraints and inject the servo controller into *BioGripperG2*."""
    from ufactory.grippers.bio_g2 import BioGripperG2, bio_gripper_g2_defaults
    from ufactory.simulation.bio_g2_adapter import (
        BioG2GenesisController,
        configure_bio_g2_mimic_constraints,
    )

    demo_dt = float(getattr(robot, "_ufactory_viewer_dt_s", 1.0 / 250.0))
    gripper = bio_gripper if bio_gripper is not None else BioGripperG2(robot, demo_dt=demo_dt)
    if not gripper.found:
        return gripper
    configure_bio_g2_mimic_constraints(robot)
    controller = BioG2GenesisController(robot, initial_position_mm=bio_gripper_g2_defaults().open_gap_m * 1000.0)
    gripper.setup_pd(controller=controller)
    return gripper

"""Bio Gripper G2 controller and command-space conversions for Genesis robot entities.

Provides a reusable :class:`BioGripperG2` class that discovers Bio Gripper G2
joints on a Genesis robot entity and exposes calibrated force/rate-limited servo
control, PD setup, and open/close demo helpers.  The same class works for any
supported UFACTORY arm (xArm5 / xArm6 / xArm7 / UF850) because joint names are
identical across all combo URDFs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ufactory.config.loader import load_gripper_profile_defaults
from ufactory.config.models import GripperProfile
from ufactory.robots.capabilities import END_EFFECTOR_CAPABILITIES, gripper_mode_error

RIGHT_JOINT = "bio_gripper_g2_right_finger_joint"
LEFT_JOINT = "bio_gripper_g2_left_finger_joint"
BIO_GRIPPER_G2_JOINT_VELOCITY_M_S = 1.0 / 3.0

BIO_G2_JOINT_NAMES = (
    RIGHT_JOINT,
    LEFT_JOINT,
)

_DEFAULT_HOLD_STEPS = 200
BIO_GRIPPER_G2_DEMO_HOLD_S = 0.5
BIO_GRIPPER_G2_ARRIVAL_TOL_MM = 1.0

# TCP (gripping-ridge centre at bio_gripper_g2_tcp_link) expressed in the xArm flange frame (link6), metres.
BIO_GRIPPER_G2_TCP_IN_FLANGE_M: tuple[float, float, float] = (0.15764, 0.0, 0.05752)

_BIO_G2_CAPABILITY = END_EFFECTOR_CAPABILITIES["bio_gripper_g2"]
BIO_G2_BLOCKED_MODES = _BIO_G2_CAPABILITY.blocked_controller_modes
BIO_G2_CONTROLLER_VALIDATED = _BIO_G2_CAPABILITY.hardware_validated_tasks


def bio_gripper_g2_defaults() -> GripperProfile:
    """Return Bio Gripper G2 control and stroke defaults from the single YAML source."""
    return load_gripper_profile_defaults("bio_gripper_g2")


def bio_g2_controller_mode_error(task: str, robot: str, gripper: str, mode: str) -> str | None:
    """CLI error for Bio Gripper G2 in a controller mode not yet hardware-validated, else ``None``."""
    if gripper != "bio_gripper_g2":
        return None
    return gripper_mode_error(task, robot, gripper, mode)


def clamp_bio_gripper_g2_gap_m(gap_m: float) -> float:
    """Clamp a two-finger gap in metres to the Bio Gripper G2 physical range."""
    cfg = bio_gripper_g2_defaults()
    return max(cfg.closed_gap_m, min(cfg.open_gap_m, float(gap_m)))


def bio_gripper_g2_gap_m_to_sim_drive(gap_m: float) -> float:
    """Map a clamped two-finger gap in metres to the right-finger prismatic position in metres."""
    cfg = bio_gripper_g2_defaults()
    return (clamp_bio_gripper_g2_gap_m(gap_m) - cfg.closed_gap_m) / 2.0


def bio_gripper_g2_sim_drive_to_gap_m(drive: float) -> float:
    """Map the right-finger prismatic joint position in metres to a clamped gap in metres."""
    cfg = bio_gripper_g2_defaults()
    clipped = max(cfg.closed_drive, min(cfg.open_drive, float(drive)))
    return clamp_bio_gripper_g2_gap_m(cfg.closed_gap_m + 2.0 * clipped)


def bio_gripper_g2_gap_m_to_sdk_pos_mm(gap_m: float) -> float:
    """Map a physical gap in metres to ``set_bio_gripper_g2_position`` millimetres."""
    return clamp_bio_gripper_g2_gap_m(gap_m) * 1000.0


class BioGripperG2:
    """Reusable Bio Gripper G2 controller bound to a Genesis robot entity."""

    RIGHT_JOINT = RIGHT_JOINT
    LEFT_JOINT = LEFT_JOINT

    def __init__(
        self,
        robot,
        *,
        demo_dt: float = 0.02,
        demo_hold_s: float = BIO_GRIPPER_G2_DEMO_HOLD_S,
        arrival_tol_mm: float = BIO_GRIPPER_G2_ARRIVAL_TOL_MM,
    ):
        """Discover Bio Gripper G2 joints on *robot*."""
        self._robot = robot
        joint_map = {j.name.split("/")[-1]: j for j in getattr(robot, "joints", ())}
        self._right_joint = joint_map.get(RIGHT_JOINT)
        self._left_joint = joint_map.get(LEFT_JOINT)
        self._controller = None
        self.demo_dt = float(demo_dt)
        self.demo_hold_s = float(demo_hold_s)
        self.arrival_tol_mm = float(arrival_tol_mm)
        self.demo_hold_steps_required = max(1, int(round(self.demo_hold_s / self.demo_dt)))
        self.demo_phase: str = "closed"
        self.demo_hold_steps: int = 0
        self.completed_cycles: int = 0
        self._pending_observation: bool = False

    # -- discovery ----------------------------------------------------------

    @property
    def found(self) -> bool:
        """``True`` if the robot entity has Bio Gripper G2 joints."""
        return self._right_joint is not None

    @property
    def drive_dof_idx(self) -> list[int]:
        """DOF index of the drive joint (right finger)."""
        return [] if self._right_joint is None else [self._right_joint.dofs_idx_local[0]]

    @property
    def all_dof_idx(self) -> list[int]:
        """DOF indices of both finger joints (drive + mimic)."""
        return [joint.dofs_idx_local[0] for joint in (self._right_joint, self._left_joint) if joint is not None]

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def demo_target(step: int, hold_steps: int = _DEFAULT_HOLD_STEPS) -> float:
        """Alternating open/close target value for demo loops."""
        cfg = bio_gripper_g2_defaults()
        phase = (step // hold_steps) % 2
        return cfg.closed_drive if phase else cfg.open_drive

    def step_demo_target(self) -> tuple[float, str]:
        """Return ``(target_drive, phase_label)`` for the arrival-confirmed 0.5 s hold demo cycle."""
        if self._pending_observation:
            self.on_step_completed(self._robot)
        self._pending_observation = True
        cfg = bio_gripper_g2_defaults()
        target = cfg.closed_drive if self.demo_phase == "closed" else cfg.open_drive
        return target, self.demo_phase

    def on_step_completed(self, _robot=None) -> None:
        if not self._pending_observation:
            return
        self._pending_observation = False
        if self._is_at_demo_target():
            self.demo_hold_steps += 1
            if self.demo_hold_steps >= self.demo_hold_steps_required:
                self.demo_hold_steps = 0
                if self.demo_phase == "open":
                    self.completed_cycles += 1
                    self.demo_phase = "closed"
                else:
                    self.demo_phase = "open"
        else:
            self.demo_hold_steps = 0

    def _is_at_demo_target(self) -> bool:
        cfg = bio_gripper_g2_defaults()
        closed_default_mm = cfg.closed_gap_m * 1000.0
        open_default_mm = cfg.open_gap_m * 1000.0
        settings = getattr(
            self._robot,
            "_ufactory_bio_g2_demo_settings",
            (closed_default_mm, 50.0, 50.0, None),
        )
        closed_gap_mm = float(settings[0])
        speed_percent = float(settings[1])
        speed_mm_s = settings[3] if len(settings) >= 4 else None
        if speed_mm_s is None and speed_percent <= 0.0:
            return False
        target_gap_mm = closed_gap_mm if self.demo_phase == "closed" else open_default_mm
        controller = self._controller or getattr(self._robot, "_ufactory_bio_g2_controller", None)
        if controller is None:
            return True
        if hasattr(controller, "telemetry"):
            telemetry = controller.telemetry()
            ref_gap_mm = float(telemetry.get("reference_gap_mm", target_gap_mm))
            if abs(ref_gap_mm - target_gap_mm) > 1e-4:
                return False
        return abs(self.gap_mm() - target_gap_mm) <= self.arrival_tol_mm

    # -- PD & calibrated servo control --------------------------------------

    def setup_pd(self, *, controller: Any | None = None) -> None:
        """Bind a Bio Gripper G2 servo controller (if provided) and initialize at open pose."""
        if not self.found:
            return
        if controller is None:
            controller = getattr(self._robot, "_ufactory_bio_g2_controller", None)
        if controller is not None:
            self._controller = controller
            self._robot._ufactory_bio_g2_controller = controller
        self._robot._ufactory_bio_g2_demo_cycle = self
        self.set_pose(bio_gripper_g2_defaults().open_drive)

    def set_pose(self, right_value: float) -> None:
        """Teleport gripper joints to *right_value* (initializes state & controller)."""
        active = self.all_dof_idx or self.drive_dof_idx
        if not active:
            return
        controller = self._controller or getattr(self._robot, "_ufactory_bio_g2_controller", None)
        if controller is not None:
            gap_mm = 1000.0 * bio_gripper_g2_sim_drive_to_gap_m(right_value)
            controller.reset(gap_mm)
            controller.command(gap_mm)
            controller.apply(float(getattr(self._robot, "_ufactory_viewer_dt_s", 1.0 / 250.0)))
            return
        target = self._targets(active, right_value)
        self._robot.set_dofs_position(target, active)
        if hasattr(self._robot, "control_dofs_position"):
            self._robot.control_dofs_position(target, active)

    def control_pose(self, right_value: float, dt: float | None = None) -> None:
        """Servo-control gripper toward *right_value* without teleporting DOFs."""
        active = self.all_dof_idx or self.drive_dof_idx
        if not active:
            return
        controller = self._controller or getattr(self._robot, "_ufactory_bio_g2_controller", None)
        if controller is not None:
            cfg = bio_gripper_g2_defaults()
            closed_default_mm = cfg.closed_gap_m * 1000.0
            open_default_mm = cfg.open_gap_m * 1000.0
            step_dt = float(getattr(self._robot, "_ufactory_viewer_dt_s", 1.0 / 250.0)) if dt is None else float(dt)
            settings = getattr(
                self._robot,
                "_ufactory_bio_g2_demo_settings",
                (closed_default_mm, 50.0, 50.0, None),
            )
            if len(settings) == 4:
                position_mm, speed_percent, force_percent, speed_mm_s = settings
            else:
                position_mm, speed_percent, force_percent = settings
                speed_mm_s = None
            target_mm = float(position_mm) if float(right_value) < cfg.open_drive else open_default_mm
            if speed_mm_s is not None:
                controller.command(target_mm, speed_mm_s=float(speed_mm_s), force_percent=float(force_percent))
            else:
                controller.command(target_mm, speed_percent=float(speed_percent), force_percent=float(force_percent))
            controller.apply(step_dt)
            return
        target = self._targets(active, float(right_value))
        self._robot.control_dofs_position(target, active)

    def gap_mm(self) -> float:
        """Current two-finger gap in millimetres."""
        controller = self._controller or getattr(self._robot, "_ufactory_bio_g2_controller", None)
        if controller is not None:
            return float(controller.gap_mm())
        return bio_gripper_g2_defaults().open_gap_m * 1000.0

    # -- internal -----------------------------------------------------------

    def _targets(self, active_dof_idx: list[int], right_value: float) -> np.ndarray:
        """Build a position target array for *active_dof_idx*."""
        values = {}
        if self._right_joint is not None:
            values[self._right_joint.dofs_idx_local[0]] = right_value
        if self._left_joint is not None:
            values[self._left_joint.dofs_idx_local[0]] = -right_value
        return np.array([values.get(dof_i, 0.0) for dof_i in active_dof_idx], dtype=np.float64)

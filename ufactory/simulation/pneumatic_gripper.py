"""Simulation protocol adapters for pneumatic binary jaws (Lite6) and 0-DOF vacuum suction."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ufactory.grippers.lite6 import (
    LITE6_GRIPPER_CLOSED_GAP_M,
    LITE6_GRIPPER_HOLD_BIAS_GAP_M,
    LITE6_GRIPPER_OPEN_GAP_M,
    LITE6_GRIPPER_SIM_CLOSED_DRIVE,
    LITE6_GRIPPER_SIM_OPEN_DRIVE,
    lite6_gripper_sim_drive_to_gap_m,
)
from ufactory.robots.capabilities import GripperActuationKind
from ufactory.simulation.gripper_protocol import (
    BinaryGripperCommand,
    GripperSimCapabilities,
    GripperSimCommand,
    GripperSimSample,
    SuctionCommand,
    sim_capabilities_for,
)

DEFAULT_VACUUM_ATTACH_DIST_M = 0.03


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _force_array(contacts: dict[str, Any], name: str, rows: int) -> np.ndarray:
    raw = contacts.get(name)
    if raw is None:
        return np.zeros((rows, 3), dtype=np.float64)
    arr = _to_numpy(raw)
    if arr.size == 0:
        return np.zeros((rows, 3), dtype=np.float64)
    arr = arr.reshape((-1, arr.shape[-1]))
    if arr.shape[0] != rows:
        return np.zeros((rows, 3), dtype=np.float64)
    return arr


def object_finger_contact_link_ids(
    obj: Any,
    robot: Any,
    finger_idx: set[int],
    *,
    min_force_n: float = 1e-4,
) -> set[int]:
    """Return subset of ``finger_idx`` in physical contact with ``obj`` above ``min_force_n``."""
    try:
        contacts = obj.get_contacts(with_entity=robot, exclude_self_contact=True)
    except Exception:
        return set()
    if not contacts or contacts.get("link_a") is None or contacts.get("link_b") is None:
        return set()
    link_a = _to_numpy(contacts["link_a"]).astype(np.int64, copy=False).reshape(-1)
    link_b = _to_numpy(contacts["link_b"]).astype(np.int64, copy=False).reshape(-1)
    if link_a.size == 0 or link_b.size == 0 or link_b.size != link_a.size:
        return set()
    raw_valid = contacts.get("valid_mask")
    if raw_valid is None:
        valid = np.ones(link_a.shape, dtype=bool)
    else:
        valid = _to_numpy(raw_valid).astype(bool).reshape(-1)
        if valid.size != link_a.size:
            valid = np.ones(link_a.shape, dtype=bool)
    force_a = _force_array(contacts, "force_a", link_a.size)
    force_b = _force_array(contacts, "force_b", link_a.size)

    touched_links: set[int] = set()
    for a_raw, b_raw, fa, fb, ok in zip(link_a, link_b, force_a, force_b, valid, strict=True):
        if not bool(ok):
            continue
        a, b = int(a_raw), int(b_raw)
        touched = a if a in finger_idx else b if b in finger_idx else None
        if touched is None:
            continue
        norm = max(float(np.linalg.norm(fa)), float(np.linalg.norm(fb)))
        if norm >= float(min_force_n):
            touched_links.add(touched)
    return touched_links


def closedness_fraction(drive: float, open_pos: float, close_pos: float) -> float:
    """Map a drive value to [0, 1] closedness regardless of joint sign convention."""
    span = float(close_pos) - float(open_pos)
    if span == 0.0:
        return 0.0
    frac = (float(drive) - float(open_pos)) / span
    return max(0.0, min(1.0, frac))


def biased_hold_drive(
    actual_drive: float,
    target_drive: float,
    *,
    open_pos: float,
    close_pos: float,
    open_gap_m: float,
    closed_gap_m: float,
    bias_gap_m: float,
) -> float:
    """Compute contact-limited holding drive capped at the commanded closedness."""
    actual_closedness = closedness_fraction(actual_drive, open_pos, close_pos)
    target_closedness = closedness_fraction(target_drive, open_pos, close_pos)
    gap_span = float(open_gap_m) - float(closed_gap_m)
    bias_closedness = float(bias_gap_m) / max(gap_span, 1e-9)
    hold_closedness = min(target_closedness, actual_closedness + bias_closedness)
    return float(open_pos) + hold_closedness * (float(close_pos) - float(open_pos))


class Lite6PneumaticSimGripper:
    """Binary pneumatic cylinder gripper adapter for Lite6 (open/close only)."""

    def __init__(
        self,
        robot: Any,
        drive_dof_idx: list[int],
        all_dof_idx: list[int] | None = None,
        *,
        left_finger: Any | None = None,
        right_finger: Any | None = None,
        obj: Any | None = None,
        open_pos: float = LITE6_GRIPPER_SIM_OPEN_DRIVE,
        close_pos: float = LITE6_GRIPPER_SIM_CLOSED_DRIVE,
        open_gap_m: float = LITE6_GRIPPER_OPEN_GAP_M,
        closed_gap_m: float = LITE6_GRIPPER_CLOSED_GAP_M,
        hold_bias_gap_m: float = LITE6_GRIPPER_HOLD_BIAS_GAP_M,
        open_dof_idx: list[int] | None = None,
        initial_open_dof_idx: list[int] | None = None,
        initial_open_clearance_m: float = 0.0,
    ) -> None:
        self.robot = robot
        self.drive_dof_idx = list(drive_dof_idx)
        self.all_dof_idx = list(drive_dof_idx if all_dof_idx is None else all_dof_idx)
        self.open_dof_idx = list(self.drive_dof_idx if open_dof_idx is None else open_dof_idx)
        self.initial_open_dof_idx = list(initial_open_dof_idx or ())
        self.initial_open_clearance_m = float(initial_open_clearance_m)
        self.left_finger = left_finger
        self.right_finger = right_finger
        self.obj = obj
        self.open_pos = float(open_pos)
        self.close_pos = float(close_pos)
        self.open_gap_m = float(open_gap_m)
        self.closed_gap_m = float(closed_gap_m)
        self.hold_bias_gap_m = float(hold_bias_gap_m)
        self._capabilities = sim_capabilities_for("lite6_gripper")
        self._is_open = True
        self._contact_latched = False
        self._target_drive = self.open_pos
        self._control_idx = list(self.drive_dof_idx)

    @property
    def capabilities(self) -> GripperSimCapabilities:
        return self._capabilities

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def contact_latched(self) -> bool:
        return self._contact_latched

    @property
    def current_target_drive(self) -> float:
        return self._target_drive

    def reset(self, initial_command: GripperSimCommand | Any = None, /) -> None:
        if initial_command is None:
            open_state = True
        elif isinstance(initial_command, BinaryGripperCommand):
            open_state = initial_command.open
        elif isinstance(initial_command, bool):
            open_state = initial_command
        else:
            raise TypeError(
                f"Lite6PneumaticSimGripper.reset expects BinaryGripperCommand or None, got {type(initial_command).__name__}"
            )
        self._is_open = open_state
        self._contact_latched = False
        self._target_drive = self.open_pos if open_state else self.close_pos
        self._control_idx = list(self.drive_dof_idx)

    def send_command(self, cmd: GripperSimCommand) -> None:
        if not isinstance(cmd, BinaryGripperCommand):
            raise TypeError(f"Lite6PneumaticSimGripper accepts BinaryGripperCommand only, got {type(cmd).__name__}")
        self._is_open = cmd.open
        if cmd.open:
            self._contact_latched = False
            self._target_drive = self.open_pos
            self._control_idx = list(self.open_dof_idx)
        else:
            self._contact_latched = False
            self._target_drive = self.close_pos
            self._control_idx = list(self.drive_dof_idx)

    def command_from_gap_m(self, gap_m: float) -> None:
        """Map a physical target gap (m) onto the binary open/close cylinder endpoints."""
        midpoint_m = 0.5 * (self.open_gap_m + self.closed_gap_m)
        self.send_command(BinaryGripperCommand(open=float(gap_m) >= midpoint_m))

    def has_bilateral_object_contact(self, *, min_force_n: float = 1e-4) -> bool:
        if self.left_finger is None or self.right_finger is None or self.obj is None:
            return False
        finger_idx = {int(self.left_finger.idx), int(self.right_finger.idx)}
        touched = object_finger_contact_link_ids(self.obj, self.robot, finger_idx, min_force_n=min_force_n)
        return finger_idx.issubset(touched)

    def current_drive(self) -> float:
        q = self.robot.get_dofs_position(self.drive_dof_idx)
        return float(_to_numpy(q).reshape(-1)[0])

    def biased_hold_drive(self, target_drive: float | None = None, *, bias_gap_m: float | None = None) -> float:
        resolved_target = self.close_pos if target_drive is None else float(target_drive)
        resolved_bias = self.hold_bias_gap_m if bias_gap_m is None else float(bias_gap_m)
        return biased_hold_drive(
            self.current_drive(),
            resolved_target,
            open_pos=self.open_pos,
            close_pos=self.close_pos,
            open_gap_m=self.open_gap_m,
            closed_gap_m=self.closed_gap_m,
            bias_gap_m=resolved_bias,
        )

    def observe_and_latch_contact(self, target_drive: float | None = None) -> float | None:
        """Latch a contact-limited hold drive on first bilateral finger-object contact."""
        if self._is_open or self._contact_latched:
            return None
        if not self.has_bilateral_object_contact():
            return None
        hold_drive = self.biased_hold_drive(target_drive)
        self._contact_latched = True
        self._target_drive = hold_drive
        return hold_drive

    def release_passive_dofs(self) -> None:
        """Return mimic DOFs enabled during opening back to passive zero-force mode."""
        all_open = list(dict.fromkeys([*self.initial_open_dof_idx, *self.open_dof_idx]))
        passive = [idx for idx in all_open if idx not in self.drive_dof_idx]
        if passive and callable(getattr(self.robot, "control_dofs_force", None)):
            self.robot.control_dofs_force(np.zeros(len(passive), dtype=np.float64), passive)

    def apply(self, dt: float = 0.02) -> float:
        del dt
        if not self._control_idx:
            return self._target_drive
        if self.drive_dof_idx and callable(getattr(self.robot, "get_dofs_position", None)):
            state = self.robot.get_dofs_position(self.drive_dof_idx)
            if hasattr(state, "new_full"):
                target = state.new_full((state.shape[0], len(self._control_idx)), float(self._target_drive))
            else:
                arr = np.asarray(state)
                rows = arr.shape[0] if arr.ndim >= 2 else 1
                target = np.full((rows, len(self._control_idx)), float(self._target_drive), dtype=np.float64)
        else:
            target = np.full((1, len(self._control_idx)), float(self._target_drive), dtype=np.float64)
        self.robot.control_dofs_position(target, self._control_idx)
        return self._target_drive

    def sample_state(self) -> GripperSimSample:
        if self.drive_dof_idx and callable(getattr(self.robot, "get_dofs_position", None)):
            drive = self.current_drive()
            gap_mm = 1000.0 * lite6_gripper_sim_drive_to_gap_m(drive)
        else:
            drive = self._target_drive
            gap_mm = 1000.0 * (self.open_gap_m if self._is_open else self.closed_gap_m)
        return GripperSimSample(
            actuation_kind=GripperActuationKind.PNEUMATIC_BINARY,
            gap_mm=gap_mm,
            is_open=self._is_open,
            contact_latched=self._contact_latched,
            extra={"drive_m": drive, "target_drive_m": self._target_drive},
        )


class VacuumSuctionSimGripper:
    """Zero-DOF pneumatic suction nozzle adapter (on/off attachment via weld)."""

    def __init__(
        self,
        robot: Any,
        suction_link: Any,
        obj: Any | None = None,
        *,
        attach_dist_m: float = DEFAULT_VACUUM_ATTACH_DIST_M,
        variant: str = "vacuum_gripper",
    ) -> None:
        if not math.isfinite(float(attach_dist_m)) or float(attach_dist_m) <= 0.0:
            raise ValueError("attach_dist_m must be finite and positive")
        caps = sim_capabilities_for(variant)
        if caps.actuation_kind is not GripperActuationKind.PNEUMATIC_SUCTION:
            raise ValueError(f"{variant!r} is not a vacuum suction end effector")
        self.robot = robot
        self.suction_link = suction_link
        self.obj = obj
        self.attach_dist_m = float(attach_dist_m)
        self.variant = variant
        self._capabilities = caps
        self._suction_on = False
        self._attached = False

    @property
    def capabilities(self) -> GripperSimCapabilities:
        return self._capabilities

    @property
    def suction_on(self) -> bool:
        return self._suction_on

    @property
    def attached(self) -> bool:
        return self._attached

    def _delete_weld(self) -> None:
        solver = getattr(self.robot, "_solver", None)
        obj_links = getattr(self.obj, "links", None) if self.obj is not None else None
        if solver is not None and obj_links and self.suction_link is not None:
            solver.delete_weld_constraint(int(self.suction_link.idx), int(obj_links[0].idx))
        self._attached = False

    def _add_weld(self) -> bool:
        solver = getattr(self.robot, "_solver", None)
        obj_links = getattr(self.obj, "links", None) if self.obj is not None else None
        if solver is None or not obj_links or self.suction_link is None:
            return False
        solver.add_weld_constraint(int(self.suction_link.idx), int(obj_links[0].idx))
        self._attached = True
        return True

    def reset(self, initial_command: GripperSimCommand | Any = None, /) -> None:
        if initial_command is None:
            suction = False
        elif isinstance(initial_command, SuctionCommand):
            suction = initial_command.suction_on
        elif isinstance(initial_command, bool):
            suction = initial_command
        else:
            raise TypeError(
                f"VacuumSuctionSimGripper.reset expects SuctionCommand or None, got {type(initial_command).__name__}"
            )
        if self._attached:
            self._delete_weld()
        self._suction_on = suction

    def send_command(self, cmd: GripperSimCommand) -> None:
        if not isinstance(cmd, SuctionCommand):
            raise TypeError(f"VacuumSuctionSimGripper accepts SuctionCommand only, got {type(cmd).__name__}")
        self._suction_on = cmd.suction_on
        if not cmd.suction_on and self._attached:
            self._delete_weld()

    def nozzle_distance_m(self) -> float | None:
        if self.suction_link is None or self.obj is None:
            return None
        tip = _to_numpy(self.suction_link.get_pos()).reshape(-1)[:3]
        obj_pos = _to_numpy(self.obj.get_pos()).reshape(-1)[:3]
        return float(np.linalg.norm(tip - obj_pos))

    def apply(self, dt: float = 0.02) -> bool:
        del dt
        if not self._suction_on:
            if self._attached:
                self._delete_weld()
            return False
        if self._attached:
            return True
        dist = self.nozzle_distance_m()
        if dist is not None and dist <= self.attach_dist_m:
            self._add_weld()
        return self._attached

    def sample_state(self) -> GripperSimSample:
        dist = self.nozzle_distance_m()
        return GripperSimSample(
            actuation_kind=GripperActuationKind.PNEUMATIC_SUCTION,
            suction_on=self._suction_on,
            attached=self._attached,
            nozzle_distance_mm=None if dist is None else dist * 1000.0,
        )


__all__ = [
    "DEFAULT_VACUUM_ATTACH_DIST_M",
    "Lite6PneumaticSimGripper",
    "VacuumSuctionSimGripper",
    "biased_hold_drive",
    "closedness_fraction",
    "object_finger_contact_link_ids",
]

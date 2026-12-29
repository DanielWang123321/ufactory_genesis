"""Thin end-effector simulation protocol preserving the four physical actuation families."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, Union, runtime_checkable

from ufactory.config.loader import load_gripper_profile_defaults
from ufactory.robots.capabilities import GripperActuationKind, get_end_effector_capability


@dataclass(frozen=True)
class GripperSimCapabilities:
    """Explicit capability boundary so unsupported control modes are never faked."""

    actuation_kind: GripperActuationKind
    controls_gap: bool
    controls_speed: bool
    controls_force: bool
    binary_only: bool
    zero_dof: bool
    has_contact_force_confirmation: bool
    gap_range_mm: tuple[float, float] | None

    def __post_init__(self) -> None:
        if self.zero_dof:
            if self.controls_gap or self.controls_speed or self.controls_force:
                raise ValueError("zero_dof vacuum end effectors cannot expose gap, speed, or force control")
            if self.gap_range_mm is not None:
                raise ValueError("zero_dof vacuum end effectors have gap_range_mm=None")
        if self.binary_only and (self.controls_gap or self.controls_speed or self.controls_force):
            raise ValueError("binary_only end effectors cannot expose continuous gap, speed, or force control")
        if self.gap_range_mm is not None:
            lo, hi = float(self.gap_range_mm[0]), float(self.gap_range_mm[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or lo >= hi:
                raise ValueError(f"gap_range_mm must satisfy 0 <= lo < hi, got {self.gap_range_mm!r}")
            object.__setattr__(self, "gap_range_mm", (lo, hi))


@dataclass(frozen=True)
class GripperSetpointCommand:
    """Discrete target setpoint command (gap/speed/force) for servo/lead-screw grippers.

    End-effector actuators receive one-shot setpoint commands (when target state
    changes) and advance autonomously inside each physics substep/firmware tick
    independently of arm trajectory streaming.
    """

    gap_mm: float
    speed_percent: float | None = None
    speed_mm_s: float | None = None
    force_percent: float = 50.0

    def __post_init__(self) -> None:
        gap = float(self.gap_mm)
        force = float(self.force_percent)
        if not math.isfinite(gap):
            raise ValueError("gap_mm must be finite")
        if not math.isfinite(force):
            raise ValueError("force_percent must be finite")
        if self.speed_percent is not None and not math.isfinite(float(self.speed_percent)):
            raise ValueError("speed_percent must be finite")
        if self.speed_mm_s is not None and not math.isfinite(float(self.speed_mm_s)):
            raise ValueError("speed_mm_s must be finite")
        if self.speed_percent is not None and self.speed_mm_s is not None:
            raise ValueError("specify at most one of speed_percent or speed_mm_s")
        object.__setattr__(self, "gap_mm", gap)
        object.__setattr__(self, "force_percent", force)
        if self.speed_percent is not None:
            object.__setattr__(self, "speed_percent", float(self.speed_percent))
        if self.speed_mm_s is not None:
            object.__setattr__(self, "speed_mm_s", float(self.speed_mm_s))


@dataclass(frozen=True)
class BinaryGripperCommand:
    """Open/close binary command for pneumatic cylinder grippers (e.g. Lite6 Gripper)."""

    open: bool

    def __post_init__(self) -> None:
        if not isinstance(self.open, bool):
            raise TypeError(f"BinaryGripperCommand.open must be bool, got {type(self.open).__name__}")


@dataclass(frozen=True)
class SuctionCommand:
    """On/off suction command for 0-DOF pneumatic vacuum grippers."""

    suction_on: bool

    def __post_init__(self) -> None:
        if not isinstance(self.suction_on, bool):
            raise TypeError(f"SuctionCommand.suction_on must be bool, got {type(self.suction_on).__name__}")


# Backward-compatible alias retained for external callers/tests.
ContinuousGripperCommand = GripperSetpointCommand
GripperSimCommand = Union[GripperSetpointCommand, BinaryGripperCommand, SuctionCommand]


@dataclass(frozen=True)
class GripperSimSample:
    """Typed observation sample produced by a simulated end effector."""

    actuation_kind: GripperActuationKind
    gap_mm: float | None = None
    left_normal_n: float | None = None
    right_normal_n: float | None = None
    is_open: bool | None = None
    contact_latched: bool = False
    suction_on: bool | None = None
    attached: bool | None = None
    nozzle_distance_mm: float | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


@runtime_checkable
class SimGripperProtocol(Protocol):
    """Thin boundary protocol for control, stepping, reset, and state sampling."""

    @property
    def capabilities(self) -> GripperSimCapabilities:
        """Static simulation capability descriptor for this end effector."""

    def reset(self, initial_command: GripperSimCommand | Any = None, /) -> None:
        """Reset internal controller/latch state before a trajectory or episode."""

    def send_command(self, cmd: GripperSimCommand) -> None:
        """Accept a typed command matching this end effector's actuation family."""

    def apply(self, dt: float = 0.02) -> Any:
        """Apply control targets or attachment constraints for the next physics step."""

    def sample_state(self) -> GripperSimSample:
        """Read current simulated end-effector state."""


def sim_capabilities_for(name: str) -> GripperSimCapabilities:
    """Build the canonical :class:`GripperSimCapabilities` for any registered end effector."""
    cap = get_end_effector_capability(name)
    kind = cap.actuation_kind
    if kind in (GripperActuationKind.LINKAGE_SERVO, GripperActuationKind.LEAD_SCREW_PARALLEL):
        cfg = load_gripper_profile_defaults(cap.name)
        return GripperSimCapabilities(
            actuation_kind=kind,
            controls_gap=True,
            controls_speed=True,
            controls_force=True,
            binary_only=False,
            zero_dof=False,
            has_contact_force_confirmation=True,
            gap_range_mm=(
                round(cfg.closed_gap_m * 1000.0, 6),
                round(cfg.open_gap_m * 1000.0, 6),
            ),
        )
    if kind == GripperActuationKind.PNEUMATIC_BINARY:
        cfg = load_gripper_profile_defaults(cap.name)
        return GripperSimCapabilities(
            actuation_kind=kind,
            controls_gap=False,
            controls_speed=False,
            controls_force=False,
            binary_only=True,
            zero_dof=False,
            has_contact_force_confirmation=False,
            gap_range_mm=(
                round(cfg.closed_gap_m * 1000.0, 6),
                round(cfg.open_gap_m * 1000.0, 6),
            ),
        )
    if kind == GripperActuationKind.PNEUMATIC_SUCTION:
        return GripperSimCapabilities(
            actuation_kind=kind,
            controls_gap=False,
            controls_speed=False,
            controls_force=False,
            binary_only=True,
            zero_dof=True,
            has_contact_force_confirmation=False,
            gap_range_mm=None,
        )
    raise ValueError(f"unsupported actuation kind: {kind!r}")


__all__ = [
    "BinaryGripperCommand",
    "ContinuousGripperCommand",
    "GripperActuationKind",
    "GripperSetpointCommand",
    "GripperSimCapabilities",
    "GripperSimCommand",
    "GripperSimSample",
    "SimGripperProtocol",
    "SuctionCommand",
    "sim_capabilities_for",
]

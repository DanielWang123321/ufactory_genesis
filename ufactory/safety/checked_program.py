"""Immutable checked trajectory bundle ready for simulation or real execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ufactory.config.safety_limits import SafetyLimits
from ufactory.safety.models import TrajectoryCheckReport

if TYPE_CHECKING:
    from ufactory.trajectory.segments import Program


@dataclass(frozen=True)
class CheckedProgram:
    """A trajectory program paired with its passing check report and target identity."""

    program: Program
    report: TrajectoryCheckReport
    expected_serial_number: str
    safety_limits: SafetyLimits = field(default_factory=SafetyLimits)
    expected_dof: int | None = None

    def __post_init__(self) -> None:
        if not self.report.passed:
            raise ValueError("cannot execute a failed trajectory check report")
        if not isinstance(self.safety_limits, SafetyLimits):
            raise TypeError("safety_limits must be a SafetyLimits instance")
        if self.expected_dof is not None:
            if isinstance(self.expected_dof, bool) or int(self.expected_dof) < 1:
                raise ValueError("expected_dof must be a positive integer or None")
            object.__setattr__(self, "expected_dof", int(self.expected_dof))

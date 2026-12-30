"""Opaque approval token created only after a successful trajectory check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ufactory.config.safety_limits import SafetyLimits
from ufactory.safety.models import TrajectoryCheckReport

if TYPE_CHECKING:
    from ufactory.trajectory.segments import Program


_ISSUER = object()


@dataclass(frozen=True, init=False)
class ApprovedProgram:
    """A program bound to the exact identity, limits, and assets verified by trajectory checks.

    The constructor is intentionally private. Callers receive instances from
    :meth:`ufactory.safety.SafetyGate.approve` or :func:`ufactory.trajectory.check_trajectory` only.
    """

    program: Program
    report: TrajectoryCheckReport
    expected_serial_number: str
    safety_limits: SafetyLimits
    expected_dof: int | None

    def __init__(
        self,
        program: Program,
        report: TrajectoryCheckReport,
        expected_serial_number: str,
        *,
        safety_limits: SafetyLimits | None = None,
        expected_dof: int | None = None,
        _issuer: object,
    ) -> None:
        if _issuer is not _ISSUER:
            raise TypeError("ApprovedProgram can only be created by SafetyGate")
        if not report.passed:
            raise ValueError("cannot approve a failed trajectory check report")
        limits = SafetyLimits() if safety_limits is None else safety_limits
        if not isinstance(limits, SafetyLimits):
            raise TypeError("safety_limits must be a SafetyLimits instance")
        if expected_dof is not None and (isinstance(expected_dof, bool) or int(expected_dof) < 1):
            raise ValueError("expected_dof must be a positive integer or None")
        object.__setattr__(self, "program", program)
        object.__setattr__(self, "report", report)
        object.__setattr__(self, "expected_serial_number", expected_serial_number)
        object.__setattr__(self, "safety_limits", limits)
        object.__setattr__(self, "expected_dof", None if expected_dof is None else int(expected_dof))


def issue_approved_program(
    program: Program,
    report: TrajectoryCheckReport,
    expected_serial_number: str,
    *,
    safety_limits: SafetyLimits | None = None,
    expected_dof: int | None = None,
) -> ApprovedProgram:
    """Internal issuance hook used by :class:`SafetyGate`."""

    return ApprovedProgram(
        program,
        report,
        expected_serial_number,
        safety_limits=safety_limits,
        expected_dof=expected_dof,
        _issuer=_ISSUER,
    )

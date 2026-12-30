"""Pure domain models for offline trajectory checks and runtime safety.

This module deliberately has no dependency on Genesis, Torch, xArm SDK, or a
specific kinematics implementation.  Hardware and simulation adapters depend
on these models, never the other way around.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping

from ufactory.config.safety_policy import CollisionExemption as CollisionExemption
from ufactory.config.safety_policy import SafetyPolicy as SafetyPolicy


class FaultClass(StrEnum):
    """Required controller action for a runtime fault."""

    PAUSE = "pause"
    STOP = "stop"


class ViolationType(StrEnum):
    INVALID_INPUT = "invalid_input"
    JOINT_LIMIT = "joint_limit"
    WORKSPACE = "workspace"
    Z_MIN = "z_min"
    IK_DISCONTINUITY = "ik_discontinuity"
    VELOCITY = "velocity"
    ACCELERATION = "acceleration"
    ORIENTATION = "orientation"
    SELF_COLLISION = "self_collision"
    ENVIRONMENT_COLLISION = "environment_collision"
    CLEARANCE = "clearance"
    TIMING = "timing"
    FEEDBACK = "feedback"
    IDENTITY = "identity"
    HASH_MISMATCH = "hash_mismatch"
    BACKEND_UNAVAILABLE = "backend_unavailable"


@dataclass(frozen=True)
class SafetyViolation:
    """One machine-readable trajectory-check or runtime safety failure."""

    type: ViolationType
    stage: str
    message: str
    fault_class: FaultClass = FaultClass.STOP
    sample_index: int | None = None
    joint: str | None = None
    link: str | None = None
    actual: float | None = None
    limit: float | None = None

    def __post_init__(self) -> None:
        for name in ("actual", "limit"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"SafetyViolation.{name} must be finite")


@dataclass(frozen=True)
class SafetyCheckItem:
    """Result of one named check, including optional timing data."""

    name: str
    passed: bool
    checked_samples: int = 0
    duration_ms: float = 0.0
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "details", MappingProxyType(dict(self.details)))
        if self.checked_samples < 0 or not math.isfinite(self.duration_ms) or self.duration_ms < 0.0:
            raise ValueError("invalid check metrics")


@dataclass(frozen=True)
class TrajectoryCheckReport:
    """Complete, serializable result of all offline trajectory safety checks."""

    format_version: int
    passed: bool
    program_sha256: str
    robot_key: str
    executor: str
    config_sha256: str
    urdf_sha256: str
    calibration_sha256: str
    scene_sha256: str
    checks: tuple[SafetyCheckItem, ...]
    violations: tuple[SafetyViolation, ...]
    warnings: tuple[str, ...] = ()
    exemption_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        expected = not self.violations and all(check.passed for check in self.checks)
        if self.passed != expected:
            raise ValueError("TrajectoryCheckReport.passed does not match checks and violations")

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": self.format_version,
            "passed": self.passed,
            "program_sha256": self.program_sha256,
            "robot_key": self.robot_key,
            "executor": self.executor,
            "config_sha256": self.config_sha256,
            "urdf_sha256": self.urdf_sha256,
            "calibration_sha256": self.calibration_sha256,
            "scene_sha256": self.scene_sha256,
            "checks": [
                {
                    "name": check.name,
                    "passed": check.passed,
                    "checked_samples": check.checked_samples,
                    "duration_ms": check.duration_ms,
                    "details": dict(check.details),
                }
                for check in self.checks
            ],
            "violations": [
                {
                    "type": violation.type.value,
                    "stage": violation.stage,
                    "message": violation.message,
                    "fault_class": violation.fault_class.value,
                    "sample_index": violation.sample_index,
                    "joint": violation.joint,
                    "link": violation.link,
                    "actual": violation.actual,
                    "limit": violation.limit,
                }
                for violation in self.violations
            ],
            "warnings": list(self.warnings),
            "exemption_ids": list(self.exemption_ids),
        }

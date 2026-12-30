"""Immutable safety policy configuration models shared across config and safety domains."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CollisionExemption:
    """Version-controlled and narrowly scoped collision exemption."""

    link_a: str
    link_b: str
    stage: str
    reason: str
    urdf_sha256: str
    expires_version: str

    def matches(self, link_a: str, link_b: str, stage: str, urdf_sha256: str) -> bool:
        pair = frozenset((self.link_a, self.link_b))
        return pair == frozenset((link_a, link_b)) and self.stage == stage and self.urdf_sha256 == urdf_sha256


@dataclass(frozen=True)
class SafetyPolicy:
    """Immutable limits used by both offline trajectory checks and live monitoring."""

    format_version: int = 1
    joint_limit_margin_rad: float = 0.02
    workspace_lower_m: tuple[float, float, float] = (-0.8, -0.8, 0.0)
    workspace_upper_m: tuple[float, float, float] = (0.8, 0.8, 1.2)
    z_min_m: float = 0.0
    min_collision_distance_m: float = 0.005
    max_ik_jump_rad: float = 0.35
    max_orientation_step_rad: float = 0.20
    max_shadow_joint_error_rad: float = 0.05
    max_shadow_ee_error_m: float = 0.005
    minor_lateness_ratio: float = 0.25
    minor_lateness_limit_per_s: int = 3
    feedback_stale_periods: float = 2.0
    require_kinematics: bool = True
    require_collision: bool = True
    exemptions: tuple[CollisionExemption, ...] = ()

    def __post_init__(self) -> None:
        if self.format_version != 1:
            raise ValueError(f"unsupported safety format_version: {self.format_version}")
        finite = {
            "joint_limit_margin_rad": self.joint_limit_margin_rad,
            "z_min_m": self.z_min_m,
            "min_collision_distance_m": self.min_collision_distance_m,
            "max_ik_jump_rad": self.max_ik_jump_rad,
            "max_orientation_step_rad": self.max_orientation_step_rad,
            "max_shadow_joint_error_rad": self.max_shadow_joint_error_rad,
            "max_shadow_ee_error_m": self.max_shadow_ee_error_m,
            "minor_lateness_ratio": self.minor_lateness_ratio,
            "feedback_stale_periods": self.feedback_stale_periods,
            **{f"workspace_lower_m[{i}]": value for i, value in enumerate(self.workspace_lower_m)},
            **{f"workspace_upper_m[{i}]": value for i, value in enumerate(self.workspace_upper_m)},
        }
        for name, value in finite.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if len(self.workspace_lower_m) != 3 or len(self.workspace_upper_m) != 3:
            raise ValueError("workspace bounds must each contain exactly three values")
        if any(lo >= hi for lo, hi in zip(self.workspace_lower_m, self.workspace_upper_m, strict=True)):
            raise ValueError("each workspace lower bound must be below its upper bound")
        if not self.workspace_lower_m[2] <= self.z_min_m <= self.workspace_upper_m[2]:
            raise ValueError("z_min_m must lie within the workspace z bounds")
        if self.joint_limit_margin_rad < 0.0 or self.min_collision_distance_m < 0.0:
            raise ValueError("joint margin and collision distance cannot be negative")
        if not 0.0 <= self.minor_lateness_ratio <= 1.0:
            raise ValueError("minor_lateness_ratio must be in [0, 1]")
        if isinstance(self.minor_lateness_limit_per_s, bool) or self.minor_lateness_limit_per_s < 1:
            raise ValueError("timing thresholds must be positive")
        if self.feedback_stale_periods <= 0.0:
            raise ValueError("timing thresholds must be positive")
        for flag_name in ("require_kinematics", "require_collision"):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"safety.{flag_name} must be a boolean")


__all__ = ["CollisionExemption", "SafetyPolicy"]

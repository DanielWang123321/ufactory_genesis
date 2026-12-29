"""Ranges of the calibrated gripper open/close demo settings.

Shared by ``view_robot.py``, ``view_tool.py`` and the viewer loops. Imports no Genesis or Torch,
so the CLIs can validate these flags at parse time.
"""

from __future__ import annotations

import math

from ufactory.config.loader import load_gripper_profile_defaults
from ufactory.robots.capabilities import (
    DemoTuningSpec,
    EndEffectorCapability,
    calibrated_demo_grippers,
    find_end_effector_capability,
)

CALIBRATED_DEMO_GRIPPERS = calibrated_demo_grippers()
DEFAULT_DEMO_SPEED_PERCENT = 50.0
DEFAULT_DEMO_FORCE_PERCENT = 50.0


def _checked(value: float, low: float, high: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be finite and within {low:g}–{high:g}")
    number = float(value)
    if not math.isfinite(number) or not low <= number <= high:
        raise ValueError(f"{name} must be finite and within {low:g}–{high:g}")
    return number


def _demo_capability(gripper: str) -> tuple[EndEffectorCapability, DemoTuningSpec]:
    cap = find_end_effector_capability(gripper)
    if cap is None or cap.demo_tuning is None:
        raise ValueError(f"{gripper} has no calibrated demo settings")
    return cap, cap.demo_tuning


def _position_range_mm(gripper: str) -> tuple[float, float]:
    cap, _ = _demo_capability(gripper)
    profile = load_gripper_profile_defaults(cap.name)
    return (
        round(profile.closed_gap_m * 1000.0, 6),
        round(profile.open_gap_m * 1000.0, 6),
    )


def default_demo_position_mm(gripper: str) -> float:
    """Return the demo's closed target: the gripper's smallest gap from runtime YAML."""
    return _position_range_mm(gripper)[0]


def check_demo_settings(
    gripper: str,
    *,
    position_mm: float,
    speed_percent: float,
    force_percent: float,
    speed_mm_s: float | None = None,
) -> None:
    """Raise ``ValueError`` if a demo setting is outside the gripper's range.

    ``speed_mm_s`` is only accepted for ``bio_gripper_g2``.
    """
    cap, spec = _demo_capability(gripper)
    profile = load_gripper_profile_defaults(cap.name)
    low_mm = round(profile.closed_gap_m * 1000.0, 6)
    high_mm = round(profile.open_gap_m * 1000.0, 6)
    _checked(position_mm, low_mm, high_mm, "position_mm")
    _checked(speed_percent, 0, 100, "speed_percent")
    _checked(force_percent, 1, 100, "force_percent")
    if speed_mm_s is not None:
        if not spec.supports_speed_mm_s or spec.min_speed_mm_s is None or spec.max_speed_mm_s is None:
            raise ValueError("speed_mm_s is only supported by bio_gripper_g2")
        _checked(speed_mm_s, spec.min_speed_mm_s, spec.max_speed_mm_s, "speed_mm_s")

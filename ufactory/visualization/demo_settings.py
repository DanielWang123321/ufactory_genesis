"""Ranges of the calibrated gripper open/close demo settings.

Shared by ``view_robot.py``, ``view_tool.py`` and the viewer loops. Imports no Genesis or Torch,
so the CLIs can validate these flags at parse time.
"""

from __future__ import annotations

import math

from ufactory.robots.capabilities import (
    DemoTuningSpec,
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


def _demo_tuning(gripper: str) -> DemoTuningSpec:
    cap = find_end_effector_capability(gripper)
    if cap is None or cap.demo_tuning is None:
        raise ValueError(f"{gripper} has no calibrated demo settings")
    return cap.demo_tuning


def _position_range_mm(gripper: str) -> tuple[float, float]:
    spec = _demo_tuning(gripper)
    return spec.min_position_mm, spec.max_position_mm


def default_demo_position_mm(gripper: str) -> float:
    """Return the demo's closed target: the gripper's smallest gap (Bio G2: 71 mm, others: 0 mm)."""
    return _demo_tuning(gripper).default_position_mm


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
    spec = _demo_tuning(gripper)
    _checked(position_mm, spec.min_position_mm, spec.max_position_mm, "position_mm")
    _checked(speed_percent, 0, 100, "speed_percent")
    _checked(force_percent, 1, 100, "force_percent")
    if speed_mm_s is not None:
        if not spec.supports_speed_mm_s or spec.min_speed_mm_s is None or spec.max_speed_mm_s is None:
            raise ValueError("speed_mm_s is only supported by bio_gripper_g2")
        _checked(speed_mm_s, spec.min_speed_mm_s, spec.max_speed_mm_s, "speed_mm_s")

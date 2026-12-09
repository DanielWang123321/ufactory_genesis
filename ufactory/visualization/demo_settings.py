"""Ranges of the calibrated gripper open/close demo settings.

Shared by ``view_robot.py``, ``view_tool.py`` and the viewer loops. Imports no Genesis or Torch,
so the CLIs can validate these flags at parse time.
"""

from __future__ import annotations

from ufactory.grippers.g2 import GRIPPER_G2_OPEN_GAP_MM
from ufactory.grippers.robotiq import get_robotiq_spec
from ufactory.simulation.bio_g2_model import MAX_GAP_MM, MAX_SPEED_MM_S, MIN_GAP_MM, MIN_SPEED_MM_S
from ufactory.simulation.g2_model import checked

CALIBRATED_DEMO_GRIPPERS = ("gripper_g2", "robotiq_2f_85", "robotiq_2f_140", "bio_gripper_g2")
DEFAULT_DEMO_SPEED_PERCENT = 50.0
DEFAULT_DEMO_FORCE_PERCENT = 50.0


def _position_range_mm(gripper: str) -> tuple[float, float]:
    if gripper == "gripper_g2":
        return 0.0, GRIPPER_G2_OPEN_GAP_MM
    if gripper in ("robotiq_2f_85", "robotiq_2f_140"):
        return 0.0, get_robotiq_spec(gripper).open_gap_mm
    if gripper == "bio_gripper_g2":
        return MIN_GAP_MM, MAX_GAP_MM
    raise ValueError(f"{gripper} has no calibrated demo settings")


def default_demo_position_mm(gripper: str) -> float:
    """Return the demo's closed target: the gripper's smallest gap (Bio G2: 71 mm, others: 0 mm)."""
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
    low, high = _position_range_mm(gripper)
    checked(position_mm, low, high, "position_mm")
    checked(speed_percent, 0, 100, "speed_percent")
    checked(force_percent, 1, 100, "force_percent")
    if speed_mm_s is not None:
        if gripper != "bio_gripper_g2":
            raise ValueError("speed_mm_s is only supported by bio_gripper_g2")
        checked(speed_mm_s, MIN_SPEED_MM_S, MAX_SPEED_MM_S, "speed_mm_s")

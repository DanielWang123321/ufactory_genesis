"""Ranges of the calibrated gripper demo settings shared by view_robot, view_tool and the viewer loops."""

from __future__ import annotations

import math

import pytest

from ufactory.visualization.demo_settings import (
    CALIBRATED_DEMO_GRIPPERS,
    check_demo_settings,
    default_demo_position_mm,
)

POSITION_RANGES_MM = {
    "gripper_g2": (0.0, 84.0),
    "robotiq_2f_85": (0.0, 85.0),
    "robotiq_2f_140": (0.0, 140.0),
    "bio_gripper_g2": (71.0, 150.0),
}


def test_every_calibrated_gripper_has_a_position_range() -> None:
    assert set(CALIBRATED_DEMO_GRIPPERS) == set(POSITION_RANGES_MM)


@pytest.mark.parametrize(("gripper", "bounds"), POSITION_RANGES_MM.items())
def test_position_range_and_default(gripper: str, bounds: tuple[float, float]) -> None:
    low, high = bounds
    assert default_demo_position_mm(gripper) == low
    for position in (low, high):
        check_demo_settings(gripper, position_mm=position, speed_percent=50, force_percent=50)
    for position in (low - 1, high + 1, math.nan):
        with pytest.raises(ValueError, match="position_mm"):
            check_demo_settings(gripper, position_mm=position, speed_percent=50, force_percent=50)


@pytest.mark.parametrize("gripper", CALIBRATED_DEMO_GRIPPERS)
@pytest.mark.parametrize(
    ("name", "value"),
    [("speed_percent", -1), ("speed_percent", 101), ("force_percent", 0), ("force_percent", 101)],
)
def test_speed_and_force_percent_ranges(gripper: str, name: str, value: float) -> None:
    settings = {"speed_percent": 50.0, "force_percent": 50.0, name: value}
    with pytest.raises(ValueError, match=name):
        check_demo_settings(gripper, position_mm=default_demo_position_mm(gripper), **settings)


def test_speed_mm_s_only_for_bio_gripper_g2() -> None:
    check_demo_settings("bio_gripper_g2", position_mm=71, speed_percent=50, force_percent=50, speed_mm_s=100)
    with pytest.raises(ValueError, match="speed_mm_s"):
        check_demo_settings("bio_gripper_g2", position_mm=71, speed_percent=50, force_percent=50, speed_mm_s=400)
    for gripper in ("gripper_g2", "robotiq_2f_85", "robotiq_2f_140"):
        with pytest.raises(ValueError, match="only supported by bio_gripper_g2"):
            check_demo_settings(gripper, position_mm=0, speed_percent=50, force_percent=50, speed_mm_s=100)


@pytest.mark.parametrize("gripper", ["lite6_gripper", "vacuum_gripper"])
def test_grippers_without_calibrated_demo_are_rejected(gripper: str) -> None:
    with pytest.raises(ValueError, match="no calibrated demo settings"):
        default_demo_position_mm(gripper)
    with pytest.raises(ValueError, match="no calibrated demo settings"):
        check_demo_settings(gripper, position_mm=0, speed_percent=50, force_percent=50)


@pytest.mark.parametrize("gripper", CALIBRATED_DEMO_GRIPPERS)
def test_demo_position_ranges_match_gripper_yaml_defaults(gripper: str) -> None:
    from ufactory.config.loader import load_gripper_profile_defaults
    from ufactory.visualization.demo_settings import _position_range_mm

    profile = load_gripper_profile_defaults(gripper)
    low, high = _position_range_mm(gripper)
    assert low == pytest.approx(profile.closed_gap_m * 1000.0)
    assert high == pytest.approx(profile.open_gap_m * 1000.0)
    assert default_demo_position_mm(gripper) == pytest.approx(low)

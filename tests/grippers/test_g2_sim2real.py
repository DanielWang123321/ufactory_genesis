"""Unit tests for G2 sim-to-real alignment primitives."""

from __future__ import annotations

import pytest

from ufactory.grippers import (
    G2_STAGE_A_MEASURED_CYCLE_S,
    G2_STATUS_CAUGHT,
    G2_STATUS_MOVING,
    G2_STATUS_STOPPED,
    decode_g2_status,
    is_g2_object_caught,
    quantize_g2_gap_mm,
)
from ufactory.grippers.g2 import G2_LINKAGE_GEOMETRY, G2LinkageGeometry
from ufactory.robots.paths import gripper_g2_movable_visual_urdf


def test_g2_status_decode_and_caught_gate() -> None:
    assert decode_g2_status(0x00) == G2_STATUS_STOPPED
    assert decode_g2_status(0x05) == G2_STATUS_MOVING
    assert decode_g2_status(0x0E) == G2_STATUS_CAUGHT
    assert is_g2_object_caught(0x02) is True
    assert is_g2_object_caught(0x02, 28.0, max_gap_mm=40.0) is True
    assert is_g2_object_caught(0x02, 62.0, max_gap_mm=40.0) is False
    assert is_g2_object_caught(0x01, 28.0, max_gap_mm=40.0) is False
    assert G2_STAGE_A_MEASURED_CYCLE_S == pytest.approx(1.755)


def test_quantize_g2_gap_mm() -> None:
    assert quantize_g2_gap_mm(-3.2) == 0.0
    assert quantize_g2_gap_mm(28.4) == 28.0
    assert quantize_g2_gap_mm(28.6) == 29.0
    assert quantize_g2_gap_mm(99.0) == 84.0
    assert quantize_g2_gap_mm(28.3, step_mm=0.5) == 28.5
    with pytest.raises(ValueError, match="step_mm"):
        quantize_g2_gap_mm(30.0, step_mm=0.0)


def test_g2_linkage_geometry_pad_tip_z_matches_urdf() -> None:
    pytest.importorskip("trimesh")
    parsed = G2LinkageGeometry.from_urdf(gripper_g2_movable_visual_urdf())
    assert G2_LINKAGE_GEOMETRY.base_joint_z_m == pytest.approx(parsed.base_joint_z_m, abs=1e-9)
    assert G2_LINKAGE_GEOMETRY.pad_tip_z_m == pytest.approx(parsed.pad_tip_z_m, abs=1e-9)
    assert G2_LINKAGE_GEOMETRY.pad_tip_z_m > G2_LINKAGE_GEOMETRY.pad_center_z_m


def test_g2_linkage_geometry_preserves_v040_seven_positional_args() -> None:
    legacy = G2LinkageGeometry(
        0.035,
        0.035465,
        0.042039,
        -0.02600320242345333,
        0.041003202088177204,
        G2_LINKAGE_GEOMETRY.drive_lower_rad,
        G2_LINKAGE_GEOMETRY.drive_upper_rad,
    )
    assert legacy.pad_gap_m(legacy.drive_lower_rad) == pytest.approx(0.084, abs=1e-6)
    assert legacy == G2_LINKAGE_GEOMETRY


def test_g2_linkage_geometry_defaults_match_yaml_and_lazy_export() -> None:
    import ufactory.grippers.g2 as g2_mod

    cfg = g2_mod.g2_gripper_defaults()
    geom = g2_mod.g2_linkage_geometry()
    assert geom == G2LinkageGeometry()
    assert geom == g2_mod.G2_LINKAGE_GEOMETRY
    assert geom.drive_lower_rad == pytest.approx(cfg.open_drive)
    assert geom.drive_upper_rad == pytest.approx(cfg.closed_drive)
    with pytest.raises(AttributeError):
        _ = g2_mod.DOES_NOT_EXIST

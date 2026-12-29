"""Unit tests for unified ToolTcpSpec transforms and real-controller TCP consistency checks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ufactory.config import load_runtime_config
from ufactory.manipulation.tcp import (
    DEFAULT_REAL_TCP_POS_TOL_MM,
    DEFAULT_REAL_TCP_ROT_TOL_DEG,
    ToolTcpSpec,
    check_controller_tcp_offset,
    resolve_tool_tcp_spec,
    tcp_offset_mm_deg_to_mm_rad,
    tcp_offset_mm_rad_to_mm_deg,
)
from ufactory.robots.runtime import get_gripper_control_params


@pytest.mark.parametrize(
    ("robot", "gripper", "expected_grasp_flange_xyz"),
    [
        ("xarm6", None, (0.30, 0.00, 0.1886)),
        ("xarm5", None, (0.30, 0.00, 0.1886)),
        ("xarm7", None, (0.30, 0.00, 0.1886)),
        ("uf850", None, (0.30, 0.00, 0.1886)),
        ("lite6", None, (0.20, 0.00, 0.0963)),
        ("xarm6", "robotiq_2f_85", (0.30, 0.00, 0.1838)),
        ("xarm6", "robotiq_2f_140", (0.30, 0.00, 0.2561)),
        ("xarm6", "bio_gripper_g2", (0.38 - 0.15764, -0.12, 0.1595)),
    ],
)
def test_resolve_tool_tcp_spec_matches_expected_grasp_flange_waypoints(
    robot: str,
    gripper: str | None,
    expected_grasp_flange_xyz: tuple[float, float, float],
) -> None:
    cfg = load_runtime_config(robot, gripper=gripper)
    spec = resolve_tool_tcp_spec(cfg)
    obj = cfg.task.parameters["fixed_object_position_m"]
    flange = spec.tcp_to_flange_xyz([float(obj[0]), float(obj[1]), spec.grasp_tcp_z_m])
    np.testing.assert_allclose(flange, expected_grasp_flange_xyz, atol=1e-9)
    roundtrip = spec.flange_to_tcp_xyz(flange)
    np.testing.assert_allclose(roundtrip, [float(obj[0]), float(obj[1]), spec.grasp_tcp_z_m], atol=1e-9)


def test_tool_tcp_spec_zero_dof_and_deg_rad_conversion() -> None:
    vac = resolve_tool_tcp_spec(get_gripper_control_params("vacuum_gripper"))
    assert vac.tcp_offset_mm_deg == (0.0, 0.0, 126.0, 0.0, 0.0, 0.0)
    assert vac.tool_tip_link == "vacuum_tcp"
    assert vac.tcp_offset_flange_m == pytest.approx((0.0, 0.0, 0.126))

    lite_vac = resolve_tool_tcp_spec(get_gripper_control_params("lite6_vacuum_gripper"))
    assert lite_vac.tcp_offset_mm_deg == (0.0, 0.0, 61.0, 0.0, 0.0, 0.0)
    assert lite_vac.tool_tip_link == "link_tcp"

    bare = resolve_tool_tcp_spec(None)
    assert bare == ToolTcpSpec()
    np.testing.assert_allclose(bare.tcp_to_flange_xyz([0.3, 0.1, 0.2]), [0.3, 0.1, 0.2], atol=1e-12)

    mm_deg = (157.64, 0.0, 59.5, 10.0, -20.0, 45.0)
    mm_rad = tcp_offset_mm_deg_to_mm_rad(mm_deg)
    np.testing.assert_allclose(mm_rad[:3], [157.64, 0.0, 59.5])
    np.testing.assert_allclose(mm_rad[3:], [math.radians(10.0), math.radians(-20.0), math.radians(45.0)])
    np.testing.assert_allclose(tcp_offset_mm_rad_to_mm_deg(mm_rad), mm_deg, atol=1e-9)


def test_check_controller_tcp_offset_tolerates_minor_diff_and_fails_closed_on_real(capsys) -> None:
    bio_yaml = (157.64, 0.0, 59.5, 0.0, 0.0, 0.0)
    bio_ctrl = (159.5, 0.0, 59.5, 0.0, 0.0, 0.0)
    pos_mm, rot_deg = check_controller_tcp_offset(bio_ctrl, bio_yaml, mode="real")
    assert pos_mm == pytest.approx(1.86, abs=1e-6)
    assert rot_deg == pytest.approx(0.0, abs=1e-6)
    assert "tcp_offset check PASS" in capsys.readouterr().out

    # Major position mismatch: YAML bare flange vs controller G2 (172 mm).
    g2_ctrl = (0.0, 0.0, 172.0, 0.0, 0.0, 0.0)
    bare_yaml = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="real motion refused"):
        check_controller_tcp_offset(g2_ctrl, bare_yaml, mode="real")

    # sdk-sim warns instead of raising.
    pos_mm, rot_deg = check_controller_tcp_offset(g2_ctrl, bare_yaml, mode="sdk-sim")
    assert pos_mm == pytest.approx(172.0, abs=1e-6)
    assert "WARNING" in capsys.readouterr().out

    # Rotation mismatch > 2 deg fails closed in real mode.
    rot_ctrl = (157.64, 0.0, 59.5, 0.0, 0.0, math.radians(DEFAULT_REAL_TCP_ROT_TOL_DEG + 1.0))
    with pytest.raises(RuntimeError, match="real motion refused"):
        check_controller_tcp_offset(rot_ctrl, bio_yaml, mode="real")

    # Position mismatch just above 10 mm fails closed in real mode.
    edge_ctrl = (157.64, 0.0, 59.5 + DEFAULT_REAL_TCP_POS_TOL_MM + 0.1, 0.0, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="real motion refused"):
        check_controller_tcp_offset(edge_ctrl, bio_yaml, mode="real")


@pytest.mark.parametrize(
    ("robot", "gripper"),
    [
        ("xarm6", "gripper_g2"),
        ("xarm6", "bio_gripper_g2"),
        ("xarm7", None),
    ],
)
def test_resolve_tool_tcp_spec_includes_ft_sensor_tool_lift(robot: str, gripper: str | None) -> None:
    from dataclasses import replace

    from ufactory.robots.assembly import ft_sensors

    lift_m = ft_sensors()["ft_sensor_ai1500"].tool_lift_m
    base_cfg = load_runtime_config(robot, gripper=gripper)
    base = resolve_tool_tcp_spec(base_cfg)
    with_ft = resolve_tool_tcp_spec(
        replace(
            base_cfg,
            robot=replace(base_cfg.robot, ft_sensor="ft_sensor_ai1500"),
            simulation=replace(base_cfg.simulation, rate_hz=200.0),
        )
    )
    assert with_ft.tcp_offset_mm_deg[2] == pytest.approx(base.tcp_offset_mm_deg[2] + lift_m * 1000.0, abs=1e-9)
    assert with_ft.tcp_offset_mm_deg[:2] == base.tcp_offset_mm_deg[:2]
    assert with_ft.tcp_offset_mm_deg[3:] == base.tcp_offset_mm_deg[3:]
    assert with_ft.tool_tip_link == base.tool_tip_link
    assert with_ft.grasp_table_clearance_m == base.grasp_table_clearance_m
    assert with_ft.grasp_height_extra_m == base.grasp_height_extra_m
    assert with_ft.tcp_to_flange_xyz([0.3, 0.0, 0.05])[2] == pytest.approx(
        base.tcp_to_flange_xyz([0.3, 0.0, 0.05])[2] + lift_m,
        abs=1e-9,
    )


def test_resolve_tool_tcp_spec_rejects_bad_type() -> None:
    with pytest.raises(TypeError, match="unsupported object"):
        resolve_tool_tcp_spec(object())

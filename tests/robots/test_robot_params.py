"""Runtime robot parameter profile tests."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from ufactory.config import load_runtime_config
from ufactory.robots.assembly import supported_end_effectors
from ufactory.robots.capabilities import find_end_effector_capability
from ufactory.robots.paths import robot_urdf
from ufactory.robots.registry import ROBOT_PROFILES, joint_names
from ufactory.robots.runtime import ABS_ERR_FRACTION, get_robot_runtime_profile


@pytest.mark.parametrize("robot_key", sorted(ROBOT_PROFILES))
def test_runtime_profile_lengths_and_urdf_names(robot_key: str) -> None:
    runtime = get_robot_runtime_profile(robot_key)
    dof = runtime.model.dof
    arm = runtime.arm
    assert len(arm.joint_names) == dof
    assert len(arm.home_qpos) == dof
    assert len(arm.default_qpos) == dof
    assert len(arm.kp) == dof
    assert len(arm.kv) == dof
    assert len(arm.force_lower) == dof
    assert len(arm.force_upper) == dof
    assert len(arm.effort_limits) == dof
    assert len(runtime.dynamics.abs_err_limits) == dof
    for effort, limit in zip(arm.effort_limits, runtime.dynamics.abs_err_limits, strict=True):
        assert limit == pytest.approx(effort * ABS_ERR_FRACTION)

    root = ET.parse(robot_urdf(robot_key)).getroot()
    joint_names = {joint.get("name") for joint in root.findall("joint")}
    link_names = {link.get("name") for link in root.findall("link")}
    assert set(arm.joint_names).issubset(joint_names)
    assert arm.ee_link in link_names


@pytest.mark.parametrize("robot_key", ("lite6", "xarm6_1305", "xarm7_1305"))
def test_abs_err_limits_are_ten_percent_of_effort(robot_key: str) -> None:
    runtime = get_robot_runtime_profile(robot_key)
    expected = tuple(e * ABS_ERR_FRACTION for e in runtime.arm.effort_limits)
    assert runtime.dynamics.abs_err_limits == expected


@pytest.mark.parametrize("robot_key", sorted(ROBOT_PROFILES))
def test_yaml_effort_matches_default_urdf(robot_key: str) -> None:
    profile = ROBOT_PROFILES[robot_key]
    root = ET.parse(profile.assets_dir / profile.default_urdf).getroot()
    by_name = {joint.get("name"): joint for joint in root.findall("joint")}
    urdf_efforts = []
    for name in joint_names(profile):
        limit = by_name[name].find("limit")
        assert limit is not None
        urdf_efforts.append(float(limit.get("effort")))
    config = load_runtime_config(robot_key)
    assert config.arm.effort_limits_nm == pytest.approx(urdf_efforts)
    assert config.arm.force_upper_nm == pytest.approx(urdf_efforts)
    assert config.arm.force_lower_nm == pytest.approx([-value for value in urdf_efforts])


def test_runtime_profile_matches_yaml_control_params() -> None:
    from ufactory.config import load_gripper_profile_defaults
    from ufactory.robots.capabilities import canonical_end_effectors
    from ufactory.robots.runtime import get_gripper_control_params
    from ufactory.simulation.bio_g2_model import bio_g2_default_pd_gains
    from ufactory.simulation.g2_model import g2_default_pd_gains
    from ufactory.simulation.robotiq_model import robotiq_default_pd_gains

    robots = ("lite6", "xarm5", "xarm6", "xarm7", "uf850")
    tasks = ("pick_place", "packaging_showcase")
    candidates = ("default", *canonical_end_effectors())
    for robot in robots:
        supported = set(supported_end_effectors(robot))
        grippers = [g for g in candidates if g == "default" or g in supported]
        for task in tasks:
            for gripper in grippers:
                if gripper != "default":
                    cap = find_end_effector_capability(gripper)
                    if cap is None or task not in cap.tasks:
                        continue
                selected = None if gripper == "default" else gripper
                runtime = get_robot_runtime_profile(robot, gripper=selected)
                config = load_runtime_config(robot, task=task, gripper=selected)
                ctx = f"{robot}/{task}/{gripper}"
                assert runtime.arm.kp == pytest.approx(config.arm.kp), ctx
                assert runtime.arm.kv == pytest.approx(config.arm.kv), ctx
                assert runtime.arm.force_lower == pytest.approx(config.arm.force_lower_nm), ctx
                assert runtime.arm.force_upper == pytest.approx(config.arm.force_upper_nm), ctx
                assert runtime.arm.effort_limits == pytest.approx(config.arm.effort_limits_nm), ctx
                assert runtime.arm.default_qpos == pytest.approx(config.arm.default_qpos_rad), ctx
                assert runtime.gripper is not None and config.gripper is not None, ctx
                assert runtime.gripper.open_pos == pytest.approx(config.gripper.open_drive), ctx
                assert runtime.gripper.close_pos == pytest.approx(config.gripper.closed_drive), ctx
                assert runtime.gripper.open_gap_m == pytest.approx(config.gripper.open_gap_m), ctx
                assert runtime.gripper.closed_gap_m == pytest.approx(config.gripper.closed_gap_m), ctx
                assert runtime.gripper.kp == pytest.approx(config.gripper.kp), ctx
                assert runtime.gripper.kv == pytest.approx(config.gripper.kv), ctx
                assert runtime.gripper.force_lower == pytest.approx(config.gripper.force_lower_n), ctx
                assert runtime.gripper.force_upper == pytest.approx(config.gripper.force_upper_n), ctx
                assert runtime.gripper.damping == pytest.approx(config.gripper.damping), ctx
                assert runtime.gripper.frictionloss == pytest.approx(config.gripper.frictionloss), ctx
                assert runtime.gripper.tcp_offset_mm_deg == pytest.approx(config.gripper.tcp_offset), ctx

    # Every registered end effector (including 0-DOF vacuum variants) derives directly from its single YAML.
    for ee_name in canonical_end_effectors():
        yaml_cfg = load_gripper_profile_defaults(ee_name)
        rt_params = get_gripper_control_params(ee_name)
        assert rt_params.open_pos == pytest.approx(yaml_cfg.open_drive), ee_name
        assert rt_params.close_pos == pytest.approx(yaml_cfg.closed_drive), ee_name
        assert rt_params.open_gap_m == pytest.approx(yaml_cfg.open_gap_m), ee_name
        assert rt_params.closed_gap_m == pytest.approx(yaml_cfg.closed_gap_m), ee_name
        assert rt_params.kp == pytest.approx(yaml_cfg.kp), ee_name
        assert rt_params.kv == pytest.approx(yaml_cfg.kv), ee_name
        assert rt_params.tcp_offset_mm_deg == pytest.approx(yaml_cfg.tcp_offset), ee_name

    # Calibrated simulation PD helpers share the exact YAML gains (including G2 kp=40.0).
    assert g2_default_pd_gains() == pytest.approx((40.0, 5.0))
    assert g2_default_pd_gains() == pytest.approx(
        (load_gripper_profile_defaults("gripper_g2").kp, load_gripper_profile_defaults("gripper_g2").kv)
    )
    for variant in ("robotiq_2f_85", "robotiq_2f_140"):
        cfg = load_gripper_profile_defaults(variant)
        assert robotiq_default_pd_gains(variant) == pytest.approx((cfg.kp, cfg.kv))
    bio_cfg = load_gripper_profile_defaults("bio_gripper_g2")
    assert bio_g2_default_pd_gains() == pytest.approx((bio_cfg.kp, bio_cfg.kv))

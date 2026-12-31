"""Single-source-of-truth capability registry and reserved carrier slot tests."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from ufactory.config import (
    CarrierConfig,
    ConfigError,
    load_gripper_defaults,
    load_robot_config,
    robot_config_dict,
)
from ufactory.config.loader import _config_to_dict
from ufactory.grippers.bio_g2 import bio_g2_controller_mode_error
from ufactory.grippers.robotiq import robotiq_controller_mode_error
from ufactory.grippers.vacuum import vacuum_controller_mode_error
from ufactory.robots import assembly
from ufactory.robots.capabilities import (
    CARRIER_CAPABILITIES,
    END_EFFECTOR_CAPABILITIES,
    ROBOT_DISPLAY_ORDER,
    CarrierCapability,
    available_carriers,
    calibrated_adaptive_adapters,
    find_end_effector_capability,
    get_end_effector_capability,
    gripper_mode_error,
    registered_end_effectors,
    render_robot_capability_table,
    resolve_end_effector_name,
    task_gripper_choices,
    validate_carrier_combination,
    viewer_demo_grippers,
)
from ufactory.robots.params import get_gripper_control_params
from ufactory.robots.paths import robot_visual_glb_urdf
from ufactory.robots.registry import PROJECT_ROOT, get_robot_model
from ufactory.visualization.demo_settings import CALIBRATED_DEMO_GRIPPERS
from ufactory.visualization.standalone_gripper import STANDALONE_TOOL_SPECS

_ROBOTS = ROBOT_DISPLAY_ORDER


def test_registry_matches_assembly_yaml_end_effectors_and_aliases() -> None:
    assert set(END_EFFECTOR_CAPABILITIES) == set(assembly.end_effectors())
    assert registered_end_effectors() == tuple(END_EFFECTOR_CAPABILITIES)
    assert find_end_effector_capability(None) is None
    assert find_end_effector_capability("default") is None
    assert find_end_effector_capability("bare") is None
    assert find_end_effector_capability("nonexistent") is None
    assert resolve_end_effector_name("g2") == "gripper_g2"
    assert resolve_end_effector_name("bio_g2") == "bio_gripper_g2"
    assert resolve_end_effector_name("lite6") == "lite6_gripper"
    for name, cap in END_EFFECTOR_CAPABILITIES.items():
        assert get_end_effector_capability(name) is cap
        assert get_end_effector_capability(cap.adapter_key) is cap
        for alias in cap.aliases:
            assert get_end_effector_capability(alias) is cap
    with pytest.raises(KeyError, match="unknown end effector"):
        resolve_end_effector_name("bare")


def test_registry_syncs_with_yaml_configs_runtime_params_and_standalone_specs() -> None:
    for name, cap in END_EFFECTOR_CAPABILITIES.items():
        config_path = PROJECT_ROOT / cap.config_yaml
        assert config_path.is_file()
        yaml_profile = load_gripper_defaults(name)
        params = get_gripper_control_params(name)
        expected_family = cap.adapter_key if cap.is_base_default_adapter else cap.name
        assert params.family == expected_family
        assert params.drive_joint == (yaml_profile.drive_joint or None)
        assert params.all_joint_names == yaml_profile.all_joint_names
        assert params.finger_link_names == yaml_profile.finger_link_names
        assert params.tool_tip_link == cap.tool_tip_link
        assert params.tcp_offset_mm_deg == pytest.approx(yaml_profile.tcp_offset)
        assert name in STANDALONE_TOOL_SPECS
        spec = STANDALONE_TOOL_SPECS[name]
        assert spec.calibrated_g2 is bool(cap.calibrated_adaptive and cap.sim_section == "g2")
        from ufactory.robots.capabilities import GripperActuationKind

        assert spec.calibrated_bio_g2 is (cap.actuation_kind is GripperActuationKind.LEAD_SCREW_PARALLEL)
        assert spec.calibrated_robotiq == (
            cap.name if cap.calibrated_adaptive and cap.sim_section == "robotiq" else None
        )

        gripper_yaml = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        assert tuple(float(v) for v in gripper_yaml["gripper"]["tcp_offset"]) == pytest.approx(yaml_profile.tcp_offset)

    all_standalone_parts = (
        set(assembly.end_effectors())
        | set(assembly.adapters())
        | set(assembly.ft_sensors())
        | set(assembly.mounting_plates())
    )
    assert set(STANDALONE_TOOL_SPECS) == all_standalone_parts
    assert calibrated_adaptive_adapters() == frozenset({"g2", "robotiq_2f_85", "robotiq_2f_140"})
    assert set(CALIBRATED_DEMO_GRIPPERS) <= set(viewer_demo_grippers())
    assert set(task_gripper_choices("pick_place", include_default=False)) <= set(registered_end_effectors())
    assert set(task_gripper_choices("packaging", include_default=False)) <= set(registered_end_effectors())

    for robot in _ROBOTS:
        cfg = load_robot_config(robot, task="packaging")
        assert cfg.gripper is not None
        assert cfg.gripper.real_command is (
            robot in get_end_effector_capability(cfg.gripper.adapter).real_packaging_robots
        )


def test_mode_gate_registry_matches_family_wrappers() -> None:
    modes = ("sim", "dry-run", "sdk-sim", "real")
    tasks = ("pick_place", "packaging")
    for task in tasks:
        for robot in _ROBOTS:
            for mode in modes:
                for gripper in registered_end_effectors():
                    err = gripper_mode_error(task, robot, gripper, mode)
                    if gripper == "bio_gripper_g2":
                        assert err == bio_g2_controller_mode_error(task, robot, gripper, mode)
                    elif gripper in {"robotiq_2f_85", "robotiq_2f_140"}:
                        assert err == robotiq_controller_mode_error(task, robot, gripper, mode)
                    elif gripper == "vacuum_gripper":
                        assert err == vacuum_controller_mode_error(task, robot, gripper, mode)
                assert gripper_mode_error(task, robot, "default", mode) is None
                assert gripper_mode_error(task, robot, None, mode) is None

    # Explicit ground-truth policy matrix (avoids wrapper == helper tautology).
    assert gripper_mode_error("pick_place", "xarm6", "bio_gripper_g2", "sim") is not None
    assert gripper_mode_error("pick_place", "xarm6", "bio_gripper_g2", "dry-run") is None
    assert gripper_mode_error("pick_place", "xarm6", "bio_gripper_g2", "real") is None
    assert gripper_mode_error("pick_place", "xarm6", "bio_gripper_g2", "sdk-sim") is None
    assert gripper_mode_error("pick_place", "xarm7", "bio_gripper_g2", "real") is not None
    assert gripper_mode_error("pick_place", "lite6", "bio_gripper_g2", "sdk-sim") is not None
    assert gripper_mode_error("pick_place", "xarm6", "robotiq_2f_85", "real") is None
    assert gripper_mode_error("pick_place", "xarm6", "robotiq_2f_85", "sdk-sim") is None
    assert gripper_mode_error("pick_place", "xarm6", "robotiq_2f_140", "real") is not None
    assert gripper_mode_error("pick_place", "xarm6", "robotiq_2f_140", "sdk-sim") is not None
    assert gripper_mode_error("pick_place", "xarm6", "vacuum_gripper", "sim") is not None
    assert gripper_mode_error("pick_place", "lite6", "vacuum_gripper", "real") is not None
    assert gripper_mode_error("pick_place", "xarm6", "vacuum_gripper", "real") is None


def test_reserved_carrier_slot_defaults_empty_and_preserves_hashes() -> None:
    assert CARRIER_CAPABILITIES == {}
    assert available_carriers() == ()
    assert assembly.carriers() == {}
    assert assembly.supported_carriers("xarm6") == ()
    assert not assembly.supports_carrier("xarm6", "linear_motor_al0700")

    with pytest.raises(ConfigError, match="unknown carrier"):
        load_robot_config("xarm6", carrier="linear_motor_al0700")
    with pytest.raises(ValueError, match="unknown carrier"):
        robot_visual_glb_urdf("xarm6", carrier="linear_motor_al0700")

    base = load_robot_config("xarm6")
    assert base.carrier is None
    assert "carrier" not in robot_config_dict(base, include_sources=False)
    assert "carrier" not in _config_to_dict(base)

    # CarrierConfig stays excluded from config dict while None, and participates once populated.
    carrier_spec = CarrierConfig(
        name="linear_motor_al0700",
        joint_names=("al0700_joint",),
        joint_type="prismatic",
        travel_lower_m=0.0,
        travel_upper_m=0.7,
        mount_z_m=0.107,
        mount_yaw_rad=-math.pi / 2.0,
        dynamic_visual_plugin="drag_chain",
    )
    with_carrier_payload = _config_to_dict(type(base)(**{**base.__dict__, "carrier": carrier_spec}))
    assert with_carrier_payload["carrier"]["name"] == "linear_motor_al0700"
    assert with_carrier_payload != _config_to_dict(base)


def test_carrier_slot_assembly_ref_validation_and_fake_catalog(tmp_path: Path) -> None:
    ref = assembly.parse_assembly_ref("assembly:gripper_g2+linear_motor_al0700")
    assert ref == assembly.AssemblyRef("gripper_g2", "glb", None, False, None, "linear_motor_al0700")
    assert str(ref) == "assembly:gripper_g2+linear_motor_al0700"
    assert (
        assembly.assembly_ref("gripper_g2", carrier="linear_motor_al0700") == "assembly:gripper_g2+linear_motor_al0700"
    )
    with pytest.raises(assembly.AssemblyError, match="mutually exclusive"):
        assembly.parse_assembly_ref("assembly:gripper_g2+mounting_plate+linear_motor_al0700")
    with pytest.raises(assembly.AssemblyError, match="mutually exclusive"):
        assembly.validate_assembly("xarm6", "gripper_g2", mounting_plate=True, carrier="linear_motor_al0700")

    # Synthetic assembly.yaml + CarrierCapability entry mirroring AL0700 spec (xarm5/6/7 only, exclusive with plate).
    base_yaml = yaml.safe_load((PROJECT_ROOT / "assets/urdf/assembly.yaml").read_text(encoding="utf-8"))
    base_yaml["format_version"] = 7
    base_yaml["carriers"] = {
        "linear_motor_al0700": {
            "source": "linear_motor_al0700/al0700.urdf",
            "base_link": "al0700_base_link",
            "carriage_link": "al0700_carriage_link",
            "joint_name": "al0700_joint",
            "joint_type": "prismatic",
            "mount_joint": "carrier_fix",
            "robots": ["xarm5_1305", "xarm6_1305", "xarm7_1305"],
            "travel_m": [0.0, 0.7],
            "mount": {"xyz": [0.0, 0.0, 0.107], "rpy": [0.0, 0.0, -math.pi / 2.0]},
            "dynamic_visual_plugin": "drag_chain",
        }
    }
    (tmp_path / "assets/urdf").mkdir(parents=True)
    (tmp_path / "assets/urdf/assembly.yaml").write_text(yaml.safe_dump(base_yaml), encoding="utf-8")
    carrier_urdf = tmp_path / "assets/urdf/linear_motor_al0700/al0700.urdf"
    carrier_urdf.parent.mkdir(parents=True)
    carrier_urdf.write_text("<robot name='al0700'/>", encoding="utf-8")
    for profile in (get_robot_model(r) for r in ("xarm5", "xarm6", "xarm7", "uf850", "lite6")):
        rel_arm = tmp_path / "assets/urdf/robots" / profile.assets_dir.name / profile.visual_glb_urdf
        rel_arm.parent.mkdir(parents=True, exist_ok=True)
        rel_arm.write_text("<robot name='arm'/>", encoding="utf-8")

    assert assembly.supported_carriers("xarm6", root=tmp_path) == ("linear_motor_al0700",)
    assert not assembly.supports_carrier("uf850", "linear_motor_al0700", root=tmp_path)
    assert not assembly.supports_carrier("lite6", "linear_motor_al0700", root=tmp_path)
    with pytest.raises(assembly.AssemblyError, match="not supported on lite6"):
        assembly.validate_assembly("lite6", None, carrier="linear_motor_al0700", root=tmp_path)
    with pytest.raises(assembly.AssemblyError, match="not yet implemented"):
        assembly.build_assembly_tree("xarm6", None, carrier="linear_motor_al0700", root=tmp_path)

    fake_registry = {
        "linear_motor_al0700": CarrierCapability(
            name="linear_motor_al0700",
            display_name="AL0700 Linear Rail",
            supported_robots=("xarm5_1305", "xarm6_1305", "xarm7_1305"),
            joint_names=("al0700_joint",),
            joint_type="prismatic",
            travel_m=(0.0, 0.7),
            mount_z_m=0.107,
            mount_yaw_rad=-math.pi / 2.0,
            mutually_exclusive_with_mounting_plate=True,
            dynamic_visual_plugin="drag_chain",
            available=True,
        )
    }
    validated = validate_carrier_combination("xarm6", "linear_motor_al0700", registry=fake_registry)
    assert validated is fake_registry["linear_motor_al0700"]
    with pytest.raises(ValueError, match="not supported on uf850"):
        validate_carrier_combination("uf850", "linear_motor_al0700", registry=fake_registry)
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_carrier_combination("xarm6", "linear_motor_al0700", mounting_plate=True, registry=fake_registry)


def test_capability_table_render_smoke() -> None:
    en_rows = render_robot_capability_table("en")
    zh_rows = render_robot_capability_table("zh")
    assert len(en_rows) == 7
    assert len(zh_rows) == 7
    with pytest.raises(ValueError, match="unsupported table language"):
        render_robot_capability_table("fr")

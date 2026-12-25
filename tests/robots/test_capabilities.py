"""Single-source-of-truth capability registry and reserved carrier slot tests."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import yaml

from ufactory.config import CarrierProfile, ConfigError, load_runtime_config, runtime_config_dict
from ufactory.config.loader import _canonical_payload, config_sha256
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
    canonical_end_effectors,
    find_end_effector_capability,
    get_end_effector_capability,
    gripper_mode_error,
    render_robot_capability_table,
    resolve_end_effector_name,
    task_gripper_choices,
    validate_carrier_combination,
    viewer_demo_grippers,
)
from ufactory.robots.paths import robot_visual_glb_urdf
from ufactory.robots.registry import PROJECT_ROOT, get_robot_profile
from ufactory.robots.runtime import (
    BIO_GRIPPER_G2_GRIPPER_PARAMS,
    G2_GRIPPER_PARAMS,
    LITE6_GRIPPER_PARAMS,
    LITE6_VACUUM_GRIPPER_PARAMS,
    ROBOTIQ_2F_85_GRIPPER_PARAMS,
    ROBOTIQ_2F_140_GRIPPER_PARAMS,
    VACUUM_GRIPPER_PARAMS,
)
from ufactory.visualization.demo_settings import CALIBRATED_DEMO_GRIPPERS
from ufactory.visualization.standalone_gripper import STANDALONE_TOOL_SPECS

_ROBOTS = ROBOT_DISPLAY_ORDER


def test_registry_matches_assembly_yaml_end_effectors_and_aliases() -> None:
    assert set(END_EFFECTOR_CAPABILITIES) == set(assembly.end_effectors())
    assert canonical_end_effectors() == tuple(END_EFFECTOR_CAPABILITIES)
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


def test_registry_syncs_with_yaml_overlays_runtime_params_and_standalone_specs() -> None:
    expected_params = {
        "gripper_g2": G2_GRIPPER_PARAMS,
        "lite6_gripper": LITE6_GRIPPER_PARAMS,
        "robotiq_2f_85": ROBOTIQ_2F_85_GRIPPER_PARAMS,
        "robotiq_2f_140": ROBOTIQ_2F_140_GRIPPER_PARAMS,
        "bio_gripper_g2": BIO_GRIPPER_G2_GRIPPER_PARAMS,
        "vacuum_gripper": VACUUM_GRIPPER_PARAMS,
        "lite6_vacuum_gripper": LITE6_VACUUM_GRIPPER_PARAMS,
    }
    for name, cap in END_EFFECTOR_CAPABILITIES.items():
        params = expected_params[name]
        assert params.family == cap.control.family
        assert params.drive_joint == cap.control.drive_joint
        assert params.all_joint_names == cap.control.all_joint_names
        assert params.finger_link_names == cap.control.finger_link_names
        assert params.tcp_offset_mm_deg == pytest.approx(cap.control.tcp_offset_mm_deg)
        assert name in STANDALONE_TOOL_SPECS
        spec = STANDALONE_TOOL_SPECS[name]
        assert spec.calibrated_g2 is bool(cap.calibrated_adaptive and cap.sim_section == "g2")
        from ufactory.robots.capabilities import GripperActuationKind

        assert spec.calibrated_bio_g2 is (cap.actuation_kind is GripperActuationKind.LEAD_SCREW_PARALLEL)
        assert spec.calibrated_robotiq == (
            cap.name if cap.calibrated_adaptive and cap.sim_section == "robotiq" else None
        )

        if cap.overlay_yaml is not None:
            overlay_path = PROJECT_ROOT / cap.overlay_yaml
            assert overlay_path.is_file()
            overlay = yaml.safe_load(overlay_path.read_text(encoding="utf-8"))
            assert tuple(float(v) for v in overlay["gripper"]["tcp_offset"]) == pytest.approx(
                cap.control.tcp_offset_mm_deg
            )

    all_standalone_parts = (
        set(assembly.end_effectors())
        | set(assembly.adapters())
        | set(assembly.ft_sensors())
        | set(assembly.mounting_plates())
    )
    assert set(STANDALONE_TOOL_SPECS) == all_standalone_parts
    assert calibrated_adaptive_adapters() == frozenset({"g2", "robotiq_2f_85", "robotiq_2f_140"})
    assert set(CALIBRATED_DEMO_GRIPPERS) <= set(viewer_demo_grippers())
    assert set(task_gripper_choices("pick_place", include_default=False)) <= set(canonical_end_effectors())
    assert set(task_gripper_choices("packaging_showcase", include_default=False)) <= set(canonical_end_effectors())

    for robot in _ROBOTS:
        cfg = load_runtime_config(robot, task="packaging_showcase")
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
                for gripper in canonical_end_effectors():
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
        load_runtime_config("xarm6", carrier="linear_motor_al0700")
    with pytest.raises(ValueError, match="unknown carrier"):
        robot_visual_glb_urdf("xarm6", carrier="linear_motor_al0700")

    base = load_runtime_config("xarm6")
    assert base.carrier is None
    assert "carrier" not in runtime_config_dict(base, include_provenance=False)
    assert "carrier" not in _canonical_payload(base)

    # CarrierProfile stays excluded from canonical payload while None, and participates once populated.
    carrier_spec = CarrierProfile(
        name="linear_motor_al0700",
        joint_names=("al0700_joint",),
        joint_type="prismatic",
        travel_lower_m=0.0,
        travel_upper_m=0.7,
        mount_z_m=0.107,
        mount_yaw_rad=-math.pi / 2.0,
        dynamic_visual_plugin="drag_chain",
    )
    with_carrier_payload = _canonical_payload(type(base)(**{**base.__dict__, "carrier": carrier_spec}))
    assert with_carrier_payload["carrier"]["name"] == "linear_motor_al0700"
    assert config_sha256(with_carrier_payload) != base.sha256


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
    base_yaml["schema_version"] = 7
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
    for profile in (get_robot_profile(r) for r in ("xarm5", "xarm6", "xarm7", "uf850", "lite6")):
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

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ufactory.config import (
    ConfigError,
    GraspObjectSpec,
    RepositoryAssetLocator,
    ResolvedRuntimeConfig,
    dump_runtime_config,
    load_runtime_config,
    resolve_pick_place_object_spec,
    runtime_config_dict,
)
from ufactory.config.models import G2_NOSLIP_ITERATIONS

ROBOTS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")


@pytest.mark.parametrize(
    "value",
    ["[ab]", "[[a]]", "[[a, a]]", "[[a, b], [b, a]]", "[[a, 1]]", "[[a, '']]"],
)
def test_invalid_geometry_exclusions_are_rejected(tmp_path: Path, value: str) -> None:
    path = tmp_path / "bad_pairs.yaml"
    path.write_text(f"format_version: 1\ngripper:\n  excluded_geometry_pairs: {value}\n")
    with pytest.raises(ValueError, match="excluded_geometry_pairs"):
        load_runtime_config("lite6", config_path=path)


def test_collision_pair_settings_left_trajectory_check(tmp_path: Path) -> None:
    """Trajectory collision checks skip every pair below the flange; old per-robot pair lists are no longer config."""
    lite6 = load_runtime_config("lite6")
    assert lite6.gripper is not None
    assert lite6.gripper.excluded_geometry_pairs == (("uflite_finger1_0", "uflite_finger2_0"),)
    assert load_runtime_config("xarm6", gripper="robotiq_2f_85").gripper.excluded_geometry_pairs == ()
    for robot, text in (
        ("xarm6", "robot:\n  adjacent_collision_pairs: [[left_finger, left_inner_knuckle]]\n"),
        ("lite6", "safety:\n  excluded_geometry_pairs: [[uflite_finger1_0, uflite_finger2_0]]\n"),
    ):
        path = tmp_path / f"{robot}_old_pairs.yaml"
        path.write_text(f"format_version: 1\n{text}")
        with pytest.raises(ValueError, match="unknown configuration field"):
            load_runtime_config(robot, config_path=path)


def test_all_default_robot_configs_are_stable_and_assets_exist():
    locator = RepositoryAssetLocator.discover()
    first = {name: load_runtime_config(name).sha256 for name in ROBOTS}
    second = {name: load_runtime_config(name).sha256 for name in ROBOTS}
    assert first == second
    assert len(set(first.values())) == len(ROBOTS)
    locator.validate_index()


def test_unknown_config_field_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("format_version: 1\nmotion:\n  mystery: 3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown configuration field"):
        load_runtime_config("xarm6", config_path=path)


@pytest.mark.parametrize("value", [".nan", ".inf", "-.inf"])
def test_non_finite_config_is_rejected(tmp_path: Path, value: str):
    path = tmp_path / "bad.yaml"
    path.write_text(
        f"format_version: 1\nmotion:\n  joint_speed_rad_s: {value}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="finite"):
        load_runtime_config("xarm6", config_path=path)


def test_cli_scalar_override_changes_hash_and_xarm_ip_does_not(monkeypatch: pytest.MonkeyPatch):
    base = load_runtime_config("xarm6")
    changed = load_runtime_config("xarm6", overrides={"motion.rate_hz": 100.0})
    monkeypatch.setenv("XARM_IP", "192.0.2.10")
    with_ip = load_runtime_config("xarm6")
    assert changed.sha256 != base.sha256
    assert with_ip.sha256 == base.sha256


def test_dump_config_contains_sources_and_hash_without_importing_genesis():
    text = dump_runtime_config(load_runtime_config("xarm6"))
    assert "format_version: 1" in text
    assert "sources:" in text
    assert "sha256:" in text


def test_default_calibrated_g2_contact_profile_is_explicit() -> None:
    simulation = load_runtime_config("xarm6").simulation
    assert simulation.rate_hz == pytest.approx(250.0)
    assert simulation.substeps == 2
    assert simulation.constraint_solver == "newton"
    assert simulation.friction_cone == "pyramidal"
    assert simulation.contact_resolution == "convex"
    assert simulation.solver_iterations == 100
    assert simulation.noslip_iterations == G2_NOSLIP_ITERATIONS == 0
    assert simulation.constraint_time_constant_s == pytest.approx(0.005)
    assert simulation.use_gjk_collision is True


@pytest.mark.parametrize("robot", ["xarm5", "xarm6", "xarm7", "uf850"])
def test_g2_robots_use_unified_noslip_default(robot: str) -> None:
    assert load_runtime_config(robot).simulation.noslip_iterations == G2_NOSLIP_ITERATIONS == 0
    assert (
        load_runtime_config(robot, task="packaging_showcase").simulation.noslip_iterations == G2_NOSLIP_ITERATIONS == 0
    )
    assert load_runtime_config("lite6").simulation.noslip_iterations == 0


def test_g2_noslip_default_can_be_overridden_by_user_config(tmp_path: Path) -> None:
    path = tmp_path / "noslip.yaml"
    path.write_text("format_version: 1\nsimulation:\n  noslip_iterations: 5\n", encoding="utf-8")
    assert load_runtime_config("xarm6", config_path=path).simulation.noslip_iterations == 5


@pytest.mark.parametrize("value", [0, -1, 31.5, 32.0, True, "many", "32"])
def test_simulation_substeps_must_be_a_positive_integer(tmp_path: Path, value: object) -> None:
    path = tmp_path / "bad_substeps.yaml"
    yaml_value = f"'{value}'" if isinstance(value, str) else str(value).lower()
    path.write_text(
        f"format_version: 1\nsimulation:\n  substeps: {yaml_value}\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"simulation\.substeps must be a positive integer"):
        load_runtime_config("xarm6", config_path=path)


@pytest.mark.parametrize(
    ("task", "legacy_field"),
    [("pick_place", "substeps"), ("packaging_showcase", "simulation_substeps")],
)
def test_legacy_task_substep_fields_are_rejected(tmp_path: Path, task: str, legacy_field: str) -> None:
    path = tmp_path / "legacy_substeps.yaml"
    path.write_text(
        f"format_version: 1\ntask:\n  parameters:\n    {legacy_field}: 32\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=rf"unknown configuration field: task\.parameters\.{legacy_field}"):
        load_runtime_config("xarm6", task=task, config_path=path)


@pytest.mark.parametrize(
    "body,match",
    [
        ("friction_cone: future", "friction_cone"),
        ("contact_resolution: future", "contact_resolution"),
        ("constraint_solver: cg", "constraint_solver"),
        ("friction_cone: elliptic\n  noslip_iterations: 5", "elliptic friction"),
        ("contact_resolution: signorini", "signorini contact"),
    ],
)
def test_invalid_rigid_contact_configuration_is_rejected(tmp_path: Path, body: str, match: str) -> None:
    path = tmp_path / "bad_physics.yaml"
    path.write_text(f"format_version: 1\nsimulation:\n  {body}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_runtime_config("xarm6", config_path=path)


@pytest.mark.parametrize("robot", ROBOTS)
def test_all_robots_share_the_30mm_17g_table_object(robot: str):
    config = load_runtime_config(robot)
    spec = resolve_pick_place_object_spec(config)
    assert spec.size_m == pytest.approx((0.030, 0.030, 0.030))
    assert spec.mass_kg == pytest.approx(0.017)
    assert spec.rest_center_z_m == pytest.approx(0.015)
    params = config.task.parameters
    for name in (
        "fixed_object_position_m",
        "fixed_target_position_m",
    ):
        assert float(params[name][2]) == pytest.approx(0.015)


def test_grasp_object_spec_defensively_freezes_values():
    mutable_size = [0.030, 0.030, 0.030]
    spec = GraspObjectSpec(mutable_size, 0.017)  # type: ignore[arg-type]
    mutable_size[2] = 1.0

    assert spec.size_m == pytest.approx((0.030, 0.030, 0.030))
    assert spec.rest_center_z_m == pytest.approx(0.015)


@pytest.mark.parametrize(
    "body,match",
    [
        ("object_size_m: [0.03, 0.03]", "expected 3 values"),
        ("object_size_m: [0.03, -0.03, 0.03]", "must be positive"),
        ("object_mass_kg: 0", "must be finite and positive"),
        ("fixed_object_position_m: [0.3, 0.0]", "expected 3 values"),
        ("default_ee_position_m: [.nan, 0.0, 0.3]", "must be finite"),
    ],
)
def test_invalid_grasp_object_configuration_is_rejected(tmp_path: Path, body: str, match: str):
    path = tmp_path / "bad_object.yaml"
    path.write_text(f"format_version: 1\ntask:\n  parameters:\n    {body}\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=match):
        load_runtime_config("xarm6", config_path=path)


def test_object_mass_override_changes_config_hash():
    base = load_runtime_config("xarm6")
    changed = load_runtime_config("xarm6", overrides={"task.parameters.object_mass_kg": 0.018})
    assert resolve_pick_place_object_spec(changed).mass_kg == pytest.approx(0.018)
    assert changed.sha256 != base.sha256


@pytest.mark.parametrize(
    ("variant", "open_m", "default_z"),
    [("robotiq_2f_85", 0.085, 0.30), ("robotiq_2f_140", 0.140, 0.36)],
)
def test_robotiq_gripper_config_resolution_and_validation(variant: str, open_m: float, default_z: float):
    cfg = load_runtime_config("xarm6", gripper=variant)
    assert cfg.gripper is not None
    assert cfg.gripper.adapter == variant
    assert cfg.gripper.open_gap_m == pytest.approx(open_m)
    assert cfg.robot.urdf == f"assembly:{variant}"
    assert float(cfg.task.parameters["default_ee_position_m"][2]) == pytest.approx(default_z)

    pack_cfg = load_runtime_config("uf850", task="packaging_showcase", gripper=variant)
    assert pack_cfg.gripper is not None and pack_cfg.gripper.adapter == variant

    with pytest.raises(ConfigError, match="not supported"):
        load_runtime_config("lite6", gripper=variant)

    with pytest.raises(ConfigError, match="reach"):
        load_runtime_config("xarm6", task="reach", gripper=variant)


def test_robotiq_2f_85_rejects_position_mm_above_85():
    with pytest.raises(ConfigError, match="85"):
        load_runtime_config("xarm6", gripper="robotiq_2f_85", overrides={"simulation.robotiq.position_mm": 100.0})


@pytest.mark.parametrize("robot", ["xarm5", "xarm6", "xarm7", "uf850"])
@pytest.mark.parametrize("alias", ["bio_gripper_g2", "bio_g2"])
def test_bio_g2_config_resolution_for_supported_arms(robot: str, alias: str):
    cfg = load_runtime_config(robot, gripper=alias)
    assert cfg.gripper is not None
    assert cfg.gripper.adapter == "bio_g2"
    assert cfg.gripper.closed_gap_m == pytest.approx(0.071)
    assert cfg.gripper.open_gap_m == pytest.approx(0.150)
    assert cfg.robot.urdf == "assembly:bio_gripper_g2"
    assert list(cfg.task.parameters["fixed_object_position_m"]) == pytest.approx([0.38, -0.12, 0.015])
    assert list(cfg.task.parameters["fixed_target_position_m"]) == pytest.approx([0.38, 0.12, 0.015])
    assert list(cfg.task.parameters["default_ee_position_m"]) == pytest.approx([0.38, -0.12, 0.30])


def test_bio_g2_config_rejects_lite6_and_reach():
    with pytest.raises(ConfigError, match="not supported"):
        load_runtime_config("lite6", gripper="bio_gripper_g2")
    with pytest.raises(ConfigError, match="reach"):
        load_runtime_config("xarm6", task="reach", gripper="bio_gripper_g2")


def test_default_g2_and_robotiq_hashes_are_unchanged():
    g2_cfg = load_runtime_config("xarm6")
    robotiq_cfg = load_runtime_config("xarm6", gripper="robotiq_2f_85")
    bio_cfg = load_runtime_config("xarm6", gripper="bio_gripper_g2")
    assert g2_cfg.gripper is not None and g2_cfg.gripper.kp == pytest.approx(40.0)
    assert g2_cfg.gripper.tcp_offset == pytest.approx((0.0, 0.0, 178.6, 0.0, 0.0, 0.0))
    assert robotiq_cfg.gripper is not None and robotiq_cfg.gripper.tcp_offset == pytest.approx(
        (0.0, 0.0, 173.8, 0.0, 0.0, 0.0)
    )
    assert bio_cfg.gripper is not None and bio_cfg.gripper.tcp_offset == pytest.approx(
        (157.64, 0.0, 59.5, 0.0, 0.0, 0.0)
    )
    assert g2_cfg.sha256 == "840df85900dc1198a1a6b34fe27229eb1dd7c088b77c20f8161af6e1160811ae"
    assert robotiq_cfg.sha256 == "05a6ee10ce610abb132b33b4da36f5db6b82e6798120eb87feefb7be2f018e19"
    assert bio_cfg.sha256 == "d549b2ff054b5402bab0ab8b40353d75942439279870f98a71c7e0b82faea0f9"

    assert "assets/configs/runtime/grippers/gripper_g2.yaml" in g2_cfg.sources
    lite6_cfg = load_runtime_config("lite6")
    assert "assets/configs/runtime/grippers/lite6_gripper.yaml" in lite6_cfg.sources
    lite6_vac = load_runtime_config("lite6", gripper="lite6_vacuum_gripper")
    assert lite6_vac.gripper is not None
    assert lite6_vac.gripper.adapter == "lite6_vacuum_gripper"
    assert lite6_vac.gripper.excluded_geometry_pairs == ()
    assert lite6_vac.gripper.tcp_offset == pytest.approx((0.0, 0.0, 61.0, 0.0, 0.0, 0.0))

    overridden = load_runtime_config("xarm6", overrides={"gripper.tcp_offset": [0.0, 0.0, 180.0, 0.0, 0.0, 0.0]})
    assert overridden.sha256 != g2_cfg.sha256
    with pytest.raises(ConfigError, match="gripper.tcp_offset"):
        load_runtime_config("xarm6", overrides={"gripper.tcp_offset": [0.0, 0.0, 180.0]})
    for removed_field in (
        "gripper.tool_tip_offset_z_m",
        "gripper.finger_pad_below_center_m",
        "gripper.finger_close_descent_m",
    ):
        with pytest.raises(ConfigError, match="unknown"):
            load_runtime_config("xarm6", overrides={removed_field: 0.01})


@pytest.mark.parametrize("robot", ROBOTS)
def test_default_approx_motion_and_simulation_rate_defaults(robot: str) -> None:
    cfg = load_runtime_config(robot)
    assert cfg.motion.allow_approx_motion is False
    assert cfg.motion.rate_hz == pytest.approx(50.0)
    assert cfg.simulation.rate_hz == pytest.approx(250.0)
    assert cfg.robot.ft_sensor is None
    assert cfg.robot.has_ft_sensor is False
    assert float(cfg.task.parameters["place_object_bottom_clearance_m"]) == pytest.approx(0.001)


def test_allow_approx_motion_and_sim_rate_overrides_change_hash_and_validate(tmp_path: Path) -> None:
    base = load_runtime_config("uf850")
    approx_cfg = load_runtime_config("uf850", overrides={"motion.allow_approx_motion": True})
    rate_cfg = load_runtime_config("uf850", overrides={"simulation.rate_hz": 250.0})
    assert approx_cfg.motion.allow_approx_motion is True
    assert rate_cfg.simulation.rate_hz == pytest.approx(250.0)
    assert rate_cfg.sha256 == base.sha256
    assert approx_cfg.sha256 != base.sha256

    for mismatched in (50.0, 200.0):
        with pytest.raises(ConfigError, match=r"simulation\.rate_hz must match official firmware rate"):
            load_runtime_config("uf850", overrides={"simulation.rate_hz": mismatched})

    ft_cfg = load_runtime_config("xarm7", overrides={"robot.urdf": "assembly:gripper_g2+ft_sensor_ai1500"})
    assert ft_cfg.robot.ft_sensor == "ft_sensor_ai1500"
    assert ft_cfg.robot.has_ft_sensor is True
    assert ft_cfg.simulation.rate_hz == pytest.approx(200.0)

    ft_explicit_cfg = load_runtime_config(
        "xarm7",
        task="reach",
        overrides={"robot.ft_sensor": "ft_sensor_ai1500"},
    )
    assert ft_explicit_cfg.robot.ft_sensor == "ft_sensor_ai1500"
    assert ft_explicit_cfg.robot.has_ft_sensor is True
    assert ft_explicit_cfg.simulation.rate_hz == pytest.approx(200.0)

    with pytest.raises(ConfigError, match="conflicts with assembly urdf"):
        load_runtime_config("xarm7", overrides={"robot.ft_sensor": "ft_sensor_ai1500"})

    with pytest.raises(ConfigError, match=r"simulation\.rate_hz must match official firmware rate"):
        load_runtime_config(
            "xarm7",
            overrides={
                "robot.urdf": "assembly:gripper_g2+ft_sensor_ai1500",
                "simulation.rate_hz": 250.0,
            },
        )

    with pytest.raises(ConfigError, match="conflicts with assembly urdf"):
        load_runtime_config(
            "xarm7",
            overrides={
                "robot.urdf": "assembly:gripper_g2+ft_sensor_ai1500",
                "robot.ft_sensor": "none",
            },
        )

    for bad_approx in (1, "true", 0):
        with pytest.raises(ConfigError, match=r"motion\.allow_approx_motion must be a boolean"):
            load_runtime_config("uf850", overrides={"motion.allow_approx_motion": bad_approx})

    for bad_rate in (0.0, -50.0, float("nan"), float("inf"), True):
        with pytest.raises(ConfigError, match=r"simulation\.rate_hz must be finite"):
            load_runtime_config("uf850", overrides={"simulation.rate_hz": bad_rate})

    for bad_clearance in (-0.001, float("nan"), float("inf")):
        with pytest.raises(ConfigError, match="place_object_bottom_clearance_m"):
            load_runtime_config("xarm7", overrides={"task.parameters.place_object_bottom_clearance_m": bad_clearance})

    bad_yaml = tmp_path / "bad_approx.yaml"
    bad_yaml.write_text("format_version: 1\nmotion:\n  allow_approx_motion: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="boolean"):
        load_runtime_config("uf850", config_path=bad_yaml)


@pytest.mark.parametrize("robot", ROBOTS)
def test_all_robots_define_compensated_and_raw_joint_dynamics(robot: str) -> None:
    cfg = load_runtime_config(robot)
    dof = cfg.robot.dof
    assert cfg.arm.dynamics_profile == "compensated"
    assert cfg.arm.dynamics is not None
    assert len(cfg.arm.dynamics.kt_output_nm_per_a) == dof
    assert all(val > 0.0 for val in cfg.arm.dynamics.kt_output_nm_per_a)

    comp = cfg.arm.resolve_joint_dynamics("compensated")
    raw = cfg.arm.resolve_joint_dynamics("raw")
    assert comp is not None and raw is not None
    assert comp == cfg.arm.resolve_joint_dynamics()
    assert comp.frictionloss == tuple(0.0 for _ in range(dof))
    assert any(val > 0.0 for val in raw.frictionloss)
    assert comp.armature == raw.armature
    assert comp.damping == raw.damping

    raw_cfg = load_runtime_config(robot, overrides={"arm.dynamics_profile": "raw"})
    assert raw_cfg.arm.dynamics_profile == "raw"
    assert raw_cfg.arm.resolve_joint_dynamics() == raw
    assert raw_cfg.sha256 != cfg.sha256


def test_invalid_dynamics_profile_and_values_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="arm.dynamics_profile"):
        load_runtime_config("xarm6", overrides={"arm.dynamics_profile": "unknown"})

    bad_neg = tmp_path / "bad_dyn.yaml"
    bad_neg.write_text(
        "format_version: 1\narm:\n  dynamics:\n    profiles:\n      raw:\n        frictionloss: [-1.0, 0, 0, 0, 0, 0]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="non-negative"):
        load_runtime_config("xarm6", config_path=bad_neg)

    bad_dr = tmp_path / "bad_dr.yaml"
    bad_dr.write_text(
        "format_version: 1\narm:\n  dynamics:\n    domain_randomization:\n      damping_rel_range: [1.5, 0.5]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="0 < low <= high"):
        load_runtime_config("xarm6", config_path=bad_dr)


@pytest.mark.parametrize("robot", ROBOTS)
def test_reach_uses_unified_2_substeps_without_g2_time_constant_leak(robot: str) -> None:
    cfg = load_runtime_config(robot, task="reach")
    assert cfg.gripper is None
    assert cfg.simulation.rate_hz == pytest.approx(250.0)
    assert cfg.simulation.substeps == 2
    assert cfg.simulation.constraint_time_constant_s == pytest.approx(0.005)
    assert cfg.simulation.noslip_iterations == 0
    assert load_runtime_config(robot, task="pick_place").simulation.substeps == 2
    if robot != "lite6":
        assert load_runtime_config(robot, task="packaging_showcase").simulation.substeps == 2


def test_reach_substeps_can_be_overridden_by_yaml_and_dotted_overrides(tmp_path: Path) -> None:
    base = load_runtime_config("xarm6", task="reach")
    override_yaml = tmp_path / "reach_32.yaml"
    override_yaml.write_text("format_version: 1\nsimulation:\n  substeps: 32\n", encoding="utf-8")

    from_yaml = load_runtime_config("xarm6", task="reach", config_path=override_yaml)
    from_override = load_runtime_config("xarm6", task="reach", overrides={"simulation.substeps": 32})

    assert from_yaml.simulation.substeps == 32
    assert from_override.simulation.substeps == 32
    assert from_yaml.sha256 == from_override.sha256
    assert from_yaml.sha256 != base.sha256


def test_reach_excludes_gripper_yaml_sources_and_rejects_gripper_config(tmp_path: Path) -> None:
    for robot in ROBOTS:
        cfg = load_runtime_config(robot, task="reach")
        assert cfg.gripper is None
        assert not any("grippers/" in src for src in cfg.sources)

    with pytest.raises(ConfigError, match="reach task does not support gripper"):
        load_runtime_config("xarm6", task="reach", overrides={"gripper.kp": 50.0})

    gripper_yaml = tmp_path / "reach_with_gripper.yaml"
    gripper_yaml.write_text("format_version: 1\ngripper:\n  kp: 50.0\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="reach task does not support gripper"):
        load_runtime_config("xarm6", task="reach", config_path=gripper_yaml)


def _config_values(config: ResolvedRuntimeConfig) -> dict[str, Any]:
    return runtime_config_dict(config, include_provenance=False)


@pytest.mark.parametrize("robot", ("xarm5", "xarm6", "xarm7", "uf850", "lite6"))
def test_pick_place_example_override_slows_cartesian_motion_on_every_robot(robot: str) -> None:
    override_yaml = (
        Path(__file__).resolve().parents[2] / "examples" / "simulation" / "pick_place" / "runtime.example.yaml"
    )
    baseline = load_runtime_config(robot, task="pick_place")
    resolved = load_runtime_config(robot, task="pick_place", config_path=override_yaml)

    # Slower than every robot's own tuning (Lite6 pick-place: 0.12 m/s), so the override is visible.
    assert resolved.motion.cartesian_speed_m_s < baseline.motion.cartesian_speed_m_s
    assert resolved.motion.cartesian_acceleration_m_s2 < baseline.motion.cartesian_acceleration_m_s2
    expected = _config_values(baseline)
    expected["motion"].update(cartesian_speed_m_s=0.100, cartesian_acceleration_m_s2=0.500)
    assert _config_values(resolved) == expected
    assert resolved.sources[-1] == str(override_yaml.resolve())


@pytest.mark.parametrize("robot", ("xarm5", "xarm6", "xarm7", "uf850", "lite6"))
def test_packaging_example_override_doubles_release_settle_on_every_robot(robot: str) -> None:
    override_yaml = (
        Path(__file__).resolve().parents[2] / "examples" / "simulation" / "packaging" / "runtime.example.yaml"
    )
    baseline = load_runtime_config(robot, task="packaging_showcase")
    resolved = load_runtime_config(robot, task="packaging_showcase", config_path=override_yaml)

    assert baseline.task.parameters["post_release_settle_s"] == pytest.approx(0.500)
    expected = _config_values(baseline)
    expected["task"]["parameters"]["post_release_settle_s"] = 1.000
    assert _config_values(resolved) == expected
    assert resolved.sources[-1] == str(override_yaml.resolve())


def test_example_style_override_rejects_unknown_fields(tmp_path: Path) -> None:
    override_yaml = tmp_path / "invalid.yaml"
    override_yaml.write_text("format_version: 1\nmotion:\n  unknown_rate: 50\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="unknown"):
        load_runtime_config("xarm6", task="pick_place", config_path=override_yaml)


def test_resolve_runtime_config_sources_handles_builtin_and_absolute_override(tmp_path: Path) -> None:
    from ufactory.config import resolve_runtime_config_sources

    override_yaml = tmp_path / "reach_override.yaml"
    override_yaml.write_text("format_version: 1\ntask:\n  parameters:\n    episode_length_s: 0.16\n", encoding="utf-8")
    cfg = load_runtime_config("xarm6", task="reach", config_path=override_yaml)
    resolved = resolve_runtime_config_sources(cfg)
    assert override_yaml.resolve() in resolved
    assert len(resolved) == len(set(resolved))
    assert all(p.is_file() for p in resolved)


@pytest.mark.parametrize(
    ("dotted", "yaml_section", "yaml_key"),
    [
        ("gripper.real_command", "gripper", "real_command"),
        ("gripper.feedback", "gripper", "feedback"),
        ("gripper.closed_loop", "gripper", "closed_loop"),
        ("motion.allow_approx_motion", "motion", "allow_approx_motion"),
        ("simulation.show_viewer", "simulation", "show_viewer"),
        ("safety.require_kinematics", "safety", "require_kinematics"),
        ("safety.require_collision", "safety", "require_collision"),
    ],
)
def test_boolean_config_switches_reject_non_bool_in_yaml_and_overrides(
    tmp_path: Path,
    dotted: str,
    yaml_section: str,
    yaml_key: str,
) -> None:
    from ufactory.manipulation.workflow import real_gripper_error

    for bad_value in ("false", "true", "0", 0, 1, None):
        with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
            load_runtime_config("xarm6", overrides={dotted: bad_value})

    bad_yaml = tmp_path / f"bad_{yaml_section}_{yaml_key}.yaml"
    bad_yaml.write_text(f'format_version: 1\n{yaml_section}:\n  {yaml_key}: "false"\n', encoding="utf-8")
    with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
        load_runtime_config("xarm6", config_path=bad_yaml)

    good_yaml = tmp_path / f"good_{yaml_section}_{yaml_key}.yaml"
    good_yaml.write_text(f"format_version: 1\n{yaml_section}:\n  {yaml_key}: false\n", encoding="utf-8")
    cfg = load_runtime_config("xarm6", config_path=good_yaml)
    if dotted == "gripper.real_command":
        assert cfg.gripper is not None and cfg.gripper.real_command is False
        assert real_gripper_error(cfg, task_label="pick-place") is not None


def test_optional_boolean_and_direct_model_constructors_reject_non_bool() -> None:
    from dataclasses import replace

    from ufactory.config.safety_policy import SafetyPolicy

    cfg = load_runtime_config("xarm6")
    assert cfg.gripper is not None
    assert (
        load_runtime_config("xarm6", overrides={"simulation.use_gjk_collision": None}).simulation.use_gjk_collision
        is None
    )
    assert (
        load_runtime_config("xarm6", overrides={"simulation.use_gjk_collision": True}).simulation.use_gjk_collision
        is True
    )
    for bad in ("false", "true", 0, 1):
        with pytest.raises(ConfigError, match=r"simulation\.use_gjk_collision"):
            load_runtime_config("xarm6", overrides={"simulation.use_gjk_collision": bad})

    with pytest.raises(ValueError, match=r"gripper\.real_command must be a boolean"):
        replace(cfg.gripper, real_command="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"simulation\.show_viewer must be a boolean"):
        replace(cfg.simulation, show_viewer=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"simulation\.use_gjk_collision must be a boolean or None"):
        replace(cfg.simulation, use_gjk_collision="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"safety\.require_collision must be a boolean"):
        SafetyPolicy(require_collision="false")  # type: ignore[arg-type]


def test_load_arm_dynamics_spec_propagates_errors_and_handles_missing_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import ufactory.config.loader as loader_mod
    from ufactory.config import AssetLayoutError, load_arm_dynamics_spec

    for robot in ROBOTS:
        loaded = load_arm_dynamics_spec(robot)
        assert loaded is not None
        profile_name, spec = loaded
        assert profile_name == "compensated"
        assert len(spec.kt_output_nm_per_a) == load_runtime_config(robot).robot.dof

    with pytest.raises(KeyError):
        load_arm_dynamics_spec("nonexistent_robot")

    def _clear_caches() -> None:
        loader_mod._load_default_arm_dynamics_spec.cache_clear()
        loader_mod._load_arm_control_defaults_cached.cache_clear()

    # 1. Missing robot YAML returns None on both explicit and default locator paths.
    empty_root = tmp_path / "empty_locator"
    (empty_root / "assets" / "configs" / "runtime" / "robots").mkdir(parents=True)
    empty_locator = RepositoryAssetLocator(root=empty_root)
    assert load_arm_dynamics_spec("xarm6", asset_locator=empty_locator) is None

    # 2. Valid robot YAML without arm.dynamics returns None.
    no_dyn_root = tmp_path / "no_dyn_locator"
    no_dyn_yaml = no_dyn_root / "assets" / "configs" / "runtime" / "robots" / "xarm6_1305.yaml"
    no_dyn_yaml.parent.mkdir(parents=True)
    no_dyn_yaml.write_text(
        "format_version: 1\n"
        "robot:\n"
        "  dof: 6\n"
        "arm:\n"
        "  default_qpos_rad: [0, 0, 0, 0, 0, 0]\n"
        "  kp: [1, 1, 1, 1, 1, 1]\n"
        "  kv: [1, 1, 1, 1, 1, 1]\n"
        "  force_lower_nm: [-1, -1, -1, -1, -1, -1]\n"
        "  force_upper_nm: [1, 1, 1, 1, 1, 1]\n"
        "  effort_limits_nm: [1, 1, 1, 1, 1, 1]\n",
        encoding="utf-8",
    )
    assert load_arm_dynamics_spec("xarm6", asset_locator=RepositoryAssetLocator(root=no_dyn_root)) is None

    # 3. Corrupted YAML and invalid dynamics parameters raise ConfigError on both paths.
    corrupt_root = tmp_path / "corrupt_locator"
    corrupt_yaml = corrupt_root / "assets" / "configs" / "runtime" / "robots" / "xarm6_1305.yaml"
    corrupt_yaml.parent.mkdir(parents=True)
    corrupt_yaml.write_text("format_version: 1\narm: [unclosed\n", encoding="utf-8")
    corrupt_locator = RepositoryAssetLocator(root=corrupt_root)
    with pytest.raises(ConfigError, match="failed to read configuration"):
        load_arm_dynamics_spec("xarm6", asset_locator=corrupt_locator)

    invalid_root = tmp_path / "invalid_locator"
    invalid_yaml = invalid_root / "assets" / "configs" / "runtime" / "robots" / "xarm6_1305.yaml"
    invalid_yaml.parent.mkdir(parents=True)
    invalid_yaml.write_text(
        "format_version: 1\n"
        "robot:\n"
        "  dof: 6\n"
        "arm:\n"
        "  default_qpos_rad: [0, 0, 0, 0, 0, 0]\n"
        "  kp: [1, 1, 1, 1, 1, 1]\n"
        "  kv: [1, 1, 1, 1, 1, 1]\n"
        "  force_lower_nm: [-1, -1, -1, -1, -1, -1]\n"
        "  force_upper_nm: [1, 1, 1, 1, 1, 1]\n"
        "  effort_limits_nm: [1, 1, 1, 1, 1, 1]\n"
        "  dynamics:\n"
        "    kt_output_nm_per_a: [0, 1, 1, 1, 1, 1]\n",
        encoding="utf-8",
    )
    invalid_locator = RepositoryAssetLocator(root=invalid_root)
    with pytest.raises(ConfigError, match="kt_output_nm_per_a"):
        load_arm_dynamics_spec("xarm6", asset_locator=invalid_locator)

    try:
        for locator_override, expected_exc, match in (
            (empty_locator, None, ""),
            (corrupt_locator, ConfigError, "failed to read configuration"),
            (invalid_locator, ConfigError, "kt_output_nm_per_a"),
        ):
            _clear_caches()
            monkeypatch.setattr(loader_mod, "discover_asset_locator", lambda loc=locator_override: loc)
            if expected_exc is None:
                assert load_arm_dynamics_spec("xarm6") is None
            else:
                with pytest.raises(expected_exc, match=match):
                    load_arm_dynamics_spec("xarm6")

        _clear_caches()

        def _missing_locator() -> Any:
            raise AssetLayoutError("no asset locator")

        monkeypatch.setattr(loader_mod, "discover_asset_locator", _missing_locator)
        with pytest.raises(AssetLayoutError, match="no asset locator"):
            load_arm_dynamics_spec("xarm6")
    finally:
        _clear_caches()

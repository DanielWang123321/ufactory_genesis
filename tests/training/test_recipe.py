"""Strict RL recipe and runtime-binding tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ufactory.config import load_runtime_config
from ufactory.training import (
    PICK_PLACE_RL_NOSLIP_ITERATIONS,
    ArtifactError,
    build_pick_place_task_configs,
    build_train_config,
    load_pick_place_rl_runtime_config,
    load_training_recipe,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRASP_RECIPE = PROJECT_ROOT / "examples" / "rl" / "pick_place" / "recipe.yaml"


def test_pick_place_binds_the_resolved_runtime_hash() -> None:
    pytest.importorskip("trimesh")
    grasp_env, _reward, _robot = build_pick_place_task_configs("xarm6", recipe_path=GRASP_RECIPE)

    rl_config = load_pick_place_rl_runtime_config("xarm6")
    assert grasp_env["runtime_config_sha256"] == rl_config.sha256
    assert grasp_env["noslip_iterations"] == rl_config.simulation.noslip_iterations == PICK_PLACE_RL_NOSLIP_ITERATIONS
    assert rl_config.sha256 == load_runtime_config("xarm6", task="pick_place").sha256
    assert grasp_env["num_obs"] == 70
    assert grasp_env["num_actions"] == 4
    assert grasp_env["spawn_xy_lower"] == pytest.approx([0.30, -0.20])
    assert grasp_env["spawn_xy_upper"] == pytest.approx([0.50, 0.20])
    assert grasp_env["workspace_lower"] == pytest.approx([0.10, -0.35, -0.02])
    assert grasp_env["workspace_upper"] == pytest.approx([0.65, 0.35, 0.55])


def test_pick_place_rl_rejects_non_xarm6_robots() -> None:
    with pytest.raises(ValueError, match="only xArm6"):
        build_pick_place_task_configs("lite6", recipe_path=GRASP_RECIPE)


@pytest.mark.parametrize(
    "overlay",
    [
        {"arm": {"kp": [1] * 6}},
        {"robot": {"urdf": "xarm6_1305.urdf"}},
        {"task": {"parameters": {"default_ee_position_m": [0.3, 0.0, 0.25]}}},
        {"task": {"parameters": {"object_size_m": [0.04] * 3}}},
        {"task": {"parameters": {"fixed_object_position_m": [0.3, 0.1, 0.015]}}},
        {"task": {"parameters": {"episode_length_s": 12}}},
        {"simulation": {"noslip_iterations": 5}},
        {"simulation": {"g2": {"position_mm": 10}}},
    ],
)
def test_pick_place_rejects_unused_runtime_overrides(tmp_path, overlay) -> None:
    path = tmp_path / "runtime.yaml"
    path.write_text(_yaml({"schema_version": 1, **overlay}))
    with pytest.raises(ValueError, match="unsupported pick-place RL runtime override"):
        load_pick_place_rl_runtime_config("xarm6", config_path=path)


@pytest.mark.parametrize(
    "field,value", [("randomize_target", True), ("fixed_demo_layout", False), ("base_pos", [1, 0, 0])]
)
def test_pick_place_rejects_unused_recipe_fields(tmp_path, field, value) -> None:
    recipe = load_training_recipe(GRASP_RECIPE)
    recipe["environment"][field] = value
    path = tmp_path / "recipe.yaml"
    path.write_text(_yaml(recipe))
    with pytest.raises(ValueError, match="unsupported pick-place RL environment fields"):
        build_pick_place_task_configs("xarm6", recipe_path=path)


def test_pick_place_supported_overrides_reach_the_environment(tmp_path) -> None:
    pytest.importorskip("trimesh")
    path = tmp_path / "runtime.yaml"
    path.write_text(
        _yaml(
            {
                "schema_version": 1,
                "task": {"parameters": {"object_mass_kg": 0.02, "workspace_upper_m": [0.6, 0.35, 0.55]}},
                "gripper": {"damping": 0.2, "frictionloss": 0.1},
                "simulation": {"g2": {"speed_percent": 90, "force_percent": 80}},
            }
        )
    )
    env, _, robot = build_pick_place_task_configs("xarm6", recipe_path=GRASP_RECIPE, runtime_config_path=path)
    assert env["obj_mass_kg"] == 0.02
    assert env["workspace_upper"] == [0.6, 0.35, 0.55]
    assert env["g2"] == {"speed_percent": 90, "force_percent": 80}
    assert robot == {"gripper_damping": 0.2, "gripper_frictionloss": 0.1}
    assert not {"table_height", "obj_size", "obj_spawn_lower", "fixed_obj_pos", "default_ee_pos"} & env.keys()


def test_pick_place_optional_contact_force_sensor_config(tmp_path) -> None:
    pytest.importorskip("trimesh")
    from ufactory.training.pick_place_config import validate_pick_place_contact_force_sensor_config

    recipe = load_training_recipe(GRASP_RECIPE)

    # Default / empty dict is omitted cleanly.
    recipe["environment"]["contact_force_sensor"] = {}
    empty_path = tmp_path / "empty_sensor.yaml"
    empty_path.write_text(_yaml(recipe), encoding="utf-8")
    env_empty, _, _ = build_pick_place_task_configs("xarm6", recipe_path=empty_path)
    assert "contact_force_sensor" not in env_empty

    # Non-empty valid mapping is preserved and normalized.
    recipe["environment"]["contact_force_sensor"] = {"delay": 0.02, "noise": 0.05}
    noisy_path = tmp_path / "noisy_sensor.yaml"
    noisy_path.write_text(_yaml(recipe), encoding="utf-8")
    env_noisy, _, _ = build_pick_place_task_configs("xarm6", recipe_path=noisy_path)
    assert env_noisy["contact_force_sensor"] == {"delay": 0.02, "noise": 0.05}

    # Signed scalar/3-vector bias, 3-vectors for imperfections, and jitter <= delay <= ctrl_dt are accepted.
    recipe["environment"]["contact_force_sensor"] = {
        "delay": 0.02,
        "jitter": 0.02,
        "bias": [-0.1, 0.0, 0.2],
        "noise": [0.01, 0.02, 0.03],
        "random_walk": 0.005,
        "resolution": [0.001, 0.001, 0.002],
    }
    full_path = tmp_path / "full_sensor.yaml"
    full_path.write_text(_yaml(recipe), encoding="utf-8")
    env_full, _, _ = build_pick_place_task_configs("xarm6", recipe_path=full_path)
    assert env_full["contact_force_sensor"] == {
        "delay": 0.02,
        "jitter": 0.02,
        "bias": [-0.1, 0.0, 0.2],
        "noise": [0.01, 0.02, 0.03],
        "random_walk": 0.005,
        "resolution": [0.001, 0.001, 0.002],
    }
    assert validate_pick_place_contact_force_sensor_config({"bias": -0.2}) == {"bias": -0.2}

    # Non-mapping is rejected.
    recipe["environment"]["contact_force_sensor"] = "invalid"
    bad_path = tmp_path / "bad_sensor.yaml"
    bad_path.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="contact_force_sensor must be a mapping"):
        build_pick_place_task_configs("xarm6", recipe_path=bad_path)


@pytest.mark.parametrize(
    "opts,expected_field",
    [
        ({"history_length": 2}, "history_length"),
        ({"max_force": 0.03}, "max_force"),
        ({"min_force": 0.4}, "min_force"),
        ({"filter_link_idx": []}, "filter_link_idx"),
        ({"noise": -0.05}, "noise"),
        ({"random_walk": -0.01}, "random_walk"),
        ({"resolution": -0.01}, "resolution"),
        ({"delay": -0.02}, "delay"),
        ({"jitter": -0.01}, "jitter"),
        ({"noise": [0.1, -0.1, 0.1]}, "noise"),
        ({"noise": [0.1, 0.2]}, "noise"),
        ({"bias": [0.1, 0.2, 0.3, 0.4]}, "bias"),
        ({"delay": True}, "delay"),
        ({"bias": False}, "bias"),
        ({"noise": [0.1, True, 0.2]}, "noise"),
        ({"delay": 0.0, "jitter": 0.01}, "jitter"),
        ({"delay": 0.04, "jitter": 0.03}, "jitter"),
    ],
)
def test_pick_place_rejects_invalid_contact_force_sensor_options(tmp_path, opts, expected_field) -> None:
    pytest.importorskip("trimesh")
    recipe = load_training_recipe(GRASP_RECIPE)
    recipe["environment"]["contact_force_sensor"] = opts
    path = tmp_path / "invalid_sensor.yaml"
    path.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match=expected_field):
        build_pick_place_task_configs("xarm6", recipe_path=path)


@pytest.mark.parametrize(
    "opts,expected_field",
    [
        ({"delay": float("nan")}, "delay"),
        ({"noise": float("inf")}, "noise"),
        ({"bias": [0.0, float("-inf"), 0.0]}, "bias"),
    ],
)
def test_pick_place_sensor_validator_rejects_non_finite_values(opts, expected_field) -> None:
    from ufactory.training.pick_place_config import validate_pick_place_contact_force_sensor_config

    with pytest.raises(ValueError, match=expected_field):
        validate_pick_place_contact_force_sensor_config(opts, ctrl_dt=0.02)


def test_command_line_train_settings_override_recipe() -> None:
    train = build_train_config(GRASP_RECIPE, experiment_name="override", max_iterations=3)
    assert train["runner"]["experiment_name"] == "override"
    assert train["runner"]["max_iterations"] == 3
    assert train["algorithm"]["gamma"] == pytest.approx(0.995)


def test_recipe_rejects_unknown_top_level_and_runtime_owned_fields(tmp_path: Path) -> None:
    recipe = load_training_recipe(GRASP_RECIPE)
    recipe["unknown"] = {}
    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ArtifactError, match="fields must be exactly"):
        load_training_recipe(unknown)

    recipe.pop("unknown")
    recipe["environment"]["object_mass_kg"] = 0.1
    physical = tmp_path / "physical.yaml"
    physical.write_text(_yaml(recipe), encoding="utf-8")
    with pytest.raises(ArtifactError, match="ResolvedRuntimeConfig"):
        load_training_recipe(physical)


def test_recipe_rejects_non_finite_values(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(
        "schema_version: 1\nenvironment: {num_envs: 1}\nreward: {keypoints: .nan}\ntrain: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="must be finite"):
        load_training_recipe(invalid)


def test_reach_configuration_resolves_without_torch() -> None:
    code = """
import importlib.abc, sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch deliberately unavailable")
sys.meta_path.insert(0, BlockTorch())
from ufactory.training import build_reach_task_configs, build_train_config
env, _, _ = build_reach_task_configs("xarm6", recipe_path="examples/rl/reach/recipe.yaml")
assert env["num_obs"] == 24
build_train_config("examples/rl/reach/recipe.yaml", experiment_name="test", max_iterations=1)
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def _yaml(value: object) -> str:
    import yaml

    return yaml.safe_dump(value, sort_keys=False)


_PICK_PLACE_EXAMPLE = PROJECT_ROOT / "examples" / "rl" / "pick_place"


@pytest.mark.parametrize(
    ("key_path", "expected"),
    (
        (("environment", "env_version"), 5),
        (("environment", "control"), "cartesian_and_g2_gap_increment"),
        (("environment", "num_envs"), 2048),
        (("environment", "num_obs"), 70),
        (("environment", "num_actions"), 4),
        (("environment", "action_scale"), 0.005),
        (("environment", "gap_action_scale"), 0.003),
        (("environment", "pre_grasp_gap_m"), 0.050),
        (("environment", "close_floor_gap_m"), 0.012),
        (("environment", "place_success_dist_m"), 0.020),
        (("environment", "success_hold_steps"), 10),
        (("reward", "approach_potential"), 8.0),
        (("reward", "grasp_potential"), 4.0),
        (("reward", "lift_drive_potential"), 1.2),
        (("reward", "place_potential"), 9.0),
        (("reward", "release_potential"), 8.0),
        (("reward", "hold_potential"), 8.0),
        (("reward", "pre_lift_stall_penalty"), 0.04),
        (("reward", "lift_potential"), 40.0),
        (("reward", "transit_potential"), 8.0),
        (("reward", "success"), 40.0),
        (("train", "algorithm", "class_name"), "PPO"),
        (("train", "algorithm", "learning_rate"), 3e-4),
        (("train", "actor", "class_name"), "MLPModel"),
        (("train", "actor", "distribution_cfg", "std_range"), [0.16, 0.65]),
        (("train", "critic", "class_name"), "MLPModel"),
        (("train", "runner", "max_iterations"), 2000),
        (("train", "runner", "early_stop_evaluations"), 2),
        (("train", "num_steps_per_env"), 32),
    ),
)
def test_canonical_recipe_contract(key_path: tuple[str, ...], expected: object) -> None:
    value = load_training_recipe(GRASP_RECIPE)
    for key in key_path:
        value = value[key]
    assert value == expected


def test_public_rl_tree_contains_only_pure_ppo_files() -> None:
    assert sorted(path.name for path in _PICK_PLACE_EXAMPLE.glob("*.yaml")) == ["recipe.yaml"]
    assert not (_PICK_PLACE_EXAMPLE / "pretrained").exists()
    assert not (_PICK_PLACE_EXAMPLE / "scenarios").exists()
    assert not (_PICK_PLACE_EXAMPLE / "random_start").exists()
    assert not any(_PICK_PLACE_EXAMPLE.rglob("*.sh"))


def test_public_entries_are_module_only_and_never_use_unsafe_rsl_loading() -> None:
    combined = "\n".join(path.read_text(encoding="utf-8") for path in _PICK_PLACE_EXAMPLE.glob("*.py"))
    assert "sys.path" not in combined
    assert "weights_only=False" not in combined
    assert ".load(str(" not in combined
    assert 'ROOT / "outputs" / "rl" / "pick_place"' in combined


def test_training_provenance_hashes_existing_shared_policy_files() -> None:
    import re

    source = (_PICK_PLACE_EXAMPLE / "train.py").read_text(encoding="utf-8")
    for relative_path in (
        "ufactory/simulation/__init__.py",
        "ufactory/simulation/compat.py",
        "ufactory/simulation/contact_sensors.py",
        "ufactory/simulation/g2_adapter.py",
        "ufactory/simulation/g2_controller.py",
        "ufactory/simulation/g2_model.py",
        "ufactory/simulation/joint_servo.py",
        "ufactory/simulation/physics.py",
        "ufactory/control/dynamics_chain.py",
        "ufactory/training/logic/__init__.py",
        "ufactory/training/artifacts.py",
        "ufactory/training/runner.py",
        "ufactory/training/runtime.py",
        "ufactory/training/tasks.py",
    ):
        assert f'repo_root / "{relative_path}"' in source
    paths = re.findall(r'repo_root / "([^"]+)"', source)
    assert paths and not [path for path in paths if not (PROJECT_ROOT / path).is_file()]


def test_no_legacy_checkpoint_or_random_start_contract_is_published() -> None:
    for readme in (_PICK_PLACE_EXAMPLE / "README.md", _PICK_PLACE_EXAMPLE / "README_zh.md"):
        text = readme.read_text(encoding="utf-8")
        assert "model_199" not in text
        assert "model_299_g2stable" not in text
        assert "Genesis World 1.3.1" not in text
        assert "random_start/" not in text

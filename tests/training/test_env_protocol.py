"""CPU-only unit tests for framework-agnostic RL protocol, manifest compatibility, and SB3 config resolution."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import pytest

from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.training import (
    ArtifactError,
    BatchedEnvProtocol,
    build_pick_place_task_configs,
    build_sb3_train_config,
    build_train_config,
    detect_checkpoint_framework,
    env_action_bounds,
    load_checkpoint_manifest,
    load_training_config,
    load_training_recipe,
    normalize_framework_name,
    validate_batched_env,
    validate_checkpoint_artifacts,
    wrap_vec_env,
    write_checkpoint_manifest,
    write_training_config,
)
from ufactory.training.env_protocol import resolve_action_bounds

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REACH_RECIPE = PROJECT_ROOT / "examples" / "rl" / "reach" / "recipe.yaml"
PICK_PLACE_RECIPE = PROJECT_ROOT / "examples" / "rl" / "pick_place" / "recipe.yaml"


class _DummyEnv:
    def __init__(self) -> None:
        self.num_envs = 4
        self.num_obs = 8
        self.num_actions = 3
        self.max_episode_length = 20
        self.episode_length_buf = [0, 0, 0, 0]
        self.device = "cpu"
        self.cfg = {"num_envs": 4}

    def get_observations(self) -> Any:
        return [[0.0] * self.num_obs for _ in range(self.num_envs)]

    def reset(self) -> tuple[Any, dict[str, Any]]:
        return self.get_observations(), {}

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        _ = actions
        return self.get_observations(), [0.0] * self.num_envs, [False] * self.num_envs, [False] * self.num_envs, {}


def test_protocol_validation_and_framework_normalization() -> None:
    env = _DummyEnv()
    assert isinstance(env, BatchedEnvProtocol)
    validate_batched_env(env)

    assert normalize_framework_name("rsl_rl") == "rsl_rl"
    assert normalize_framework_name(" SB3 ") == "sb3"
    with pytest.raises(ValueError, match="unsupported RL framework"):
        normalize_framework_name("rl_games")

    delattr(env, "cfg")
    with pytest.raises(TypeError, match="missing required attribute 'cfg'"):
        validate_batched_env(env)

    bad = _DummyEnv()
    bad.num_envs = True  # type: ignore[assignment]
    with pytest.raises(ValueError, match="num_envs must be a positive integer"):
        validate_batched_env(bad)


def test_action_bounds_precedence_and_validation() -> None:
    env = _DummyEnv()
    assert env_action_bounds(env) == ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))

    env.action_clip = 0.5  # type: ignore[attr-defined]
    assert env_action_bounds(env) == ((-0.5, -0.5, -0.5), (0.5, 0.5, 0.5))

    env.action_bounds = ([-1.0, -2.0, -3.0], [1.0, 2.0, 3.0])  # type: ignore[attr-defined]
    assert env_action_bounds(env) == ((-1.0, -2.0, -3.0), (1.0, 2.0, 3.0))

    with pytest.raises(ValueError, match="strictly less"):
        resolve_action_bounds(([1.0, 0.0, 0.0], [1.0, 1.0, 1.0]), num_actions=3)
    with pytest.raises(ValueError, match="length 2 does not match num_actions=3"):
        resolve_action_bounds(([-1.0, -1.0], [1.0, 1.0]), num_actions=3)
    with pytest.raises(ValueError, match="must be finite"):
        resolve_action_bounds((-float("inf"), 1.0), num_actions=3)


def test_wrap_vec_env_rejects_unknown_framework_and_missing_optional_package(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _DummyEnv()
    with pytest.raises(ValueError, match="unsupported RL framework"):
        wrap_vec_env(env, "unknown")

    real_import = builtins.__import__

    def _block_sb3(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith(("ufactory.training.sb3", "stable_baselines3", "gymnasium")):
            raise ModuleNotFoundError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_sb3)
    with pytest.raises(ModuleNotFoundError):
        wrap_vec_env(env, "sb3")


def test_checkpoint_manifest_legacy_compat_and_sb3_vec_normalize_verification(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.yaml"
    write_training_config(
        cfg_path,
        task="reach",
        robot_key="xarm6_1305",
        env={"task_name": "reach", "env_version": 3, "num_obs": 24, "num_actions": 6, "success_distance_m": 0.005},
        reward={},
        robot={"joint_names": [f"joint{i}" for i in range(1, 7)]},
        train={"seed": 7},
    )
    training_cfg = load_training_config(cfg_path)

    rsl_ckpt = tmp_path / "model_0.pt"
    rsl_ckpt.write_bytes(b"rsl weights")
    rsl_manifest_path = write_checkpoint_manifest(
        rsl_ckpt,
        training_config=training_cfg,
        executor_action_contract="normalized_joint_position_delta",
    )
    rsl_raw = json.loads(rsl_manifest_path.read_text(encoding="utf-8"))
    assert "framework" not in rsl_raw
    assert load_checkpoint_manifest(rsl_manifest_path).framework == "rsl_rl"
    assert detect_checkpoint_framework(rsl_ckpt, cfg_path) == "rsl_rl"

    sb3_ckpt = tmp_path / "model_0.zip"
    sb3_ckpt.write_bytes(b"sb3 zip archive")
    vec_norm = tmp_path / "model_0.vec_normalize.json"
    vec_norm.write_text('{"schema_version": 1}', encoding="utf-8")
    sb3_manifest_path = write_checkpoint_manifest(
        sb3_ckpt,
        training_config=training_cfg,
        executor_action_contract="normalized_joint_position_delta",
        framework="sb3",
        algorithm="PPO",
        vec_normalize_path=vec_norm,
    )
    sb3_manifest = load_checkpoint_manifest(sb3_manifest_path)
    assert sb3_manifest.framework == "sb3"
    assert sb3_manifest.algorithm == "PPO"
    assert sb3_manifest.vec_normalize_file == vec_norm.name
    assert detect_checkpoint_framework(sb3_ckpt, cfg_path) == "sb3"

    validated_cfg, _ = validate_checkpoint_artifacts(sb3_ckpt, cfg_path, expected_framework="sb3")
    assert validated_cfg["config_sha256"] == training_cfg["config_sha256"]

    with pytest.raises(ArtifactError, match="framework"):
        validate_checkpoint_artifacts(sb3_ckpt, cfg_path, expected_framework="rsl_rl")

    vec_norm.write_text('{"schema_version": 2}', encoding="utf-8")
    with pytest.raises(ArtifactError, match="vec_normalize hash"):
        validate_checkpoint_artifacts(sb3_ckpt, cfg_path, expected_framework="sb3")

    vec_norm.unlink()
    with pytest.raises(ArtifactError, match="vec_normalize file"):
        validate_checkpoint_artifacts(sb3_ckpt, cfg_path, expected_framework="sb3")


def test_build_sb3_train_config_for_reach_and_pick_place(tmp_path: Path) -> None:
    reach_sb3 = build_sb3_train_config(
        REACH_RECIPE,
        experiment_name="reach-sb3",
        max_iterations=3,
        num_envs=7,
        seed=11,
    )
    assert reach_sb3["framework"] == "sb3"
    assert reach_sb3["algorithm"] == "PPO"
    assert reach_sb3["seed"] == 11
    assert reach_sb3["n_steps"] == 24
    assert (7 * reach_sb3["n_steps"]) % reach_sb3["batch_size"] == 0
    assert reach_sb3["total_timesteps"] == 3 * 7 * 24
    assert reach_sb3["vec_normalize"]["norm_obs"] is True
    assert reach_sb3["ppo"]["target_kl"] is None

    pp_sb3 = build_sb3_train_config(
        PICK_PLACE_RECIPE,
        experiment_name="pp-sb3",
        max_iterations=2,
        num_envs=4,
    )
    assert pp_sb3["n_steps"] == 32
    assert pp_sb3["ppo"]["gamma"] == pytest.approx(0.995)
    assert pp_sb3["vec_normalize"]["norm_obs"] is False
    assert (4 * pp_sb3["n_steps"]) % pp_sb3["batch_size"] == 0

    recipe = load_training_recipe(PICK_PLACE_RECIPE)
    recipe["train"]["sb3"] = {"ppo": {"gamma": 0.99}}
    bad_recipe = tmp_path / "bad_recipe.yaml"
    import yaml

    bad_recipe.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="SB3 PPO gamma"):
        build_pick_place_task_configs("xarm6", recipe_path=bad_recipe)

    rsl_cfg = build_train_config(bad_recipe, experiment_name="x", max_iterations=1)
    assert "sb3" not in rsl_cfg
    assert rsl_cfg["runner"]["max_iterations"] == 1
    assert G2_PHYSICS_PROFILE  # imported cleanly without heavy deps

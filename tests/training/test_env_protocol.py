"""CPU-only unit tests for framework-agnostic RL protocol, manifest compatibility, and SB3 config resolution."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from ufactory.training import (
    ArtifactError,
    BatchedEnvProtocol,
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


def _write_synthetic_recipe(
    path: Path,
    *,
    num_steps_per_env: int = 24,
    gamma: float = 0.99,
    hidden_dims: list[int] | None = None,
    obs_normalization: bool = True,
    sb3: dict[str, Any] | None = None,
) -> Path:
    dims = [256, 256, 128] if hidden_dims is None else hidden_dims
    train: dict[str, Any] = {
        "algorithm": {
            "class_name": "PPO",
            "gamma": gamma,
            "lam": 0.95,
            "clip_param": 0.2,
            "entropy_coef": 0.001,
            "value_loss_coef": 1.0,
            "max_grad_norm": 1.0,
            "learning_rate": 3e-4,
            "num_mini_batches": 4,
            "num_learning_epochs": 5,
            "schedule": "fixed",
            "desired_kl": 0.01,
        },
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": dims,
            "activation": "elu",
            "obs_normalization": obs_normalization,
        },
        "critic": {
            "class_name": "MLPModel",
            "hidden_dims": dims,
            "activation": "elu",
            "obs_normalization": obs_normalization,
        },
        "runner": {"experiment_name": "synthetic", "max_iterations": 10, "early_stop_evaluations": 2},
        "num_steps_per_env": num_steps_per_env,
        "save_interval": 25,
        "seed": 7,
    }
    if sb3 is not None:
        train["sb3"] = sb3
    payload = {
        "schema_version": 1,
        "environment": {"num_envs": 4},
        "reward": {"progress": 1.0},
        "train": train,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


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


def test_build_sb3_train_config_ppo_and_rsl_strip(tmp_path: Path) -> None:
    ppo_recipe = _write_synthetic_recipe(
        tmp_path / "ppo_recipe.yaml",
        num_steps_per_env=24,
        gamma=0.99,
        hidden_dims=[256, 256, 128],
        obs_normalization=True,
    )
    resolved_ppo = build_sb3_train_config(
        ppo_recipe,
        experiment_name="demo-sb3",
        max_iterations=3,
        num_envs=7,
        seed=11,
    )
    assert resolved_ppo["framework"] == "sb3"
    assert resolved_ppo["algorithm"] == "PPO"
    assert resolved_ppo["seed"] == 11
    assert resolved_ppo["n_steps"] == 24
    assert (7 * resolved_ppo["n_steps"]) % resolved_ppo["batch_size"] == 0
    assert resolved_ppo["total_timesteps"] == 3 * 7 * 24
    assert resolved_ppo["vec_normalize"]["norm_obs"] is True
    assert resolved_ppo["ppo"]["target_kl"] is None

    pp_like = _write_synthetic_recipe(
        tmp_path / "pp_like.yaml",
        num_steps_per_env=32,
        gamma=0.995,
        hidden_dims=[256, 256],
        obs_normalization=False,
        sb3={"ppo": {"gamma": 0.99}},
    )
    resolved_pp = build_sb3_train_config(
        pp_like,
        experiment_name="pp-sb3",
        max_iterations=2,
        num_envs=4,
    )
    assert resolved_pp["n_steps"] == 32
    assert resolved_pp["ppo"]["gamma"] == pytest.approx(0.99)
    assert resolved_pp["vec_normalize"]["norm_obs"] is False
    assert (4 * resolved_pp["n_steps"]) % resolved_pp["batch_size"] == 0

    rsl_cfg = build_train_config(pp_like, experiment_name="x", max_iterations=1)
    assert "sb3" not in rsl_cfg
    assert rsl_cfg["runner"]["max_iterations"] == 1


def test_build_sb3_train_config_sac_resolution_and_fail_closed_validation(tmp_path: Path) -> None:
    base_path = _write_synthetic_recipe(tmp_path / "base.yaml")
    base = load_training_recipe(base_path)

    def write_recipe(name: str, sb3_cfg: object) -> Path:
        copy = json.loads(json.dumps(base))
        copy["train"]["sb3"] = sb3_cfg
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(copy, sort_keys=False), encoding="utf-8")
        return path

    # SAC defaults + case/whitespace normalization; batch_size is independent of num_envs * n_steps (7 * 24 = 168).
    sac_default_path = write_recipe("sac_default", {"algorithm": " sac "})
    sac_cfg = build_sb3_train_config(
        sac_default_path,
        experiment_name="reach-sac",
        max_iterations=3,
        num_envs=7,
        seed=19,
    )
    assert sac_cfg["framework"] == "sb3"
    assert sac_cfg["algorithm"] == "SAC"
    assert sac_cfg["seed"] == 19
    assert sac_cfg["n_steps"] == 24
    assert sac_cfg["batch_size"] == 256
    assert sac_cfg["total_timesteps"] == 3 * 7 * 24
    assert "ppo" not in sac_cfg
    assert sac_cfg["policy_kwargs"] == {
        "activation": "elu",
        "net_arch": {"pi": [256, 256, 128], "qf": [256, 256, 128]},
        "log_std_init": pytest.approx(-3.0),
        "n_critics": 2,
    }
    assert sac_cfg["sac"] == {
        "learning_rate": pytest.approx(3e-4),
        "buffer_size": 1_000_000,
        "learning_starts": 100,
        "batch_size": 256,
        "tau": pytest.approx(0.005),
        "gamma": pytest.approx(0.99),
        "train_freq": 1,
        "gradient_steps": 1,
        "ent_coef": "auto",
        "target_update_interval": 1,
        "target_entropy": "auto",
        "use_sde": False,
        "sde_sample_freq": -1,
        "use_sde_at_warmup": False,
    }

    # Custom SAC overrides
    sac_custom_path = write_recipe(
        "sac_custom",
        {
            "algorithm": "SAC",
            "sac": {
                "buffer_size": 4096,
                "learning_starts": 16,
                "batch_size": 32,
                "train_freq": [4, "STEP"],
                "ent_coef": "auto_0.2",
                "target_entropy": -6.0,
                "n_critics": 3,
                "net_arch": [128, 128],
            },
        },
    )
    custom_cfg = build_sb3_train_config(
        sac_custom_path,
        experiment_name="reach-sac-custom",
        max_iterations=2,
        num_envs=4,
    )
    assert custom_cfg["sac"]["train_freq"] == [4, "step"]
    assert custom_cfg["sac"]["ent_coef"] == "auto_0.2"
    assert custom_cfg["sac"]["target_entropy"] == pytest.approx(-6.0)
    assert custom_cfg["policy_kwargs"]["n_critics"] == 3
    assert custom_cfg["policy_kwargs"]["net_arch"] == [128, 128]

    # Episodic train_freq allowed for num_envs=1, rejected for num_envs>1.
    ep_freq_path = write_recipe("sac_ep", {"algorithm": "SAC", "sac": {"train_freq": [1, "episode"]}})
    ep_cfg = build_sb3_train_config(ep_freq_path, experiment_name="ep", max_iterations=1, num_envs=1)
    assert ep_cfg["sac"]["train_freq"] == [1, "episode"]
    with pytest.raises(ValueError, match="num_envs == 1"):
        build_sb3_train_config(ep_freq_path, experiment_name="ep", max_iterations=1, num_envs=2)

    # Unsupported / unimplemented algorithms fail closed.
    for bad_algo in ("TD3", "A2C", "DDPG", "DQN", " "):
        bad_path = write_recipe(f"algo_{bad_algo.strip() or 'blank'}", {"algorithm": bad_algo})
        with pytest.raises(ValueError, match="SB3 algorithm"):
            build_sb3_train_config(bad_path, experiment_name="x", max_iterations=1, num_envs=2)

    # Cross-algorithm, unknown, and invalid SAC fields fail closed.
    invalid_cases: list[tuple[dict[str, Any], str]] = [
        ({"unknown_field": 1}, "unsupported recipe train.sb3 fields"),
        ({"sac": {"buffer_size": 1000}}, "unsupported recipe train.sb3 fields for PPO"),
        ({"algorithm": "SAC", "ppo": {"clip_range": 0.2}}, "unsupported recipe train.sb3 fields for SAC"),
        ({"algorithm": "SAC", "sac": {"unknown_sac_key": 1}}, "unsupported recipe train.sb3.sac fields"),
        ({"ppo": {"unknown_ppo_key": 1}}, "unsupported recipe train.sb3.ppo fields"),
        ({"vec_normalize": {"unknown_norm": True}}, "unsupported recipe train.sb3.vec_normalize fields"),
        ({"algorithm": "SAC", "sac": {"net_arch": {"pi": [64], "vf": [64]}}}, "pi.*qf"),
        ({"algorithm": "SAC", "sac": {"ent_coef": "auto_bad"}}, "ent_coef"),
        ({"algorithm": "SAC", "sac": {"ent_coef": "auto_0"}}, "ent_coef"),
        ({"algorithm": "SAC", "sac": {"tau": 0.0}}, "tau"),
        ({"algorithm": "SAC", "sac": {"buffer_size": 0}}, "buffer_size"),
        ({"algorithm": "SAC", "sac": {"gradient_steps": -2}}, "gradient_steps"),
        ({"algorithm": "SAC", "sac": {"sde_sample_freq": 0}}, "sde_sample_freq"),
    ]
    for idx, (sb3_cfg, pattern) in enumerate(invalid_cases):
        bad_path = write_recipe(f"invalid_{idx}", sb3_cfg)
        with pytest.raises(ValueError, match=pattern):
            build_sb3_train_config(bad_path, experiment_name="x", max_iterations=1, num_envs=2)

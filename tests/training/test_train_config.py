"""Strict generic RL training config and train-config builder tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from ufactory.training import (
    build_sb3_train_config,
    build_train_config,
    load_train_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _minimal_train_config(
    *,
    num_envs: int = 8,
    gamma: float = 0.99,
    num_steps_per_env: int = 16,
    hidden_dims: list[int] | None = None,
    schedule: str = "fixed",
) -> dict[str, object]:
    dims = [128, 128] if hidden_dims is None else hidden_dims
    return {
        "format_version": 1,
        "environment": {"num_envs": num_envs},
        "reward": {"progress": 1.0},
        "train": {
            "algorithm": {
                "class_name": "PPO",
                "gamma": gamma,
                "learning_rate": 3e-4,
                "num_mini_batches": 4,
                "num_learning_epochs": 5,
                "schedule": schedule,
                "desired_kl": 0.01,
            },
            "actor": {
                "class_name": "MLPModel",
                "hidden_dims": dims,
                "activation": "elu",
                "obs_normalization": True,
            },
            "critic": {
                "class_name": "MLPModel",
                "hidden_dims": dims,
                "activation": "elu",
                "obs_normalization": True,
            },
            "runner": {"experiment_name": "demo", "max_iterations": 10, "early_stop_evaluations": 2},
            "num_steps_per_env": num_steps_per_env,
            "save_interval": 5,
            "seed": 3,
        },
    }


def _write_yaml(path: Path, value: object) -> Path:
    path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    return path


def test_command_line_train_settings_override_train_config(tmp_path: Path) -> None:
    config_path = _write_yaml(tmp_path / "train_config.yaml", _minimal_train_config(gamma=0.995))
    train = build_train_config(config_path, experiment_name="override", max_iterations=3)
    assert train["runner"]["experiment_name"] == "override"
    assert train["runner"]["max_iterations"] == 3
    assert train["algorithm"]["gamma"] == pytest.approx(0.995)


def test_train_config_rejects_unknown_top_level_and_robot_config_owned_fields(tmp_path: Path) -> None:
    config = _minimal_train_config()
    config["unknown"] = {}
    unknown = _write_yaml(tmp_path / "unknown.yaml", config)
    with pytest.raises(ValueError, match="fields must be exactly"):
        load_train_config(unknown)

    config.pop("unknown")
    env = config["environment"]
    assert isinstance(env, dict)
    env["object_mass_kg"] = 0.1
    physical = _write_yaml(tmp_path / "physical.yaml", config)
    with pytest.raises(ValueError, match="RobotConfig"):
        load_train_config(physical)


def test_train_config_rejects_non_finite_values(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(
        "format_version: 1\nenvironment: {num_envs: 1}\nreward: {keypoints: .nan}\ntrain: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="must be finite"):
        load_train_config(invalid)


def test_build_sb3_train_config_honors_seed_and_overrides(tmp_path: Path) -> None:
    config_path = _write_yaml(tmp_path / "train_config.yaml", _minimal_train_config(num_steps_per_env=24))
    cfg = build_sb3_train_config(
        config_path,
        experiment_name="sb3-demo",
        max_iterations=2,
        num_envs=4,
        seed=17,
    )
    assert cfg["framework"] == "sb3"
    assert cfg["algorithm"] == "PPO"
    assert cfg["seed"] == 17
    assert cfg["n_steps"] == 24
    assert cfg["total_timesteps"] == 2 * 4 * 24


def test_train_config_resolves_without_torch(tmp_path: Path) -> None:
    config_path = _write_yaml(tmp_path / "train_config.yaml", _minimal_train_config())
    code = f"""
import importlib.abc, sys
class BlockTorch(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("torch deliberately unavailable")
sys.meta_path.insert(0, BlockTorch())
from ufactory.training import build_sb3_train_config, build_train_config
import ufactory.training.train_config
build_train_config({str(config_path)!r}, experiment_name="test", max_iterations=1)
build_sb3_train_config({str(config_path)!r}, experiment_name="test", max_iterations=1, num_envs=4)
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr

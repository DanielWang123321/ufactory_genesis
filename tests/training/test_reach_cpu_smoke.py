"""End-to-end subprocess smoke test for running examples/rl/reach on CPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.integration

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_cpu(args: list[str], *, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    return subprocess.run(
        [sys.executable, *args],
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _write_smoke_configs(tmp_path: Path, *, sb3_override: dict | None = None, name: str = "smoke") -> tuple[Path, Path]:
    base_recipe = yaml.safe_load(
        (PROJECT_ROOT / "examples" / "rl" / "reach" / "recipe.yaml").read_text(encoding="utf-8")
    )
    recipe = yaml.safe_load(yaml.safe_dump(base_recipe, sort_keys=False))
    recipe["train"]["num_steps_per_env"] = 4
    recipe["train"]["save_interval"] = 1
    recipe["train"]["algorithm"]["num_learning_epochs"] = 1
    recipe["train"]["algorithm"]["num_mini_batches"] = 1
    recipe["train"]["actor"]["hidden_dims"] = [32, 32]
    recipe["train"]["critic"]["hidden_dims"] = [32, 32]
    if sb3_override is not None:
        recipe["train"]["sb3"] = sb3_override
    recipe_path = tmp_path / f"{name}_recipe.yaml"
    recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")

    runtime_path = tmp_path / f"{name}_runtime.yaml"
    runtime_path.write_text(
        yaml.safe_dump({"schema_version": 1, "task": {"parameters": {"episode_length_s": 0.16}}}, sort_keys=False),
        encoding="utf-8",
    )
    return recipe_path, runtime_path


def test_reach_cpu_train_resume_evaluate_and_gpu_fallback_rejection(tmp_path: Path) -> None:
    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")

    recipe_path, runtime_path = _write_smoke_configs(tmp_path, name="rsl")
    common = ["--recipe", str(recipe_path), "--runtime-config", str(runtime_path), "-B", "2"]

    train_dir = tmp_path / "train"
    train_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--robot",
            "xarm6",
            "--backend",
            "cpu",
            "--log-dir",
            str(train_dir),
            "--max-iterations",
            "2",
            "--seed",
            "7",
            *common,
        ]
    )
    assert train_res.returncode == 0, train_res.stdout[-3000:] + train_res.stderr[-3000:]

    status = json.loads((train_dir / "training_status.json").read_text(encoding="utf-8"))
    assert status["backend"] == "cpu"
    assert status["device"] == "cpu"
    assert status["stop_reason"] == "completed_iterations"
    assert (train_dir / "model_1.pt").is_file()
    assert (train_dir / "model_1.checkpoint_manifest.json").is_file()
    assert (train_dir / "artifacts.yaml").is_file()
    saved_config = yaml.safe_load((train_dir / "config.yaml").read_text(encoding="utf-8"))
    assert "backend" not in saved_config["env"]

    resume_dir = tmp_path / "resume"
    resume_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--resume",
            str(train_dir / "model_1.pt"),
            "--backend",
            "cpu",
            "--log-dir",
            str(resume_dir),
            "--max-iterations",
            "1",
            "--seed",
            "7",
            *common,
        ]
    )
    assert resume_res.returncode == 0, resume_res.stdout[-3000:] + resume_res.stderr[-3000:]
    assert (resume_dir / "model_2.pt").is_file()

    eval_json = tmp_path / "eval.json"
    eval_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.evaluate",
            "--checkpoint",
            str(resume_dir / "model_2.pt"),
            "--backend",
            "cpu",
            "--episodes",
            "2",
            "--seed",
            "17002",
            "--quiet-episodes",
            "--summary-json",
            str(eval_json),
            *common,
        ]
    )
    assert eval_res.returncode == 0, eval_res.stdout[-3000:] + eval_res.stderr[-3000:]
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_payload["backend"] == "cpu"
    assert eval_payload["device"] == "cpu"
    assert eval_payload["summary"]["episodes"] == 2

    fallback_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--robot",
            "xarm6",
            "--log-dir",
            str(tmp_path / "gpu_fail"),
            "--max-iterations",
            "1",
            "--seed",
            "7",
            *common,
        ]
    )
    assert fallback_res.returncode != 0
    combined = fallback_res.stdout + "\n" + fallback_res.stderr
    assert "use --backend cpu explicitly" in combined


def test_reach_sb3_cpu_train_resume_evaluate(tmp_path: Path) -> None:
    pytest.importorskip("genesis")
    pytest.importorskip("stable_baselines3")

    recipe_path, runtime_path = _write_smoke_configs(tmp_path, name="sb3_ppo")
    common = ["--recipe", str(recipe_path), "--runtime-config", str(runtime_path), "-B", "2"]

    train_dir = tmp_path / "sb3_train"
    train_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--robot",
            "xarm6",
            "--framework",
            "sb3",
            "--backend",
            "cpu",
            "--log-dir",
            str(train_dir),
            "--max-iterations",
            "2",
            "--seed",
            "7",
            *common,
        ]
    )
    assert train_res.returncode == 0, train_res.stdout[-3000:] + train_res.stderr[-3000:]
    status = json.loads((train_dir / "training_status.json").read_text(encoding="utf-8"))
    assert status["framework"] == "sb3"
    assert status["backend"] == "cpu"
    assert status["stop_reason"] == "completed_iterations"
    assert (train_dir / "model_1.zip").is_file()
    assert (train_dir / "model_1.vec_normalize.json").is_file()
    assert (train_dir / "model_1.checkpoint_manifest.json").is_file()
    assert (train_dir / "training_metrics.jsonl").is_file()
    assert (train_dir / "artifacts.yaml").is_file()

    resume_dir = tmp_path / "sb3_resume"
    resume_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--resume",
            str(train_dir / "model_1.zip"),
            "--backend",
            "cpu",
            "--log-dir",
            str(resume_dir),
            "--max-iterations",
            "1",
            "--seed",
            "7",
            *common,
        ]
    )
    assert resume_res.returncode == 0, resume_res.stdout[-3000:] + resume_res.stderr[-3000:]
    assert (resume_dir / "model_2.zip").is_file()
    assert (resume_dir / "model_2.vec_normalize.json").is_file()

    eval_json = tmp_path / "sb3_eval.json"
    eval_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.evaluate",
            "--checkpoint",
            str(resume_dir / "model_2.zip"),
            "--backend",
            "cpu",
            "--episodes",
            "2",
            "--seed",
            "17002",
            "--quiet-episodes",
            "--summary-json",
            str(eval_json),
            *common,
        ]
    )
    assert eval_res.returncode == 0, eval_res.stdout[-3000:] + eval_res.stderr[-3000:]
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_payload["framework"] == "sb3"
    assert eval_payload["backend"] == "cpu"
    assert eval_payload["summary"]["episodes"] == 2


def test_reach_sb3_sac_cpu_train_resume_evaluate(tmp_path: Path) -> None:
    import zipfile

    pytest.importorskip("genesis")
    pytest.importorskip("stable_baselines3")

    sac_recipe_path, runtime_path = _write_smoke_configs(
        tmp_path,
        name="sb3_sac",
        sb3_override={
            "algorithm": "SAC",
            "sac": {"buffer_size": 128, "learning_starts": 4, "batch_size": 4},
        },
    )
    td3_recipe_path, _ = _write_smoke_configs(tmp_path, name="sb3_td3", sb3_override={"algorithm": "TD3"})
    common = ["--recipe", str(sac_recipe_path), "--runtime-config", str(runtime_path), "-B", "2"]

    td3_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--robot",
            "xarm6",
            "--framework",
            "sb3",
            "--recipe",
            str(td3_recipe_path),
            "--runtime-config",
            str(runtime_path),
            "--backend",
            "cpu",
            "--log-dir",
            str(tmp_path / "td3_fail"),
            "-B",
            "2",
            "--max-iterations",
            "1",
            "--seed",
            "7",
        ]
    )
    assert td3_res.returncode != 0
    assert "TD3" in (td3_res.stdout + td3_res.stderr)
    assert not (tmp_path / "td3_fail").exists()

    train_dir = tmp_path / "sb3_sac_train"
    train_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--robot",
            "xarm6",
            "--framework",
            "sb3",
            "--backend",
            "cpu",
            "--log-dir",
            str(train_dir),
            "--max-iterations",
            "2",
            "--seed",
            "7",
            *common,
        ]
    )
    assert train_res.returncode == 0, train_res.stdout[-3000:] + train_res.stderr[-3000:]

    status = json.loads((train_dir / "training_status.json").read_text(encoding="utf-8"))
    assert status["framework"] == "sb3"
    assert status["algorithm"] == "SAC"
    assert status["backend"] == "cpu"
    assert status["stop_reason"] == "completed_iterations"

    saved_cfg = yaml.safe_load((train_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_cfg["train"]["algorithm"] == "SAC"
    assert "sac" in saved_cfg["train"] and "ppo" not in saved_cfg["train"]

    manifest_1 = json.loads((train_dir / "model_1.checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest_1["algorithm"] == "SAC"
    assert (train_dir / "model_1.vec_normalize.json").is_file()
    assert (train_dir / "SAC_1").is_dir()
    assert not (train_dir / "PPO_1").exists()

    metric_rows = [
        json.loads(line) for line in (train_dir / "training_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [row["iteration"] for row in metric_rows] == [0, 1]

    with zipfile.ZipFile(train_dir / "model_1.zip") as zf:
        archive_data = json.loads(zf.read("data").decode("utf-8"))
    assert "SACPolicy" in archive_data["policy_class"][":serialized:"] or "SACPolicy" in str(
        archive_data["policy_class"]
    )
    for key in ("buffer_size", "tau", "target_entropy"):
        assert key in archive_data
    for ppo_key in ("gae_lambda", "clip_range", "vf_coef"):
        assert ppo_key not in archive_data

    # Mismatched recipe on --resume must fail before initializing Genesis.
    mismatch_resume = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--resume",
            str(train_dir / "model_1.zip"),
            "--runtime-config",
            str(runtime_path),
            "--backend",
            "cpu",
            "--log-dir",
            str(tmp_path / "sb3_sac_mismatch_resume"),
            "-B",
            "2",
            "--max-iterations",
            "1",
            "--seed",
            "7",
        ]
    )
    assert mismatch_resume.returncode != 0
    assert "SAC" in (mismatch_resume.stdout + mismatch_resume.stderr)

    resume_dir = tmp_path / "sb3_sac_resume"
    resume_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--resume",
            str(train_dir / "model_1.zip"),
            "--backend",
            "cpu",
            "--log-dir",
            str(resume_dir),
            "--max-iterations",
            "1",
            "--seed",
            "7",
            *common,
        ]
    )
    assert resume_res.returncode == 0, resume_res.stdout[-3000:] + resume_res.stderr[-3000:]
    assert (resume_dir / "model_2.zip").is_file()
    assert (resume_dir / "model_2.vec_normalize.json").is_file()
    manifest_2 = json.loads((resume_dir / "model_2.checkpoint_manifest.json").read_text(encoding="utf-8"))
    assert manifest_2["algorithm"] == "SAC"

    eval_json = tmp_path / "sb3_sac_eval.json"
    eval_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.evaluate",
            "--checkpoint",
            str(resume_dir / "model_2.zip"),
            "--backend",
            "cpu",
            "--episodes",
            "2",
            "--seed",
            "17002",
            "--quiet-episodes",
            "--summary-json",
            str(eval_json),
            *common,
        ]
    )
    assert eval_res.returncode == 0, eval_res.stdout[-3000:] + eval_res.stderr[-3000:]
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_payload["framework"] == "sb3"
    assert eval_payload["backend"] == "cpu"
    assert eval_payload["summary"]["episodes"] == 2

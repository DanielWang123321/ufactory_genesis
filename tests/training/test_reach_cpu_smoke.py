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


def test_reach_cpu_train_resume_evaluate_and_gpu_fallback_rejection(tmp_path: Path) -> None:
    pytest.importorskip("genesis")
    pytest.importorskip("rsl_rl")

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
            "-B",
            "4",
            "--max-iterations",
            "2",
            "--seed",
            "7",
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
            "-B",
            "4",
            "--max-iterations",
            "1",
            "--seed",
            "7",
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
            "-B",
            "4",
            "--episodes",
            "4",
            "--seed",
            "17002",
            "--quiet-episodes",
            "--summary-json",
            str(eval_json),
        ]
    )
    assert eval_res.returncode == 0, eval_res.stdout[-3000:] + eval_res.stderr[-3000:]
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_payload["backend"] == "cpu"
    assert eval_payload["device"] == "cpu"
    assert eval_payload["summary"]["episodes"] == 4

    fallback_res = _run_cpu(
        [
            "-m",
            "examples.rl.reach.train",
            "--robot",
            "xarm6",
            "--log-dir",
            str(tmp_path / "gpu_fail"),
            "-B",
            "4",
            "--max-iterations",
            "1",
            "--seed",
            "7",
        ]
    )
    assert fallback_res.returncode != 0
    combined = fallback_res.stdout + "\n" + fallback_res.stderr
    assert "use --backend cpu explicitly" in combined


def test_reach_sb3_cpu_train_resume_evaluate(tmp_path: Path) -> None:
    pytest.importorskip("genesis")
    pytest.importorskip("stable_baselines3")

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
            "-B",
            "4",
            "--max-iterations",
            "2",
            "--seed",
            "7",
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
            "-B",
            "4",
            "--max-iterations",
            "1",
            "--seed",
            "7",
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
            "-B",
            "4",
            "--episodes",
            "4",
            "--seed",
            "17002",
            "--quiet-episodes",
            "--summary-json",
            str(eval_json),
        ]
    )
    assert eval_res.returncode == 0, eval_res.stdout[-3000:] + eval_res.stderr[-3000:]
    eval_payload = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_payload["framework"] == "sb3"
    assert eval_payload["backend"] == "cpu"
    assert eval_payload["summary"]["episodes"] == 4

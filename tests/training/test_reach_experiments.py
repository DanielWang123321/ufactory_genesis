"""Reach workflow failure handling, artifact preservation and subprocess cleanup."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.rl.reach import run_experiments as experiments
from examples.rl.reach.runtime import (
    REACH_BACKENDS,
    reach_backend_constant,
    require_backend,
    resolve_reach_backend,
)


def test_defaults_and_three_seed_extension(tmp_path):
    args = experiments.parse_args([])
    assert args.robot == "xarm6"
    assert args.backend == "gpu"
    assert args.seeds == [7]
    assert args.num_envs == 4096
    assert args.max_iterations == 300
    args = experiments.parse_args(
        ["--robot", "lite6", "--backend", "cpu", "--seeds", "1", "7", "17", "-B", "64", "--max-iterations", "2"]
    )
    assert args.robot == "lite6"
    assert args.framework == "rsl_rl"
    assert args.backend == "cpu"
    assert args.seeds == [1, 7, 17]
    assert args.num_envs == 64 and args.max_iterations == 2
    options = experiments.common_options(args)
    assert options[:2] == ["--robot", "lite6"]
    assert ["--backend", "cpu"] == options[-2:]
    assert "--framework" not in options
    sb3_args = experiments.parse_args(["--robot", "xarm6", "--framework", "sb3", "--backend", "cpu"])
    assert sb3_args.framework == "sb3"
    assert "--framework" in experiments.common_options(sb3_args)
    import yaml

    sac_recipe = yaml.safe_load((experiments.ROOT / "examples/rl/reach/recipe.yaml").read_text(encoding="utf-8"))
    sac_recipe["train"]["sb3"] = {"algorithm": "SAC"}
    sac_recipe_path = tmp_path / "sac_recipe.yaml"
    sac_recipe_path.write_text(yaml.safe_dump(sac_recipe, sort_keys=False), encoding="utf-8")
    sac_args = experiments.parse_args(
        ["--robot", "xarm6", "--framework", "sb3", "--recipe", str(sac_recipe_path), "--backend", "cpu"]
    )
    assert sac_args.framework == "sb3"

    td3_recipe = yaml.safe_load((experiments.ROOT / "examples/rl/reach/recipe.yaml").read_text(encoding="utf-8"))
    td3_recipe["train"]["sb3"] = {"algorithm": "TD3"}
    td3_recipe_path = tmp_path / "td3_recipe.yaml"
    td3_recipe_path.write_text(yaml.safe_dump(td3_recipe, sort_keys=False), encoding="utf-8")
    with pytest.raises(ValueError, match="TD3"):
        experiments.parse_args(
            ["--robot", "xarm6", "--framework", "sb3", "--recipe", str(td3_recipe_path), "--backend", "cpu"]
        )
    experiments.record_source_hashes(tmp_path, args)
    recorded = json.loads((tmp_path / "source-sha256.json").read_text())
    assert recorded["robot"] == "lite6"
    assert recorded["backend"] == "cpu"


@pytest.mark.parametrize("backend", REACH_BACKENDS)
def test_parse_args_accepts_all_genesis_backends(backend):
    args = experiments.parse_args(["--backend", backend])
    assert args.backend == backend


def test_parse_args_backend_reads_runtime_config_and_allows_cli_override(tmp_path):
    overlay = tmp_path / "cpu.yaml"
    overlay.write_text("schema_version: 1\nsimulation:\n  backend: cpu\n", encoding="utf-8")
    from_config = experiments.parse_args(["--runtime-config", str(overlay)])
    assert from_config.backend == "cpu"
    overridden = experiments.parse_args(["--runtime-config", str(overlay), "--backend", "cuda"])
    assert overridden.backend == "cuda"


@pytest.mark.parametrize(
    "argv",
    [["--seeds", "7", "7"], ["-B", "0"], ["--max-iterations", "0"], ["--stage", "select"], ["--backend", "tpu"]],
)
def test_invalid_experiments_fail_before_creating_artifacts(argv):
    with pytest.raises(SystemExit) as exc:
        experiments.parse_args(argv)
    assert exc.value.code == 2


def test_backend_from_arguments_and_cpu_run_skips_nvidia_smi(tmp_path, monkeypatch):
    assert experiments._backend_from_arguments(["-m", "examples.rl.reach.train"]) == "gpu"
    assert experiments._backend_from_arguments(["--backend", "cpu"]) == "cpu"
    assert experiments._backend_from_arguments(["--backend=metal"]) == "metal"

    def forbidden_subprocess_run(*args, **kwargs):
        raise AssertionError(f"unexpected subprocess.run call for CPU backend: {args}")

    monkeypatch.setattr(experiments.subprocess, "run", forbidden_subprocess_run)
    code = experiments.run(
        tmp_path,
        "cpu-step",
        ["-c", "import time; time.sleep(0.05)", "--backend", "cpu"],
    )
    assert code == 0
    rows = [json.loads(line) for line in (tmp_path / "cpu-step-performance.jsonl").read_text().splitlines() if line]
    assert rows
    assert rows[0]["backend"] == "cpu"
    assert rows[0]["gpu"] is None
    assert rows[0]["process_memory_mib"] is None


def test_resolve_and_map_reach_backend_helpers():
    assert resolve_reach_backend(None, None) == "gpu"
    assert resolve_reach_backend(None, SimpleNamespace(simulation=SimpleNamespace(backend="cpu"))) == "cpu"
    assert resolve_reach_backend("metal", SimpleNamespace(simulation=SimpleNamespace(backend="cpu"))) == "metal"
    with pytest.raises(ValueError, match="unsupported reach backend"):
        resolve_reach_backend("vulkan", None)

    enum_tokens = {name: object() for name in REACH_BACKENDS}
    gs_enum = SimpleNamespace(constants=SimpleNamespace(backend=enum_tokens))
    for name in REACH_BACKENDS:
        assert reach_backend_constant(gs_enum, name) is enum_tokens[name]

    gs_attrs = SimpleNamespace(**{name: object() for name in REACH_BACKENDS})
    for name in REACH_BACKENDS:
        assert reach_backend_constant(gs_attrs, name) is getattr(gs_attrs, name)

    with pytest.raises(ValueError, match="unsupported reach backend"):
        reach_backend_constant(gs_attrs, "vulkan")
    with pytest.raises(RuntimeError, match="does not expose backend"):
        reach_backend_constant(SimpleNamespace(cpu=0), "metal")


def test_require_backend_validation_and_cleanup():
    class _FakeGs:
        def __init__(self, *, device: str, backend_name: str):
            self.cpu = "CPU"
            self.gpu = "GPU"
            self.cuda = "CUDA"
            self.amdgpu = "AMDGPU"
            self.metal = "METAL"
            self.constants = SimpleNamespace(
                backend={
                    "cpu": self.cpu,
                    "gpu": self.gpu,
                    "cuda": self.cuda,
                    "amdgpu": self.amdgpu,
                    "metal": self.metal,
                }
            )
            self.device = device
            self.backend = getattr(self, backend_name)
            self.destroyed = 0

        def destroy(self):
            self.destroyed += 1

    require_backend(_FakeGs(device="cpu", backend_name="cpu"), "cpu")
    require_backend(_FakeGs(device="cuda:0", backend_name="cuda"), "gpu")
    require_backend(_FakeGs(device="cuda:0", backend_name="cuda"), "cuda")
    require_backend(_FakeGs(device="cuda:0", backend_name="amdgpu"), "amdgpu")
    require_backend(_FakeGs(device="mps:0", backend_name="metal"), "metal")

    fallback_gpu = _FakeGs(device="cpu", backend_name="cpu")
    with pytest.raises(RuntimeError, match="use --backend cpu explicitly"):
        require_backend(fallback_gpu, "gpu")
    assert fallback_gpu.destroyed == 1

    cpu_on_cuda = _FakeGs(device="cuda:0", backend_name="cuda")
    with pytest.raises(RuntimeError, match="CPU was requested"):
        require_backend(cpu_on_cuda, "cpu")
    assert cpu_on_cuda.destroyed == 1

    for requested in ("cuda", "amdgpu", "metal"):
        fallback = _FakeGs(device="cpu", backend_name="cpu")
        with pytest.raises(RuntimeError, match="use --backend cpu explicitly"):
            require_backend(fallback, requested)
        assert fallback.destroyed == 1

    mismatch = _FakeGs(device="cuda:0", backend_name="cuda")
    with pytest.raises(RuntimeError, match="use --backend cpu explicitly"):
        require_backend(mismatch, "amdgpu")
    assert mismatch.destroyed == 1


def test_existing_output_is_preserved(tmp_path):
    artifact = tmp_path / "existing.txt"
    artifact.write_text("keep")
    with pytest.raises(FileExistsError):
        experiments.main(["--output", str(tmp_path)])
    assert artifact.read_text() == "keep"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["existing.txt"]


def test_failed_acceptance_returns_nonzero_and_records_both_holdouts(tmp_path, monkeypatch):
    directory = tmp_path / "seed-7"
    directory.mkdir()
    (directory / "model_299.pt").touch()
    (directory / "checkpoint-selection.json").write_text(json.dumps({"selected_checkpoint": "model_299.pt"}))
    calls = []

    def evaluate(output, name, arguments, *, allowed):
        calls.append((name, list(arguments)))
        seed_idx = arguments.index("--seed") + 1
        seeds = []
        while seed_idx < len(arguments) and not arguments[seed_idx].startswith("-"):
            seeds.append(int(arguments[seed_idx]))
            seed_idx += 1
        report_idx = arguments.index("--summary-json") + 1
        reports = [Path(path) for path in arguments[report_idx:]]
        for seed, report in zip(seeds, reports, strict=True):
            report.write_text(json.dumps({"passed": seed == 17001, "summary": {"success_rate": 0.9, "mean_m": 0.011}}))
        return 1

    monkeypatch.setattr(experiments, "run", evaluate)
    monkeypatch.setattr(experiments, "configure_runtime", lambda: None)
    assert experiments.main(["--output", str(tmp_path), "--stage", "accept"]) == 1
    assert [name for name, _args in calls] == ["seed-7-acceptance"]
    status = json.loads((tmp_path / "accept-status.json").read_text())
    assert status["stop_reason"] == "acceptance_failed"
    assert status["seeds"][0]["passed"] is False
    assert len(status["seeds"][0]["holdouts"]) == 2
    before = (directory / "acceptance-result.json").read_bytes()
    with pytest.raises(FileExistsError):
        experiments.main(["--output", str(tmp_path), "--stage", "accept"])
    assert (directory / "acceptance-result.json").read_bytes() == before


def test_select_checkpoint_batches_all_checkpoints_in_one_process(tmp_path, monkeypatch):
    directory = tmp_path / "seed-7"
    directory.mkdir()
    for step in (0, 25, 299):
        (directory / f"model_{step}.pt").touch()
    calls = []

    def fake_run(output, name, arguments):
        calls.append((name, list(arguments)))
        checkpoint_idx = arguments.index("--checkpoint") + 1
        checkpoints = []
        while checkpoint_idx < len(arguments) and not arguments[checkpoint_idx].startswith("-"):
            checkpoints.append(Path(arguments[checkpoint_idx]))
            checkpoint_idx += 1
        report_idx = arguments.index("--summary-json") + 1
        reports = [Path(path) for path in arguments[report_idx:]]
        for checkpoint, report in zip(checkpoints, reports, strict=True):
            step = int(checkpoint.stem.split("_")[1])
            report.write_text(
                json.dumps(
                    {
                        "summary": {
                            "success_rate": 1.0 if step == 299 else 0.9,
                            "mean_m": 0.004 if step == 299 else 0.012,
                            "mean_success_elapsed_s": 0.8,
                        }
                    }
                )
            )
        return 0

    monkeypatch.setattr(experiments, "run", fake_run)
    args = experiments.parse_args(["--output", str(tmp_path)])
    selected = experiments.select_checkpoint(tmp_path, directory, 7, args)
    assert selected == directory / "model_299.pt"
    assert calls == [
        (
            "seed-7-select",
            [
                "-m",
                "examples.rl.reach.evaluate",
                *experiments.common_options(args),
                "--checkpoint",
                str(directory / "model_0.pt"),
                str(directory / "model_25.pt"),
                str(directory / "model_299.pt"),
                "-B",
                "128",
                "--episodes",
                "128",
                "--seed",
                "17002",
                "--quiet-episodes",
                "--summary-json",
                str(directory / "model_0-development.json"),
                str(directory / "model_25-development.json"),
                str(directory / "model_299-development.json"),
            ],
        )
    ]
    selection = json.loads((directory / "checkpoint-selection.json").read_text())
    assert selection["selected_checkpoint"] == "model_299.pt"
    assert [entry["checkpoint"] for entry in selection["candidates"]] == [
        "model_299.pt",
        "model_0.pt",
        "model_25.pt",
    ]


def test_select_checkpoint_uses_zip_extension_for_sb3(tmp_path, monkeypatch):
    directory = tmp_path / "seed-7"
    directory.mkdir()
    for step in (0, 25):
        (directory / f"model_{step}.zip").touch()
    calls = []

    def fake_run(output, name, arguments):
        calls.append((name, list(arguments)))
        report_idx = arguments.index("--summary-json") + 1
        reports = [Path(path) for path in arguments[report_idx:]]
        for idx, report in enumerate(reports):
            report.write_text(
                json.dumps(
                    {
                        "summary": {
                            "success_rate": 1.0 if idx == 1 else 0.5,
                            "mean_m": 0.004 if idx == 1 else 0.02,
                            "mean_success_elapsed_s": 0.9,
                        }
                    }
                )
            )
        return 0

    monkeypatch.setattr(experiments, "run", fake_run)
    args = experiments.parse_args(["--output", str(tmp_path), "--framework", "sb3"])
    selected = experiments.select_checkpoint(tmp_path, directory, 7, args)
    assert selected == directory / "model_25.zip"
    assert "--framework" in calls[0][1]
    assert "sb3" in calls[0][1]


def test_subprocess_error_has_nonzero_exit_and_preserves_log(tmp_path):
    with pytest.raises(RuntimeError, match="exited 3"):
        experiments.run(tmp_path, "failure", ["-c", "print('diagnostic', flush=True); raise SystemExit(3)"])
    assert "diagnostic" in (tmp_path / "failure.log").read_text()
    status = json.loads((tmp_path / "failure-process.json").read_text())
    assert status["exit_code"] == 3 and status["status"] == "exited"
    with pytest.raises(FileExistsError):
        experiments.run(tmp_path, "failure", ["-c", "raise SystemExit(0)"])


@pytest.mark.skipif(sys.platform != "linux", reason="process-group cleanup uses POSIX signals and /proc")
def test_interrupt_reaps_child_and_terminates_grandchild(tmp_path):
    marker = tmp_path / "pids.json"
    child = (
        "import json,os,subprocess,sys,time; "
        "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
        f"open({str(marker)!r},'w').write(json.dumps([os.getpid(),p.pid])); time.sleep(120)"
    )
    controller = (
        "from pathlib import Path; from examples.rl.reach.run_experiments import run; "
        f"run(Path({str(tmp_path)!r}), 'interrupt', ['-c', {child!r}])"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", controller], cwd=experiments.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    try:
        deadline = time.monotonic() + 15
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists(), "subprocess tree did not start"
        pids = json.loads(marker.read_text())
        os.kill(process.pid, signal.SIGINT)
        assert process.wait(timeout=15) != 0
        status = json.loads((tmp_path / "interrupt-process.json").read_text())
        assert status["status"] == "interrupted" and status["exit_code"] is not None
        for pid in pids:
            stat = Path(f"/proc/{pid}/stat")
            assert not stat.exists() or stat.read_text().split()[2] == "Z", f"process {pid} still running"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()

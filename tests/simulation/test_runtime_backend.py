"""Tests for Genesis simulation backend overrides, lifecycle manager, and cache bootstrap."""

from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ufactory.config import load_runtime_config
from ufactory.simulation import (
    BACKEND_INIT_HINT,
    SIMULATION_CACHE_ENV_VARS,
    GenesisRuntimeError,
    GenesisRuntimeManager,
    configure_cache_environment,
    genesis_backend_constant,
    override_simulation_backend,
)
from ufactory.simulation import compat as compat_mod
from ufactory.training.runtime import configure_runtime as configure_training_runtime

ROOT = Path(__file__).resolve().parents[2]


def test_override_simulation_backend_cpu(tmp_path: Path) -> None:
    from ufactory.trajectory.mirror_process import effective_config_json

    config = load_runtime_config("xarm6")
    assert config.simulation.backend == "gpu"
    overridden = override_simulation_backend(config, "cpu")
    assert overridden.simulation.backend == "cpu"
    assert config.simulation.backend == "gpu"
    assert effective_config_json(overridden) != effective_config_json(config)

    via_override = load_runtime_config("xarm6", overrides={"simulation.backend": "cpu"})
    yaml_cfg = tmp_path / "cpu.yaml"
    yaml_cfg.write_text("format_version: 1\nsimulation:\n  backend: cpu\n", encoding="utf-8")
    via_yaml = load_runtime_config("xarm6", config_path=yaml_cfg)
    assert effective_config_json(overridden) == effective_config_json(via_override) == effective_config_json(via_yaml)


def test_override_simulation_backend_noop() -> None:
    config = load_runtime_config("xarm6")
    same = override_simulation_backend(config, "gpu")
    assert same is config


def test_genesis_backend_constant_maps_cpu_gpu() -> None:
    class _Gs:
        cpu = object()
        gpu = object()

    gs = _Gs()
    assert genesis_backend_constant(gs, "cpu") is gs.cpu
    assert genesis_backend_constant(gs, "gpu") is gs.gpu


def test_packaging_simulation_does_not_hardcode_gs_gpu() -> None:
    source = Path("ufactory/manipulation/packaging/simulation.py").read_text(encoding="utf-8")
    assert "gs.init(backend=gs.gpu" not in source
    assert "GenesisRuntimeManager(runtime_config.simulation)" in source


def test_backend_init_hint_mentions_cpu_path(monkeypatch: pytest.MonkeyPatch) -> None:
    from importlib import metadata

    import ufactory.training.runtime as training_runtime_mod

    assert "--backend cpu" in BACKEND_INIT_HINT
    assert "pytorch.org" in BACKEND_INIT_HINT
    assert "pip install -e ." in BACKEND_INIT_HINT
    assert ".[sim" not in BACKEND_INIT_HINT

    def _missing_pkg(name: str) -> str:
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(training_runtime_mod.metadata, "version", _missing_pkg)
    with pytest.raises(ImportError) as exc_info:
        training_runtime_mod.require_sb3_runtime("SAC")
    msg = str(exc_info.value)
    assert 'pip install -e ".[rl]"' in msg
    assert ".[sim" not in msg


def test_no_direct_gs_init_outside_runtime_manager() -> None:
    runtime_file = ROOT / "ufactory" / "simulation" / "runtime.py"
    offenders: list[str] = []
    for path in sorted((ROOT / "ufactory").rglob("*.py")):
        if "__pycache__" in path.parts or path == runtime_file:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "init":
                owner = node.func.value
                if isinstance(owner, ast.Name) and owner.id in {"gs", "genesis", "gs_module"}:
                    offenders.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}")
    assert offenders == []


def test_runtime_manager_for_backend_options_and_gpu_fallback_rejection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    init_calls: list[dict[str, object]] = []
    destroy_calls: list[bool] = []
    fake_cpu = object()
    fake_gpu = object()
    fake_gs = SimpleNamespace(
        cpu=fake_cpu,
        gpu=fake_gpu,
        backend=fake_gpu,
        device=SimpleNamespace(type="cuda"),
        init=lambda **kw: init_calls.append(kw),
        destroy=lambda: destroy_calls.append(True),
    )
    monkeypatch.delenv("UFACTORY_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    for var, _ in SIMULATION_CACHE_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setitem(sys.modules, "genesis", fake_gs)
    monkeypatch.setattr(compat_mod, "require_genesis_runtime", lambda: fake_gs)

    assert not GenesisRuntimeManager.is_active()
    with GenesisRuntimeManager.for_backend(
        "gpu",
        logging_level="error",
        performance_mode=True,
        require_gpu_device=True,
    ) as mgr:
        assert mgr.initialized is True
        assert GenesisRuntimeManager.is_active()
        assert GenesisRuntimeManager.active() is mgr
    assert not GenesisRuntimeManager.is_active()
    assert len(destroy_calls) == 1
    assert init_calls[-1] == {
        "backend": fake_gpu,
        "precision": "32",
        "logging_level": "error",
        "seed": 0,
        "performance_mode": True,
    }
    assert Path(os.environ["NUMBA_CACHE_DIR"]).is_relative_to(tmp_path / "xdg" / "ufactory_genesis")

    # Silent CPU fallback is rejected and destroyed before returning control.
    fake_gs.backend = fake_cpu
    fake_gs.device = SimpleNamespace(type="cpu")
    with pytest.raises(GenesisRuntimeError, match="refusing silent CPU fallback"):
        with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
            pass
    assert len(destroy_calls) == 2
    assert not GenesisRuntimeManager.is_active()

    # Init failure surfaces BACKEND_INIT_HINT cleanly.
    fake_gs.init = lambda **_kw: (_ for _ in ()).throw(RuntimeError("boom"))
    with pytest.raises(GenesisRuntimeError, match="--backend cpu"):
        with GenesisRuntimeManager.for_backend("cpu"):
            pass
    assert not GenesisRuntimeManager.is_active()


def test_configure_cache_environment_setdefault_vs_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outside_root = tmp_path / "external_cache"
    preset_numba = str(tmp_path / "preset_numba")
    monkeypatch.setenv("NUMBA_CACHE_DIR", preset_numba)
    for var, _ in SIMULATION_CACHE_ENV_VARS:
        if var != "NUMBA_CACHE_DIR":
            monkeypatch.delenv(var, raising=False)

    resolved = configure_cache_environment(outside_root)
    assert resolved == outside_root.resolve()
    assert os.environ["NUMBA_CACHE_DIR"] == preset_numba
    for var, subdir in SIMULATION_CACHE_ENV_VARS:
        if var != "NUMBA_CACHE_DIR":
            assert os.environ[var] == str(outside_root.resolve() / subdir)
            assert Path(os.environ[var]).is_dir()

    configure_cache_environment(outside_root, override=True)
    assert os.environ["NUMBA_CACHE_DIR"] == str(outside_root.resolve() / "numba")


def test_training_configure_runtime_enforces_project_root_and_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir()
    outside = tmp_path / "outside_cache"
    with pytest.raises(ValueError, match="inside the project directory"):
        configure_training_runtime(outside, project_root=project_root)

    preset_numba = str(tmp_path / "preset_numba")
    monkeypatch.setenv("NUMBA_CACHE_DIR", preset_numba)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    cache_dir = project_root / ".cache" / "rl"
    configure_training_runtime(cache_dir, project_root=project_root, viewer=False)
    assert os.environ["NUMBA_CACHE_DIR"] == str(cache_dir.resolve() / "numba")
    assert os.environ["TORCH_HOME"] == str(cache_dir.resolve() / "torch")
    assert os.environ["PYTHONDONTWRITEBYTECODE"] == "1"
    assert sys.dont_write_bytecode is True


def test_default_pick_place_holds_the_cube_without_creep(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys

    import pytest

    pytest.importorskip("genesis")
    pytest.importorskip("mujoco")
    root = Path(__file__).resolve().parents[2]
    report = tmp_path / "pick.json"
    result = subprocess.run(
        [
            sys.executable,
            "examples/simulation/pick_place/run.py",
            "--robot",
            "xarm6",
            "--mode",
            "sim",
            "--executor",
            "servo_cartesian",
            "--backend",
            "cpu",
            "--sim-report",
            str(report),
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    data = json.loads(report.read_text())
    acceptance = data["acceptance"]
    assert data["physics_parameters"] and data["completed"] and data["timing_passed"]
    assert acceptance["carry_max_slip_mm"] <= 1.0, acceptance["carry_max_slip_mm"]
    assert data["transport_passed"], acceptance["failed_checks"]


test_default_pick_place_holds_the_cube_without_creep = __import__("pytest").mark.integration(
    test_default_pick_place_holds_the_cube_without_creep
)

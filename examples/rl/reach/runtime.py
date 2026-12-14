"""Task paths and rendering settings for the reach RL example."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ufactory.training.artifacts import ArtifactError, load_training_config
from ufactory.training.env_protocol import SUPPORTED_FRAMEWORKS
from ufactory.training.runtime import (
    configure_runtime as configure_training_runtime,
)
from ufactory.training.runtime import (
    patch_pyglet_screen as patch_pyglet_screen,
)
from ufactory.training.runtime import (
    require_checkpoint as require_training_checkpoint,
)
from ufactory.training.runtime import (
    require_rsl_runtime as require_training_runtime,
)
from ufactory.training.runtime import (
    require_sb3_runtime as require_training_sb3_runtime,
)

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RECIPE = Path(__file__).with_name("recipe.yaml")
OUTPUT_ROOT = ROOT / "outputs" / "rl" / "reach"
CACHE_ROOT = ROOT / ".cache" / "rl" / "reach"
REACH_BACKENDS: tuple[str, ...] = ("cpu", "gpu", "cuda", "amdgpu", "metal")
REACH_FRAMEWORKS: tuple[str, str] = SUPPORTED_FRAMEWORKS


def configure_runtime(cache_root: Path | None = None, *, viewer: bool = False) -> None:
    configure_training_runtime(
        Path(cache_root or os.environ.get("REACH_CACHE_DIR", CACHE_ROOT)),
        project_root=ROOT,
        viewer=viewer,
        viewer_platform="glx",
    )


def require_rsl_runtime() -> None:
    require_training_runtime("reach")


def require_sb3_runtime() -> None:
    require_training_sb3_runtime("reach")


def require_checkpoint(path: Path) -> Path:
    return require_training_checkpoint(
        path,
        train_command="python -m examples.rl.reach.train -e reach",
        output_root="outputs/rl/reach",
    )


def resolve_reach_robot(robot: str | None, config_path: Path | None = None) -> str:
    if robot is not None:
        return robot
    if config_path is not None and config_path.is_file():
        try:
            return str(load_training_config(config_path)["robot_key"])
        except ArtifactError:
            pass
    return "xarm6"


def resolve_reach_backend(backend: str | None, runtime_config: Any = None) -> str:
    if backend is not None:
        selected = str(backend)
    elif runtime_config is not None:
        selected = str(runtime_config.simulation.backend)
    else:
        selected = "gpu"
    if selected not in REACH_BACKENDS:
        raise ValueError(f"unsupported reach backend {selected!r}; expected one of {REACH_BACKENDS}")
    return selected


def reach_backend_constant(gs_module: Any, backend: str) -> Any:
    if backend not in REACH_BACKENDS:
        raise ValueError(f"unsupported reach backend {backend!r}; expected one of {REACH_BACKENDS}")
    constants = getattr(gs_module, "constants", None)
    backend_enum = getattr(constants, "backend", None)
    if backend_enum is not None:
        try:
            return backend_enum[backend]
        except (KeyError, TypeError):
            pass
    if hasattr(gs_module, backend):
        return getattr(gs_module, backend)
    raise RuntimeError(f"Installed Genesis build does not expose backend {backend!r}")


def require_backend(gs: Any, requested: str) -> None:
    if requested not in REACH_BACKENDS:
        raise ValueError(f"unsupported reach backend {requested!r}; expected one of {REACH_BACKENDS}")
    device = str(getattr(gs, "device", ""))
    cpu_backend = getattr(gs, "cpu", None)
    actual_backend = getattr(gs, "backend", None)
    is_cpu = device == "cpu" or (cpu_backend is not None and actual_backend == cpu_backend)

    def _destroy() -> None:
        destroy = getattr(gs, "destroy", None)
        if callable(destroy):
            destroy()

    if requested == "cpu":
        if not is_cpu:
            _destroy()
            raise RuntimeError(f"CPU was requested but Genesis initialized on {device or actual_backend}")
    elif requested == "gpu":
        if is_cpu:
            _destroy()
            raise RuntimeError("GPU was requested but Genesis fell back to CPU; use --backend cpu explicitly")
    else:
        expected = reach_backend_constant(gs, requested)
        if is_cpu or (actual_backend is not None and actual_backend != expected):
            _destroy()
            raise RuntimeError(
                f"Backend {requested!r} was requested but Genesis initialized on {device or actual_backend}; "
                "use --backend cpu explicitly for CPU execution"
            )

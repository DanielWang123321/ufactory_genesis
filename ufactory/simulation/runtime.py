"""Single-owner Genesis process lifecycle and shared cache bootstrap."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager
from dataclasses import replace
import os
from pathlib import Path
import threading
from types import TracebackType
from typing import TYPE_CHECKING, Any, Final

from ufactory.config.models import SimulationConfig

if TYPE_CHECKING:
    from ufactory.config.models import ResolvedRuntimeConfig

BACKEND_INIT_HINT = (
    "Genesis backend init failed. If this machine has no Genesis-supported GPU "
    "(including older cards that still enumerate under CUDA), use --backend cpu "
    "or set simulation.backend: cpu in a --config overlay, and install the CPU "
    "PyTorch wheel from https://pytorch.org before pip install -e '.[sim]'."
)

SIMULATION_CACHE_ENV_VARS: Final[tuple[tuple[str, str], ...]] = (
    ("NUMBA_CACHE_DIR", "numba"),
    ("GS_CACHE_FILE_PATH", "genesis"),
    ("QD_OFFLINE_CACHE_FILE_PATH", "quadrants"),
    ("CUDA_CACHE_PATH", "cuda"),
    ("__GL_SHADER_DISK_CACHE_PATH", "gl"),
    ("MPLCONFIGDIR", "matplotlib"),
)


def default_simulation_cache_root() -> Path:
    """Return a writable per-user cache root independent of the source tree."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "ufactory_genesis"
    if os.name == "nt":
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        if local_appdata:
            return Path(local_appdata).expanduser() / "ufactory_genesis"
    return Path.home() / ".cache" / "ufactory_genesis"


def configure_cache_environment(
    cache_root: Path | str | None = None,
    *,
    override: bool = False,
    variables: Sequence[tuple[str, str]] = SIMULATION_CACHE_ENV_VARS,
) -> Path:
    """Configure writable simulation/compiler cache directories using ``setdefault`` semantics by default."""
    root = (
        Path(cache_root).expanduser().resolve() if cache_root is not None else default_simulation_cache_root().resolve()
    )
    for variable, subdir in variables:
        if override or not os.environ.get(variable):
            target = root / subdir
            target.mkdir(parents=True, exist_ok=True)
            os.environ[variable] = str(target)
    return root


class GenesisRuntimeError(RuntimeError):
    pass


def override_simulation_backend(config: ResolvedRuntimeConfig, backend: str) -> ResolvedRuntimeConfig:
    """Return config with simulation.backend replaced (cli/overlay override)."""
    if backend not in {"cpu", "gpu"}:
        raise ValueError("simulation backend must be cpu or gpu")
    if config.simulation.backend == backend:
        return config
    return replace(config, simulation=replace(config.simulation, backend=backend))


def genesis_backend_constant(gs_module: object, backend: str) -> object:
    """Map config backend string to genesis.cpu / genesis.gpu."""
    if backend not in {"cpu", "gpu"}:
        raise ValueError("simulation backend must be cpu or gpu")
    return gs_module.gpu if backend == "gpu" else gs_module.cpu


class GenesisRuntimeManager(AbstractContextManager["GenesisRuntimeManager"]):
    """Initialize Genesis once, expose ownership, and destroy it on exit."""

    _lock = threading.RLock()
    _active: GenesisRuntimeManager | None = None

    def __init__(
        self,
        config: SimulationConfig,
        *,
        logging_level: str = "warning",
        performance_mode: bool | None = None,
        require_gpu_device: bool = False,
        configure_cache: bool = True,
    ) -> None:
        self.config = config
        self.logging_level = logging_level
        self.performance_mode = performance_mode
        self.require_gpu_device = require_gpu_device
        self.configure_cache = configure_cache
        self._gs: Any | None = None
        self.initialized = False

    @classmethod
    def for_backend(
        cls,
        backend: str = "gpu",
        *,
        precision: str = "32",
        seed: int = 0,
        logging_level: str = "warning",
        performance_mode: bool | None = None,
        require_gpu_device: bool = False,
        show_viewer: bool = False,
        configure_cache: bool = True,
    ) -> GenesisRuntimeManager:
        """Construct a manager directly from a backend string and lightweight runtime options."""
        config = SimulationConfig(
            backend=backend,
            precision=precision,
            seed=seed,
            substeps=1,
            constraint_solver="newton",
            solver_iterations=100,
            noslip_iterations=0,
            friction_cone="pyramidal",
            contact_resolution="convex",
            constraint_time_constant_s=0.02,
            use_gjk_collision=None,
            show_viewer=show_viewer,
        )
        return cls(
            config,
            logging_level=logging_level,
            performance_mode=performance_mode,
            require_gpu_device=require_gpu_device,
            configure_cache=configure_cache,
        )

    @classmethod
    def is_active(cls) -> bool:
        with cls._lock:
            return cls._active is not None and cls._active.initialized

    @classmethod
    def active(cls) -> GenesisRuntimeManager:
        with cls._lock:
            if cls._active is None or not cls._active.initialized:
                raise GenesisRuntimeError(
                    "Genesis is not initialized. Enter GenesisRuntimeManager before building a scene."
                )
            return cls._active

    def __enter__(self) -> GenesisRuntimeManager:
        with self._lock:
            if self.__class__._active is not None:
                raise GenesisRuntimeError("another GenesisRuntimeManager already owns this process")
            if self.configure_cache:
                configure_cache_environment()
            from ufactory.simulation.compat import require_genesis_runtime, require_gpu_fp64_support

            gs = require_genesis_runtime()
            require_gpu_fp64_support(self.config.backend, self.config.precision)
            backend = genesis_backend_constant(gs, self.config.backend)
            init_kwargs: dict[str, object] = {
                "backend": backend,
                "precision": self.config.precision,
                "logging_level": self.logging_level,
                "seed": self.config.seed,
            }
            if self.performance_mode is not None:
                init_kwargs["performance_mode"] = self.performance_mode
            try:
                gs.init(**init_kwargs)
            except Exception as exc:  # noqa: BLE001 — surface actionable install/backend guidance
                raise GenesisRuntimeError(BACKEND_INIT_HINT) from exc
            if self.require_gpu_device and self.config.backend == "gpu":
                device = getattr(gs, "device", None)
                device_type = getattr(device, "type", str(device or ""))
                if device_type == "cpu" or getattr(gs, "backend", None) == getattr(gs, "cpu", object()):
                    destroy = getattr(gs, "destroy", None)
                    if callable(destroy):
                        destroy()
                    raise GenesisRuntimeError(
                        f"Requested gpu backend, got {getattr(gs, 'backend', None)}/{device}; "
                        f"refusing silent CPU fallback.\n{BACKEND_INIT_HINT}"
                    )
            self._gs = gs
            self.initialized = True
            self.__class__._active = self
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool | None:
        del exc_type, exc_value, traceback
        with self._lock:
            if self.initialized:
                gs = self._gs
                if gs is None:
                    import genesis as gs

                destroy = getattr(gs, "destroy", None)
                if callable(destroy):
                    destroy()
                try:
                    import torch

                    if hasattr(torch, "set_default_device"):
                        torch.set_default_device(None)
                except Exception:
                    pass
                self._gs = None
                self.initialized = False
            if self.__class__._active is self:
                self.__class__._active = None
        return None

"""Shared pytest helpers and fixture paths."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Public CI installs ``.[dev]`` only (no Torch; genesis-world requires Torch at import time).
# Modules that import those stacks at collection time must be ignored there; maintainer
# machines with Torch / Genesis installed still collect and run them under the usual markers.
_TORCH_OR_GENESIS_COLLECTION_MODULES = frozenset(
    {
        "test_genesis_home_ik.py",
        "test_arm_controller_pose_ik.py",
        "test_dynamics_sim_regression.py",
        "test_packaging_drop.py",
        "test_reach.py",
        "test_reach_environment.py",
        "test_reach_realtime.py",
        "test_packaging_showcase.py",
        "test_sim_executor_gripper.py",
        "test_trajectory_mirror.py",
    }
)


_ORIG_IMPORTORSKIP = pytest.importorskip
if not getattr(_ORIG_IMPORTORSKIP, "_ufactory_torch_guarded", False):

    def _importorskip_with_torch_guard(
        modname: str,
        minversion: str | None = None,
        reason: str | None = None,
        *,
        exc_type: type[ImportError] | None = None,
    ):
        # In pytest>=9.1 importorskip defaults to ModuleNotFoundError, whereas
        # genesis-world raises bare ImportError when Torch is absent.
        if modname == "genesis" or modname.startswith("genesis."):
            _ORIG_IMPORTORSKIP("torch", reason=reason or "genesis requires torch")
        return _ORIG_IMPORTORSKIP(modname, minversion=minversion, reason=reason, exc_type=exc_type)

    _importorskip_with_torch_guard._ufactory_torch_guarded = True  # type: ignore[attr-defined]
    pytest.importorskip = _importorskip_with_torch_guard


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool:  # noqa: ARG001
    name = collection_path.name
    if name in _TORCH_OR_GENESIS_COLLECTION_MODULES:
        try:
            import torch  # noqa: F401
        except ImportError:
            return True
    return False


@pytest.fixture(autouse=True)
def reset_torch_default_device():
    yield
    try:
        import torch

        if hasattr(torch, "set_default_device"):
            torch.set_default_device(None)
    except Exception:
        pass

"""Framework-agnostic observation helpers for Asymmetric PPO actor-only policies."""

from __future__ import annotations

import ast
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def _to_numpy_float64(value: Any) -> NDArray[np.float64]:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.array(value, dtype=np.float64, copy=True)


def assert_actor_only_obs_group(
    obs_mapping: Mapping[str, Any],
    *,
    actor_key: str = "policy",
    forbidden_keys: Sequence[str] = ("critic", "privileged"),
) -> Any:
    """Validate that an observation mapping exposes ``actor_key`` and no privileged keys."""
    if actor_key not in obs_mapping:
        raise ValueError(f"observation mapping is missing required actor key {actor_key!r}")
    leaked = sorted(key for key in forbidden_keys if key in obs_mapping)
    if leaked:
        raise ValueError(f"actor observation mapping contains forbidden privileged keys: {leaked}")
    return obs_mapping[actor_key]


def assert_zero_privileged_leakage(
    policy_fn: Callable[[Mapping[str, Any]], Any],
    policy_obs: Any,
    *,
    critic_obs_a: Any,
    critic_obs_b: Any,
    actor_key: str = "policy",
    critic_key: str = "critic",
    atol: float = 1e-6,
) -> None:
    """Assert that varying privileged critic observations does not affect actor output."""
    out_a = _to_numpy_float64(policy_fn({actor_key: policy_obs, critic_key: critic_obs_a}))
    out_b = _to_numpy_float64(policy_fn({actor_key: policy_obs, critic_key: critic_obs_b}))
    if out_a.shape != out_b.shape:
        raise AssertionError(f"actor output shape changed with critic input: {out_a.shape} vs {out_b.shape}")
    if not (np.all(np.isfinite(out_a)) and np.all(np.isfinite(out_b))):
        raise AssertionError("actor output contains non-finite values")
    max_diff = float(np.max(np.abs(out_a - out_b))) if out_a.size else 0.0
    if max_diff > float(atol):
        raise AssertionError(
            f"privileged observation leakage detected: max |action_a - action_b| = {max_diff:.3e} > {float(atol):.3e}"
        )


def _matches_prefix(module_name: str, prefixes: Sequence[str]) -> bool:
    for prefix in prefixes:
        if module_name == prefix or module_name.startswith(f"{prefix}."):
            return True
    return False


def find_forbidden_imports_in_tree(
    root_dir: str | Path,
    forbidden_prefixes: Sequence[str],
    *,
    allowed_prefixes: Sequence[str] = (),
) -> list[str]:
    """Scan Python files under ``root_dir`` and report forbidden import statements via AST."""
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"directory not found: {root}")
    violations: list[str] = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        rel = path.relative_to(root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    mod = alias.name
                    if _matches_prefix(mod, forbidden_prefixes) and not _matches_prefix(mod, allowed_prefixes):
                        violations.append(f"{rel}:{node.lineno}: {mod}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module
                if _matches_prefix(mod, forbidden_prefixes) and not _matches_prefix(mod, allowed_prefixes):
                    violations.append(f"{rel}:{node.lineno}: {mod}")
    return violations


__all__ = [
    "assert_actor_only_obs_group",
    "assert_zero_privileged_leakage",
    "find_forbidden_imports_in_tree",
]

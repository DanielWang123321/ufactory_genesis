"""Lightweight lazy dispatch for RL framework environment wrappers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ufactory.training.env_protocol import BatchedEnvProtocol, normalize_framework_name, validate_batched_env

if TYPE_CHECKING:
    from ufactory.training.rsl_rl import RslRlVecEnvWrapper
    from ufactory.training.sb3 import Sb3VecEnvWrapper


def wrap_vec_env(env: BatchedEnvProtocol, framework: str, **kwargs: Any) -> Any:
    """Wrap a pure-Tensor batched task environment for ``rsl_rl`` or ``sb3``."""

    selected = normalize_framework_name(framework)
    validate_batched_env(env)
    if selected == "rsl_rl":
        from ufactory.training.rsl_rl import RslRlVecEnvWrapper

        return RslRlVecEnvWrapper(env, **kwargs)
    from ufactory.training.sb3 import Sb3VecEnvWrapper

    return Sb3VecEnvWrapper(env, **kwargs)


def __getattr__(name: str) -> Any:
    if name == "RslRlVecEnvWrapper":
        from ufactory.training.rsl_rl import RslRlVecEnvWrapper

        return RslRlVecEnvWrapper
    if name == "Sb3VecEnvWrapper":
        from ufactory.training.sb3 import Sb3VecEnvWrapper

        return Sb3VecEnvWrapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "RslRlVecEnvWrapper",
    "Sb3VecEnvWrapper",
    "wrap_vec_env",
]

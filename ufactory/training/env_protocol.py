"""Framework-agnostic batched RL environment protocol and helpers."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

SUPPORTED_FRAMEWORKS: tuple[str, str] = ("rsl_rl", "sb3")
SB3_ALGORITHMS: tuple[str, ...] = ("PPO", "SAC", "TD3", "A2C", "DDPG")
SB3_TRAINABLE_ALGORITHMS: tuple[str, str] = ("PPO", "SAC")
TERMINAL_OBSERVATIONS_KEY = "terminal_observations"
TERMINAL_OBS_ENV_IDS_KEY = "terminal_obs_env_ids"


def normalize_framework_name(framework: str) -> str:
    """Validate and return the normalized RL framework identifier."""

    normalized = str(framework).strip().lower()
    if normalized not in SUPPORTED_FRAMEWORKS:
        raise ValueError(f"unsupported RL framework {framework!r}; expected one of {SUPPORTED_FRAMEWORKS}")
    return normalized


@runtime_checkable
class BatchedEnvProtocol(Protocol):
    """Minimal framework-neutral interface for vectorized GPU/CPU task environments."""

    num_envs: int
    num_obs: int
    num_actions: int
    max_episode_length: int
    episode_length_buf: Any
    device: Any
    cfg: Mapping[str, Any]

    def get_observations(self) -> Any:
        """Return current observations as a batched Tensor or mapping of Tensors."""

    def reset(self) -> tuple[Any, dict[str, Any]]:
        """Reset all environments and return ``(observations, extras)``."""

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, dict[str, Any]]:
        """Step all environments and return ``(obs, rewards, terminated, truncated, extras)``."""


_REQUIRED_ATTRS = (
    "num_envs",
    "num_obs",
    "num_actions",
    "max_episode_length",
    "episode_length_buf",
    "device",
    "cfg",
)
_REQUIRED_METHODS = ("get_observations", "reset", "step")


def validate_batched_env(env: Any) -> None:
    """Fail fast if *env* misses attributes or methods required by wrappers."""

    for attr in _REQUIRED_ATTRS:
        if not hasattr(env, attr):
            raise TypeError(f"batched RL environment is missing required attribute {attr!r}")
    for method in _REQUIRED_METHODS:
        if not callable(getattr(env, method, None)):
            raise TypeError(f"batched RL environment is missing required callable {method!r}")
    for attr in ("num_envs", "num_obs", "num_actions", "max_episode_length"):
        value = getattr(env, attr)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"batched RL environment {attr} must be a positive integer, got {value!r}")


def _expand_bound(raw: Any, *, num_actions: int, label: str) -> tuple[float, ...]:
    if not isinstance(raw, bool) and isinstance(raw, (int, float)):
        scalar = float(raw)
        if not math.isfinite(scalar):
            raise ValueError(f"action {label} bound must be finite, got {raw!r}")
        return (scalar,) * num_actions
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) != num_actions:
            raise ValueError(f"action {label} bound length {len(raw)} does not match num_actions={num_actions}")
        values: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise ValueError(f"action {label} bound entries must be numeric, got {item!r}")
            val = float(item)
            if not math.isfinite(val):
                raise ValueError(f"action {label} bound entries must be finite, got {item!r}")
            values.append(val)
        return tuple(values)
    raise ValueError(f"action {label} bound must be a scalar or length-{num_actions} sequence, got {raw!r}")


def resolve_action_bounds(
    action_bounds: tuple[Any, Any] | None,
    *,
    num_actions: int,
    action_clip: Any = None,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Resolve and validate finite ``(low, high)`` per-dimension action bounds."""

    if isinstance(num_actions, bool) or not isinstance(num_actions, int) or num_actions < 1:
        raise ValueError(f"num_actions must be a positive integer, got {num_actions!r}")
    if action_bounds is not None:
        if not isinstance(action_bounds, (tuple, list)) or len(action_bounds) != 2:
            raise ValueError(f"action_bounds must be a (low, high) pair, got {action_bounds!r}")
        low = _expand_bound(action_bounds[0], num_actions=num_actions, label="lower")
        high = _expand_bound(action_bounds[1], num_actions=num_actions, label="upper")
    elif action_clip is not None:
        if isinstance(action_clip, bool) or not isinstance(action_clip, (int, float)):
            raise ValueError(f"action_clip must be numeric, got {action_clip!r}")
        clip = float(action_clip)
        if not math.isfinite(clip) or clip <= 0.0:
            raise ValueError(f"action_clip must be finite and positive, got {action_clip!r}")
        low = (-clip,) * num_actions
        high = (clip,) * num_actions
    else:
        low = (-1.0,) * num_actions
        high = (1.0,) * num_actions

    for idx, (lo, hi) in enumerate(zip(low, high, strict=True)):
        if lo >= hi:
            raise ValueError(f"action lower bound must be strictly less than upper bound at index {idx}: {lo} >= {hi}")
    return low, high


def env_action_bounds(env: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Infer finite ``(low, high)`` action bounds from *env*."""

    return resolve_action_bounds(
        getattr(env, "action_bounds", None),
        num_actions=int(env.num_actions),
        action_clip=getattr(env, "action_clip", None),
    )


__all__ = [
    "BatchedEnvProtocol",
    "SB3_ALGORITHMS",
    "SB3_TRAINABLE_ALGORITHMS",
    "SUPPORTED_FRAMEWORKS",
    "TERMINAL_OBSERVATIONS_KEY",
    "TERMINAL_OBS_ENV_IDS_KEY",
    "env_action_bounds",
    "normalize_framework_name",
    "resolve_action_bounds",
    "validate_batched_env",
]

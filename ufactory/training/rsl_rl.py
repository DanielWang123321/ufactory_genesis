"""Thin RSL-RL ``VecEnv`` and inference adapters over ``BatchedEnvProtocol``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

import torch
from rsl_rl.env import VecEnv as RslVecEnv
from tensordict import TensorDict

from ufactory.training.env_protocol import BatchedEnvProtocol, validate_batched_env


class RslRlVecEnvWrapper(RslVecEnv):  # type: ignore[misc]
    """Zero-copy GPU/TensorDict adapter exposing a ``BatchedEnvProtocol`` as ``rsl_rl.env.VecEnv``."""

    def __init__(
        self,
        env: BatchedEnvProtocol,
        *,
        policy_obs_key: str = "policy",
        critic_obs_key: str = "critic",
    ) -> None:
        validate_batched_env(env)
        self._env = env
        self._policy_obs_key = str(policy_obs_key)
        self._critic_obs_key = str(critic_obs_key)

    @property
    def base_env(self) -> BatchedEnvProtocol:
        return self._env

    @property
    def unwrapped(self) -> BatchedEnvProtocol:
        return self._env

    @property
    def num_envs(self) -> int:
        return int(self._env.num_envs)

    @property
    def num_obs(self) -> int:
        return int(self._env.num_obs)

    @property
    def num_actions(self) -> int:
        return int(self._env.num_actions)

    @property
    def num_privileged_obs(self) -> int | None:
        value = getattr(self._env, "num_privileged_obs", None)
        return None if value is None else int(value)

    @property
    def max_episode_length(self) -> int | torch.Tensor:
        return self._env.max_episode_length

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return cast(torch.Tensor, self._env.episode_length_buf)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self._env.episode_length_buf = value

    @property
    def device(self) -> torch.device | str:
        return cast(torch.device | str, self._env.device)

    @property
    def cfg(self) -> dict[str, Any] | object:
        return self._env.cfg

    def _pack_observations(self, obs: Any) -> TensorDict:
        if isinstance(obs, TensorDict):
            return obs
        if isinstance(obs, torch.Tensor):
            groups: dict[str, torch.Tensor] = {self._policy_obs_key: obs}
            priv_fn = getattr(self._env, "get_privileged_observations", None)
            if callable(priv_fn):
                priv = priv_fn()
                if isinstance(priv, torch.Tensor):
                    groups[self._critic_obs_key] = priv
            return TensorDict(groups, batch_size=[self.num_envs])
        if isinstance(obs, Mapping):
            groups = {str(key): value for key, value in obs.items()}
            if not groups:
                raise ValueError("observation mapping must not be empty")
            return TensorDict(groups, batch_size=[self.num_envs])
        raise TypeError(f"unsupported observation type {type(obs).__name__}; expected torch.Tensor or Mapping")

    def get_observations(self) -> TensorDict:
        return self._pack_observations(self._env.get_observations())

    def get_privileged_observations(self) -> Any:
        priv_fn = getattr(self._env, "get_privileged_observations", None)
        return priv_fn() if callable(priv_fn) else None

    def reset(self) -> tuple[TensorDict, dict[str, Any]]:
        obs, extras = self._env.reset()
        return self._pack_observations(obs), dict(extras)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, Any]]:
        result = self._env.step(actions)
        if not isinstance(result, tuple) or len(result) != 5:
            raise TypeError(
                "BatchedEnvProtocol.step must return a 5-tuple (obs, rewards, terminated, truncated, extras)"
            )
        obs, rewards, terminated, truncated, extras = result
        dones = terminated.bool() | truncated.bool()
        pure_timeouts = truncated.bool() & ~terminated.bool()
        rsl_extras = dict(extras)
        rsl_extras["time_outs"] = pure_timeouts.to(dtype=rewards.dtype)
        return self._pack_observations(obs), rewards, dones, rsl_extras

    def training_state_dict(self) -> dict[str, Any]:
        fn = getattr(self._env, "training_state_dict", None)
        if not callable(fn):
            raise AttributeError("underlying environment does not implement training_state_dict()")
        return dict(fn())

    def load_training_state_dict(self, state: dict[str, Any]) -> None:
        fn = getattr(self._env, "load_training_state_dict", None)
        if not callable(fn):
            raise AttributeError("underlying environment does not implement load_training_state_dict()")
        fn(state)

    def close(self) -> None:
        close_fn = getattr(self._env, "close", None)
        if callable(close_fn):
            close_fn()


def rsl_rl_inference_policy(
    actor: Callable[..., torch.Tensor],
    *,
    obs_key: str = "policy",
    stochastic_output: bool | None = None,
) -> Callable[[Any], torch.Tensor]:
    """Adapt an RSL-RL actor callable to accept pure Tensor / Mapping observations."""

    def _policy(obs: Any) -> torch.Tensor:
        if isinstance(obs, TensorDict):
            td = obs
        elif isinstance(obs, torch.Tensor):
            td = TensorDict({obs_key: obs}, batch_size=[obs.shape[0]])
        elif isinstance(obs, Mapping):
            groups = {str(key): value for key, value in obs.items()}
            first = next(iter(groups.values()))
            td = TensorDict(groups, batch_size=[first.shape[0]])
        else:
            raise TypeError(f"unsupported observation type {type(obs).__name__} for RSL-RL inference")
        if stochastic_output is None:
            return actor(td)
        return actor(td, stochastic_output=stochastic_output)

    return _policy


__all__ = [
    "RslRlVecEnvWrapper",
    "rsl_rl_inference_policy",
]

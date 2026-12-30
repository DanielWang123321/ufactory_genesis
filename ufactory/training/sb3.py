"""Thin Stable-Baselines3 ``VecEnv``, artifact, and inference adapters over ``BatchedEnvProtocol``."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecEnv, VecNormalize
from stable_baselines3.common.vec_env.base_vec_env import VecEnvIndices, VecEnvObs, VecEnvStepReturn

from ufactory.training.artifacts import (
    ArtifactError,
    CheckpointManifest,
    validate_checkpoint_artifacts,
    write_checkpoint_manifest,
)
from ufactory.training.env_protocol import (
    SB3_ALGORITHMS,
    SB3_TRAINABLE_ALGORITHMS,
    TERMINAL_OBS_ENV_IDS_KEY,
    TERMINAL_OBSERVATIONS_KEY,
    BatchedEnvProtocol,
    env_action_bounds,
    resolve_action_bounds,
    validate_batched_env,
)

_SB3_ALGORITHM_MAP: dict[str, type[BaseAlgorithm]] = {
    "PPO": PPO,
    "SAC": SAC,
    "TD3": TD3,
    "A2C": A2C,
    "DDPG": DDPG,
}
_ACTIVATION_MAP: dict[str, type[torch.nn.Module]] = {
    "elu": torch.nn.ELU,
    "relu": torch.nn.ReLU,
    "tanh": torch.nn.Tanh,
    "silu": torch.nn.SiLU,
    "gelu": torch.nn.GELU,
}


def resolve_sb3_algorithm(name: str) -> type[BaseAlgorithm]:
    """Resolve an allowlisted Stable-Baselines3 algorithm class."""

    key = str(name).strip().upper()
    if key not in SB3_ALGORITHMS or key not in _SB3_ALGORITHM_MAP:
        raise ValueError(f"unsupported SB3 algorithm {name!r}; expected one of {SB3_ALGORITHMS}")
    return _SB3_ALGORITHM_MAP[key]


def _sb3_model_algorithm_name(model: BaseAlgorithm) -> str:
    """Resolve the canonical allowlisted algorithm name for a live SB3 model instance."""

    for cls in type(model).__mro__:
        for name, target in _SB3_ALGORITHM_MAP.items():
            if cls is target:
                return name
    raise ValueError(f"unsupported SB3 model type {type(model).__name__}; expected one of {SB3_ALGORITHMS}")


def _extract_obs(obs: Any, obs_key: str | None) -> Any:
    if isinstance(obs, Mapping):
        if obs_key is not None:
            if obs_key not in obs:
                raise KeyError(f"observation key {obs_key!r} not found in {sorted(obs)}")
            return obs[obs_key]
        return {str(key): value for key, value in obs.items()}
    if obs_key is not None:
        raise ValueError(f"obs_key={obs_key!r} requires mapping observations, got {type(obs).__name__}")
    return obs


def _to_numpy_obs(obs: Any) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(obs, Mapping):
        return {
            str(key): np.array(
                value.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy(),
                copy=True,
            )
            for key, value in obs.items()
        }
    if isinstance(obs, torch.Tensor):
        return np.array(
            obs.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy(),
            copy=True,
        )
    raise TypeError(f"unsupported observation type {type(obs).__name__}; expected torch.Tensor or Mapping")


def _slice_numpy_obs(obs: VecEnvObs, index: int) -> np.ndarray | dict[str, np.ndarray]:
    if isinstance(obs, dict):
        return {key: value[index].copy() for key, value in obs.items()}
    return np.asarray(obs[index], dtype=np.float32).copy()


class Sb3VecEnvWrapper(VecEnv):
    """Stable-Baselines3 ``VecEnv`` adapter for pure-Tensor ``BatchedEnvProtocol`` environments."""

    def __init__(
        self,
        env: BatchedEnvProtocol,
        *,
        obs_key: str | None = None,
        action_bounds: tuple[Any, Any] | None = None,
        record_episode_stats: bool = True,
        randomize_initial_episode_length: bool = False,
    ) -> None:
        validate_batched_env(env)
        self._env = env
        self._obs_key = obs_key
        self._record_episode_stats = bool(record_episode_stats)
        self._randomize_initial_ep_len_pending = bool(randomize_initial_episode_length)
        self._pending_actions: np.ndarray | None = None
        self.last_extras: dict[str, Any] = {}
        self._t_start = time.monotonic()

        sample_obs = _extract_obs(env.get_observations(), obs_key)
        if isinstance(sample_obs, Mapping):
            if not sample_obs:
                raise ValueError("observation mapping must not be empty")
            obs_space: spaces.Space[Any] = spaces.Dict(
                {
                    key: spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=tuple(int(dim) for dim in value.shape[1:]),
                        dtype=np.float32,
                    )
                    for key, value in sample_obs.items()
                }
            )
        elif isinstance(sample_obs, torch.Tensor):
            obs_space = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=tuple(int(dim) for dim in sample_obs.shape[1:]),
                dtype=np.float32,
            )
        else:
            raise TypeError(f"unsupported observation type {type(sample_obs).__name__}")

        if action_bounds is not None:
            low, high = resolve_action_bounds(
                action_bounds,
                num_actions=int(env.num_actions),
                action_clip=getattr(env, "action_clip", None),
            )
        else:
            low, high = env_action_bounds(env)
        act_space = spaces.Box(
            low=np.asarray(low, dtype=np.float32),
            high=np.asarray(high, dtype=np.float32),
            dtype=np.float32,
        )

        self._ep_returns = torch.zeros(int(env.num_envs), device=env.device, dtype=torch.float32)
        self._ep_lengths = torch.zeros(int(env.num_envs), device=env.device, dtype=torch.int64)
        super().__init__(int(env.num_envs), obs_space, act_space)

    @property
    def base_env(self) -> BatchedEnvProtocol:
        return self._env

    @property
    def device(self) -> Any:
        return self._env.device

    @property
    def max_episode_length(self) -> int:
        return int(self._env.max_episode_length)

    @property
    def episode_length_buf(self) -> Any:
        return self._env.episode_length_buf

    def reset(self) -> VecEnvObs:
        obs, extras = self._env.reset()
        self._ep_returns.zero_()
        self._ep_lengths.zero_()
        self.last_extras = dict(extras)
        if self._randomize_initial_ep_len_pending:
            self._randomize_initial_ep_len_pending = False
            random_steps = torch.randint_like(
                self._env.episode_length_buf,
                high=int(self._env.max_episode_length),
            )
            self._env.episode_length_buf.copy_(random_steps)
            obs = self._env.get_observations()
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return _to_numpy_obs(_extract_obs(obs, self._obs_key))

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self) -> VecEnvStepReturn:
        if self._pending_actions is None:
            raise RuntimeError("step_wait() called before step_async()")
        pending = self._pending_actions
        self._pending_actions = None
        actions_t = torch.as_tensor(np.ascontiguousarray(pending, dtype=np.float32), device=self._env.device)
        if actions_t.shape != (self.num_envs, int(self._env.num_actions)):
            raise ValueError(
                f"Action shape {tuple(actions_t.shape)} does not match ({self.num_envs}, {self._env.num_actions})"
            )
        if not torch.isfinite(actions_t).all():
            raise RuntimeError("policy emitted a non-finite action")

        result = self._env.step(actions_t)
        if not isinstance(result, tuple) or len(result) != 5:
            raise TypeError(
                "BatchedEnvProtocol.step must return a 5-tuple (obs, rewards, terminated, truncated, extras)"
            )
        obs_t, rewards_t, terminated_t, truncated_t, extras = result
        self.last_extras = extras

        rewards_f = rewards_t.detach().to(dtype=torch.float32)
        self._ep_returns += rewards_f
        self._ep_lengths += 1
        dones_t = terminated_t.bool() | truncated_t.bool()
        pure_timeouts_t = truncated_t.bool() & ~terminated_t.bool()

        obs_np = _to_numpy_obs(_extract_obs(obs_t, self._obs_key))
        rewards_np = np.array(rewards_f.cpu().numpy(), copy=True)
        dones_np = np.array(dones_t.detach().cpu().numpy(), copy=True)
        infos: list[dict[str, Any]] = [{} for _ in range(self.num_envs)]

        if bool(dones_t.any()):
            done_idx = dones_t.nonzero(as_tuple=False).flatten()
            done_ids = done_idx.detach().cpu().tolist()
            trunc_done = pure_timeouts_t[done_idx].detach().cpu().tolist()
            ep_ret_done = self._ep_returns[done_idx].detach().cpu().tolist()
            ep_len_done = self._ep_lengths[done_idx].detach().cpu().tolist()
            self._ep_returns[done_idx] = 0.0
            self._ep_lengths[done_idx] = 0

            term_np: VecEnvObs | None = None
            id_to_row: dict[int, int] = {}
            raw_term = extras.get(TERMINAL_OBSERVATIONS_KEY)
            if raw_term is not None:
                term_np = _to_numpy_obs(_extract_obs(raw_term, self._obs_key))
                term_len = len(next(iter(term_np.values()))) if isinstance(term_np, dict) else len(term_np)
                raw_ids = extras.get(TERMINAL_OBS_ENV_IDS_KEY)
                if raw_ids is not None:
                    id_to_row = {int(eid): pos for pos, eid in enumerate(raw_ids.detach().cpu().tolist())}
                elif term_len == self.num_envs:
                    id_to_row = {int(eid): int(eid) for eid in done_ids}
                elif term_len == len(done_ids):
                    id_to_row = {int(eid): pos for pos, eid in enumerate(done_ids)}

            now_s = round(time.monotonic() - self._t_start, 6)
            for pos, env_id in enumerate(done_ids):
                info = infos[env_id]
                info["TimeLimit.truncated"] = bool(trunc_done[pos])
                if term_np is not None and env_id in id_to_row:
                    info["terminal_observation"] = _slice_numpy_obs(term_np, id_to_row[env_id])
                if self._record_episode_stats:
                    info["episode"] = {
                        "r": float(ep_ret_done[pos]),
                        "l": int(ep_len_done[pos]),
                        "t": now_s,
                    }

        return obs_np, rewards_np, dones_np, infos

    def close(self) -> None:
        close_fn = getattr(self._env, "close", None)
        if callable(close_fn):
            close_fn()

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        target_indices = list(self._get_indices(indices))
        if attr_name == "render_mode":
            value = getattr(self._env, "render_mode", None)
            return [value for _ in target_indices]
        value = getattr(self._env, attr_name)
        return [value for _ in target_indices]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        _ = self._get_indices(indices)
        setattr(self._env, attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: VecEnvIndices = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        target_indices = list(self._get_indices(indices))
        method = getattr(self._env, method_name)
        result = method(*method_args, **method_kwargs)
        return [result for _ in target_indices]

    def env_is_wrapped(self, wrapper_class: type[Any], indices: VecEnvIndices = None) -> list[bool]:
        _ = wrapper_class
        return [False for _ in self._get_indices(indices)]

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


def _rms_to_dict(rms: RunningMeanStd) -> dict[str, Any]:
    mean = np.asarray(rms.mean, dtype=np.float64)
    var = np.asarray(rms.var, dtype=np.float64)
    count = float(rms.count)
    if not (np.isfinite(mean).all() and np.isfinite(var).all() and math.isfinite(count) and count > 0.0):
        raise ArtifactError("VecNormalize RunningMeanStd contains non-finite values or non-positive count")
    return {
        "mean": mean.tolist(),
        "var": var.tolist(),
        "count": count,
    }


def _dict_to_rms(raw: Any, *, label: str) -> RunningMeanStd:
    if not isinstance(raw, Mapping) or set(raw) != {"mean", "var", "count"}:
        raise ArtifactError(f"VecNormalize {label} must contain exactly mean, var, and count")
    mean = np.asarray(raw["mean"], dtype=np.float64)
    var = np.asarray(raw["var"], dtype=np.float64)
    count = float(raw["count"])
    if mean.shape != var.shape:
        raise ArtifactError(f"VecNormalize {label} mean and var shapes do not match")
    if (
        not np.isfinite(mean).all()
        or not np.isfinite(var).all()
        or np.any(var < 0.0)
        or not math.isfinite(count)
        or count <= 0.0
    ):
        raise ArtifactError(f"VecNormalize {label} has non-finite or invalid statistics")
    rms = RunningMeanStd(shape=mean.shape)
    rms.mean = mean
    rms.var = var
    rms.count = count
    return rms


def save_vec_normalize_stats(vec_normalize: VecNormalize, path: str | Path) -> Path:
    """Serialize ``VecNormalize`` running statistics to strict finite JSON (no pickle)."""

    obs_rms_raw = vec_normalize.obs_rms
    if isinstance(obs_rms_raw, Mapping):
        obs_rms_payload: Any = {str(key): _rms_to_dict(rms) for key, rms in obs_rms_raw.items()}
    else:
        obs_rms_payload = _rms_to_dict(obs_rms_raw)

    ret_rms_raw = getattr(vec_normalize, "ret_rms", None)
    ret_rms_payload = None if ret_rms_raw is None else _rms_to_dict(ret_rms_raw)
    norm_obs_keys = getattr(vec_normalize, "norm_obs_keys", None)
    payload = {
        "format_version": 1,
        "norm_obs": bool(vec_normalize.norm_obs),
        "norm_reward": bool(vec_normalize.norm_reward),
        "clip_obs": float(vec_normalize.clip_obs),
        "clip_reward": float(vec_normalize.clip_reward),
        "gamma": float(vec_normalize.gamma),
        "epsilon": float(vec_normalize.epsilon),
        "norm_obs_keys": None if norm_obs_keys is None else [str(key) for key in norm_obs_keys],
        "obs_rms": obs_rms_payload,
        "ret_rms": ret_rms_payload,
    }
    for key in ("clip_obs", "clip_reward", "gamma", "epsilon"):
        if not math.isfinite(float(payload[key])):
            raise ArtifactError(f"VecNormalize {key} must be finite")
    target = Path(path)
    target.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return target


def load_vec_normalize_stats(path: str | Path) -> dict[str, Any]:
    """Load and validate JSON ``VecNormalize`` statistics."""

    source = Path(path)
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"cannot read VecNormalize statistics {source}: {exc}") from exc
    required = {
        "format_version",
        "norm_obs",
        "norm_reward",
        "clip_obs",
        "clip_reward",
        "gamma",
        "epsilon",
        "norm_obs_keys",
        "obs_rms",
        "ret_rms",
    }
    if not isinstance(data, dict) or set(data) != required or data.get("format_version") != 1:
        raise ArtifactError(f"invalid VecNormalize statistics format in {source}")
    for key in ("clip_obs", "clip_reward", "gamma", "epsilon"):
        val = data[key]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ArtifactError(f"VecNormalize {key} must be finite")
    if float(data["epsilon"]) <= 0.0:
        raise ArtifactError("VecNormalize epsilon must be positive")
    obs_rms_data = data["obs_rms"]
    if isinstance(obs_rms_data, Mapping) and set(obs_rms_data) == {"mean", "var", "count"}:
        _dict_to_rms(obs_rms_data, label="obs_rms")
    elif isinstance(obs_rms_data, Mapping):
        for key, item in obs_rms_data.items():
            _dict_to_rms(item, label=f"obs_rms[{key}]")
    else:
        raise ArtifactError("invalid obs_rms structure in VecNormalize statistics")
    if data["ret_rms"] is not None:
        _dict_to_rms(data["ret_rms"], label="ret_rms")
    return data


def apply_vec_normalize_stats(vec_normalize: VecNormalize, stats: Mapping[str, Any]) -> VecNormalize:
    """Restore validated JSON statistics onto an existing ``VecNormalize`` wrapper."""

    vec_normalize.norm_obs = bool(stats["norm_obs"])
    vec_normalize.norm_reward = bool(stats["norm_reward"])
    vec_normalize.clip_obs = float(stats["clip_obs"])
    vec_normalize.clip_reward = float(stats["clip_reward"])
    vec_normalize.gamma = float(stats["gamma"])
    vec_normalize.epsilon = float(stats["epsilon"])
    vec_normalize.norm_obs_keys = None if stats["norm_obs_keys"] is None else list(stats["norm_obs_keys"])

    obs_rms_raw = stats["obs_rms"]
    if isinstance(vec_normalize.obs_rms, dict):
        if not isinstance(obs_rms_raw, Mapping) or set(obs_rms_raw) == {"mean", "var", "count"}:
            raise ArtifactError("VecNormalize expected dict obs_rms statistics")
        for key, target_rms in vec_normalize.obs_rms.items():
            if key not in obs_rms_raw:
                raise ArtifactError(f"VecNormalize statistics missing key {key!r}")
            restored = _dict_to_rms(obs_rms_raw[key], label=f"obs_rms[{key}]")
            if restored.mean.shape != target_rms.mean.shape:
                raise ArtifactError(f"VecNormalize shape mismatch for key {key!r}")
            vec_normalize.obs_rms[key] = restored
    else:
        restored = _dict_to_rms(obs_rms_raw, label="obs_rms")
        if restored.mean.shape != vec_normalize.obs_rms.mean.shape:
            raise ArtifactError(
                f"VecNormalize obs_rms shape mismatch: expected {vec_normalize.obs_rms.mean.shape}, got {restored.mean.shape}"
            )
        vec_normalize.obs_rms = restored

    if stats["ret_rms"] is not None and getattr(vec_normalize, "ret_rms", None) is not None:
        vec_normalize.ret_rms = _dict_to_rms(stats["ret_rms"], label="ret_rms")
    return vec_normalize


def _normalize_array_with_rms(
    arr: np.ndarray,
    *,
    mean: np.ndarray,
    var: np.ndarray,
    epsilon: float,
    clip_obs: float,
) -> np.ndarray:
    normalized = (np.asarray(arr, dtype=np.float64) - mean) / np.sqrt(var + epsilon)
    clipped = np.clip(normalized, -clip_obs, clip_obs)
    return np.asarray(clipped, dtype=np.float32)


def normalize_obs_with_stats(
    obs: np.ndarray | Mapping[str, np.ndarray],
    stats: Mapping[str, Any] | VecNormalize,
) -> np.ndarray | dict[str, np.ndarray]:
    """Read-only observation normalization using JSON stats or a ``VecNormalize`` instance."""

    if isinstance(stats, VecNormalize):
        norm_obs = bool(stats.norm_obs)
        clip_obs = float(stats.clip_obs)
        epsilon = float(stats.epsilon)
        norm_keys = getattr(stats, "norm_obs_keys", None)
        obs_rms = stats.obs_rms
    else:
        norm_obs = bool(stats["norm_obs"])
        clip_obs = float(stats["clip_obs"])
        epsilon = float(stats["epsilon"])
        norm_keys = stats.get("norm_obs_keys")
        obs_rms = stats["obs_rms"]

    if not norm_obs:
        if isinstance(obs, Mapping):
            return {str(key): np.asarray(value, dtype=np.float32) for key, value in obs.items()}
        return np.asarray(obs, dtype=np.float32)

    def _rms_arrays(entry: Any) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(entry, RunningMeanStd):
            return np.asarray(entry.mean, dtype=np.float64), np.asarray(entry.var, dtype=np.float64)
        return np.asarray(entry["mean"], dtype=np.float64), np.asarray(entry["var"], dtype=np.float64)

    if isinstance(obs, Mapping):
        if not isinstance(obs_rms, Mapping):
            raise ArtifactError("VecNormalize dict observation requires dict obs_rms")
        out: dict[str, np.ndarray] = {}
        for key, value in obs.items():
            key_s = str(key)
            if norm_keys is None or key_s in norm_keys:
                mean, var = _rms_arrays(obs_rms[key_s])
                out[key_s] = _normalize_array_with_rms(value, mean=mean, var=var, epsilon=epsilon, clip_obs=clip_obs)
            else:
                out[key_s] = np.asarray(value, dtype=np.float32)
        return out

    mean, var = _rms_arrays(obs_rms)
    return _normalize_array_with_rms(obs, mean=mean, var=var, epsilon=epsilon, clip_obs=clip_obs)


def save_sb3_checkpoint(
    model: BaseAlgorithm,
    checkpoint_path: str | Path,
    *,
    training_config: Mapping[str, Any],
    executor_action_contract: str,
    vec_normalize: VecNormalize | None = None,
    algorithm: str | None = None,
) -> Path:
    """Save an SB3 ``.zip`` model, optional JSON ``VecNormalize`` stats, and integrity manifest."""

    checkpoint = Path(checkpoint_path)
    if checkpoint.suffix.lower() != ".zip":
        raise ValueError(f"SB3 checkpoint path must end with '.zip', got {checkpoint}")

    actual_algo = _sb3_model_algorithm_name(model)
    if algorithm is not None:
        requested_algo = str(algorithm).strip().upper()
        resolve_sb3_algorithm(requested_algo)
        if requested_algo != actual_algo:
            raise ValueError(
                f"SB3 checkpoint algorithm mismatch: requested {requested_algo!r}, "
                f"but model is {actual_algo!r} ({type(model).__name__})"
            )
    cfg_train = training_config.get("train")
    if isinstance(cfg_train, Mapping) and isinstance(cfg_train.get("algorithm"), str):
        cfg_algo = cfg_train["algorithm"].strip().upper()
        if cfg_algo != actual_algo:
            raise ValueError(
                f"SB3 checkpoint algorithm mismatch: training_config specifies {cfg_algo!r}, "
                f"but model is {actual_algo!r} ({type(model).__name__})"
            )

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    model.save(checkpoint)
    vec_norm_path: Path | None = None
    if vec_normalize is not None:
        vec_norm_path = save_vec_normalize_stats(vec_normalize, checkpoint.with_suffix(".vec_normalize.json"))
    write_checkpoint_manifest(
        checkpoint,
        training_config=training_config,
        executor_action_contract=executor_action_contract,
        framework="sb3",
        algorithm=actual_algo,
        vec_normalize_path=vec_norm_path,
    )
    return checkpoint


def validate_and_load_sb3_checkpoint(
    checkpoint_path: str | Path,
    config_path: str | Path,
    manifest_path: str | Path | None = None,
    *,
    env: Any = None,
    device: Any = "cpu",
    expected_task: str | None = None,
    expected_robot_key: str | None = None,
    expected_runtime_config_sha256: str | None = None,
    expected_runtime_env: Mapping[str, Any] | None = None,
    expected_action_contract: str | None = None,
    runtime_env_keys: Sequence[str] | None = None,
    task_validator: Callable[[Mapping[str, Any], CheckpointManifest], None] | None = None,
) -> tuple[BaseAlgorithm, dict[str, Any] | None, dict[str, Any], CheckpointManifest]:
    """Validate manifest, config, zip, and VecNormalize hashes strictly BEFORE loading SB3 weights."""

    checkpoint = Path(checkpoint_path)
    config, manifest = validate_checkpoint_artifacts(
        checkpoint,
        config_path,
        manifest_path,
        expected_task=expected_task,
        expected_robot_key=expected_robot_key,
        expected_runtime_config_sha256=expected_runtime_config_sha256,
        expected_runtime_env=expected_runtime_env,
        expected_framework="sb3",
        expected_action_contract=expected_action_contract,
        runtime_env_keys=runtime_env_keys,
        task_validator=task_validator,
    )
    manifest_algo = (
        manifest.algorithm.strip().upper()
        if isinstance(manifest.algorithm, str) and manifest.algorithm.strip()
        else None
    )
    raw_cfg_algo = config["train"].get("algorithm")
    cfg_algo = raw_cfg_algo.strip().upper() if isinstance(raw_cfg_algo, str) and raw_cfg_algo.strip() else None
    if manifest_algo is not None and cfg_algo is not None and manifest_algo != cfg_algo:
        raise ArtifactError(
            f"SB3 checkpoint algorithm mismatch between manifest ({manifest_algo!r}) and config ({cfg_algo!r})"
        )
    algo_name = manifest_algo or cfg_algo or "PPO"
    algo_cls = resolve_sb3_algorithm(algo_name)
    vec_stats: dict[str, Any] | None = None
    if manifest.vec_normalize_file is not None:
        vec_stats = load_vec_normalize_stats(checkpoint.parent / manifest.vec_normalize_file)
    model = algo_cls.load(checkpoint, env=env, device=device)
    if vec_stats is not None and isinstance(env, VecNormalize):
        apply_vec_normalize_stats(env, vec_stats)
    return model, vec_stats, config, manifest


def _resolve_sb3_activation(policy_spec: Mapping[str, Any]) -> type[torch.nn.Module]:
    act_name = str(policy_spec.get("activation", "elu")).strip().lower()
    if act_name not in _ACTIVATION_MAP:
        raise ValueError(f"unsupported activation {act_name!r}; expected one of {sorted(_ACTIVATION_MAP)}")
    return _ACTIVATION_MAP[act_name]


def sb3_train_gamma(train_cfg: Mapping[str, Any]) -> float:
    """Return the discount factor from a resolved SB3 training configuration."""

    algo = str(train_cfg.get("algorithm", "PPO")).strip().upper()
    if algo == "PPO":
        return float(train_cfg["ppo"]["gamma"])
    if algo == "SAC":
        return float(train_cfg["sac"]["gamma"])
    raise ValueError(
        f"SB3 algorithm {algo!r} is not supported for built-in training; expected one of {SB3_TRAINABLE_ALGORITHMS}"
    )


def build_sb3_ppo_kwargs(
    train_cfg: Mapping[str, Any],
    *,
    num_envs: int,
    device: Any,
    tensorboard_log: str | None = None,
) -> dict[str, Any]:
    """Convert resolved SB3 training configuration into native ``stable_baselines3.PPO`` kwargs."""

    algo = str(train_cfg.get("algorithm", "PPO")).strip().upper()
    if algo != "PPO":
        raise ValueError(f"build_sb3_ppo_kwargs requires algorithm 'PPO', got {algo!r}")
    ppo_cfg = train_cfg["ppo"]
    n_steps = int(train_cfg["n_steps"])
    total_rollout = int(num_envs) * n_steps
    batch_size = int(train_cfg["batch_size"])
    if batch_size < 1 or batch_size > total_rollout or total_rollout % batch_size != 0:
        target = max(1, total_rollout // max(1, int(train_cfg.get("num_mini_batches", 4))))
        while target > 1 and total_rollout % target != 0:
            target -= 1
        batch_size = max(1, target)

    policy_spec = train_cfg.get("policy_kwargs", {})
    policy_kwargs: dict[str, Any] = {
        "activation_fn": _resolve_sb3_activation(policy_spec),
        "net_arch": policy_spec.get("net_arch", [256, 256]),
    }
    if "log_std_init" in policy_spec:
        policy_kwargs["log_std_init"] = float(policy_spec["log_std_init"])

    return {
        "policy": "MultiInputPolicy" if bool(train_cfg.get("multi_input", False)) else "MlpPolicy",
        "learning_rate": float(ppo_cfg["learning_rate"]),
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": int(ppo_cfg["n_epochs"]),
        "gamma": float(ppo_cfg["gamma"]),
        "gae_lambda": float(ppo_cfg["gae_lambda"]),
        "clip_range": float(ppo_cfg["clip_range"]),
        "ent_coef": float(ppo_cfg["ent_coef"]),
        "vf_coef": float(ppo_cfg["vf_coef"]),
        "max_grad_norm": float(ppo_cfg["max_grad_norm"]),
        "target_kl": ppo_cfg.get("target_kl"),
        "policy_kwargs": policy_kwargs,
        "tensorboard_log": tensorboard_log,
        "seed": int(train_cfg["seed"]),
        "device": device,
        "verbose": 0,
    }


def build_sb3_sac_kwargs(
    train_cfg: Mapping[str, Any],
    *,
    num_envs: int,
    device: Any,
    tensorboard_log: str | None = None,
) -> dict[str, Any]:
    """Convert resolved SB3 training configuration into native ``stable_baselines3.SAC`` kwargs."""

    algo = str(train_cfg.get("algorithm", "SAC")).strip().upper()
    if algo != "SAC":
        raise ValueError(f"build_sb3_sac_kwargs requires algorithm 'SAC', got {algo!r}")
    sac_cfg = train_cfg["sac"]
    policy_spec = train_cfg.get("policy_kwargs", {})
    raw_net_arch = policy_spec.get("net_arch", [256, 256])
    if isinstance(raw_net_arch, Mapping):
        if set(raw_net_arch) != {"pi", "qf"}:
            raise ValueError(
                f"SAC policy_kwargs.net_arch dict must contain exactly ['pi', 'qf'], got {sorted(raw_net_arch)}"
            )
        net_arch: Any = {
            "pi": [int(dim) for dim in raw_net_arch["pi"]],
            "qf": [int(dim) for dim in raw_net_arch["qf"]],
        }
    else:
        net_arch = [int(dim) for dim in raw_net_arch]

    policy_kwargs: dict[str, Any] = {
        "activation_fn": _resolve_sb3_activation(policy_spec),
        "net_arch": net_arch,
    }
    if "log_std_init" in policy_spec:
        policy_kwargs["log_std_init"] = float(policy_spec["log_std_init"])
    if "n_critics" in policy_spec:
        policy_kwargs["n_critics"] = int(policy_spec["n_critics"])
    if "share_features_extractor" in policy_spec:
        policy_kwargs["share_features_extractor"] = bool(policy_spec["share_features_extractor"])

    raw_train_freq = sac_cfg.get("train_freq", 1)
    if isinstance(raw_train_freq, (list, tuple)):
        if len(raw_train_freq) != 2:
            raise ValueError(f"SAC train_freq sequence must have length 2, got {raw_train_freq!r}")
        freq_val = int(raw_train_freq[0])
        unit = str(raw_train_freq[1]).strip().lower()
        if unit not in {"step", "episode"} or freq_val < 1:
            raise ValueError(f"invalid SAC train_freq {raw_train_freq!r}")
        if unit == "episode" and int(num_envs) > 1:
            raise ValueError("SB3 SAC episodic train_freq requires num_envs == 1")
        train_freq: int | tuple[int, str] = (freq_val, unit)
    else:
        train_freq = int(raw_train_freq)
        if train_freq < 1:
            raise ValueError(f"SAC train_freq must be >= 1, got {train_freq}")

    raw_ent_coef = sac_cfg.get("ent_coef", "auto")
    ent_coef: str | float = str(raw_ent_coef).strip() if isinstance(raw_ent_coef, str) else float(raw_ent_coef)
    raw_target_entropy = sac_cfg.get("target_entropy", "auto")
    target_entropy: str | float = (
        str(raw_target_entropy).strip() if isinstance(raw_target_entropy, str) else float(raw_target_entropy)
    )

    return {
        "policy": "MultiInputPolicy" if bool(train_cfg.get("multi_input", False)) else "MlpPolicy",
        "learning_rate": float(sac_cfg["learning_rate"]),
        "buffer_size": int(sac_cfg["buffer_size"]),
        "learning_starts": int(sac_cfg["learning_starts"]),
        "batch_size": int(sac_cfg["batch_size"]),
        "tau": float(sac_cfg["tau"]),
        "gamma": float(sac_cfg["gamma"]),
        "train_freq": train_freq,
        "gradient_steps": int(sac_cfg["gradient_steps"]),
        "ent_coef": ent_coef,
        "target_update_interval": int(sac_cfg["target_update_interval"]),
        "target_entropy": target_entropy,
        "use_sde": bool(sac_cfg.get("use_sde", False)),
        "sde_sample_freq": int(sac_cfg.get("sde_sample_freq", -1)),
        "use_sde_at_warmup": bool(sac_cfg.get("use_sde_at_warmup", False)),
        "policy_kwargs": policy_kwargs,
        "tensorboard_log": tensorboard_log,
        "seed": int(train_cfg["seed"]),
        "device": device,
        "verbose": 0,
    }


def build_sb3_model(
    train_cfg: Mapping[str, Any],
    *,
    env: Any,
    num_envs: int,
    device: Any,
    tensorboard_log: str | None = None,
) -> BaseAlgorithm:
    """Instantiate a supported Stable-Baselines3 algorithm from resolved training configuration."""

    algo = str(train_cfg.get("algorithm", "PPO")).strip().upper()
    if algo == "PPO":
        return PPO(
            env=env,
            **build_sb3_ppo_kwargs(train_cfg, num_envs=num_envs, device=device, tensorboard_log=tensorboard_log),
        )
    if algo == "SAC":
        return SAC(
            env=env,
            **build_sb3_sac_kwargs(train_cfg, num_envs=num_envs, device=device, tensorboard_log=tensorboard_log),
        )
    raise ValueError(
        f"SB3 algorithm {algo!r} is not supported for built-in training; expected one of {SB3_TRAINABLE_ALGORITHMS}"
    )


def _weighted_episode_summary(samples: Mapping[str, list[tuple[float, int]]]) -> dict[str, float]:
    summary: dict[str, float] = {}
    for key, pairs in samples.items():
        total_weight = sum(weight for _, weight in pairs)
        if total_weight > 0:
            summary[key] = sum(value * weight for value, weight in pairs) / total_weight
    return summary


def _scalar_metric(value: Any) -> float | None:
    if isinstance(value, torch.Tensor):
        if value.numel() == 0:
            return None
        return float(value.detach().float().mean().item())
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        return float(np.mean(value))
    if isinstance(value, (bool, int, float)):
        return float(value)
    return None


class ArtifactCheckpointCallback(BaseCallback):
    """Write ``training_metrics.jsonl`` and manifest-verified ``model_<it>.zip`` per training iteration."""

    def __init__(
        self,
        *,
        log_dir: str | Path,
        training_config: Mapping[str, Any],
        executor_action_contract: str,
        save_interval: int = 25,
        start_iteration: int = 0,
        iteration_timesteps: int | None = None,
        vec_normalize: VecNormalize | None = None,
        algorithm: str | None = None,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        if iteration_timesteps is not None and (
            isinstance(iteration_timesteps, bool) or not isinstance(iteration_timesteps, int) or iteration_timesteps < 1
        ):
            raise ValueError(f"iteration_timesteps must be a positive integer, got {iteration_timesteps!r}")
        self.log_dir = Path(log_dir)
        self.training_config = training_config
        self.executor_action_contract = executor_action_contract
        self.save_interval = int(save_interval)
        self.current_iteration = int(start_iteration)
        self.last_saved_iteration: int | None = None
        self.iteration_timesteps = iteration_timesteps
        self.vec_normalize = vec_normalize
        if algorithm is not None:
            normalized = str(algorithm).strip().upper()
            resolve_sb3_algorithm(normalized)
            self.algorithm: str | None = normalized
        else:
            self.algorithm = None
        self._iter_timesteps_start: int | None = None
        self._rollout_start: float | None = None
        self._learn_start: float | None = None
        self._iter_collection_s: float = 0.0
        self._iter_learning_s: float = 0.0
        self._completed_episodes = 0
        self._ep_metric_samples: dict[str, list[tuple[float, int]]] = {}

    def _on_training_start(self) -> None:
        actual_algo = _sb3_model_algorithm_name(self.model)
        if self.algorithm is not None and self.algorithm != actual_algo:
            raise ValueError(
                f"ArtifactCheckpointCallback algorithm {self.algorithm!r} does not match "
                f"model algorithm {actual_algo!r} ({type(self.model).__name__})"
            )
        self.algorithm = actual_algo
        if self.iteration_timesteps is not None and self._iter_timesteps_start is None:
            self._iter_timesteps_start = int(self.num_timesteps)

    def _on_rollout_start(self) -> None:
        now = time.perf_counter()
        if self._learn_start is not None:
            self._iter_learning_s += max(0.0, now - self._learn_start)
            self._learn_start = None
        self._rollout_start = now

    def _on_step(self) -> bool:
        dones = self.locals.get("dones")
        if dones is None:
            return True
        done_count = int(np.sum(dones))
        if done_count <= 0:
            return True
        self._completed_episodes += done_count
        base_env = self.training_env.unwrapped
        last_extras = getattr(base_env, "last_extras", None)
        if isinstance(last_extras, Mapping):
            ep = last_extras.get("episode")
            if isinstance(ep, Mapping):
                for key, raw_val in ep.items():
                    scalar = _scalar_metric(raw_val)
                    if scalar is not None and math.isfinite(scalar):
                        self._ep_metric_samples.setdefault(str(key), []).append((scalar, done_count))
        return True

    def _emit_iteration(self) -> None:
        episode_summary = _weighted_episode_summary(self._ep_metric_samples)
        for key, value in episode_summary.items():
            self.logger.record(f"episode/{key}", value)
        lr_schedule = getattr(self.model, "lr_schedule", None)
        if callable(lr_schedule):
            lr = float(lr_schedule(float(getattr(self.model, "_current_progress_remaining", 1.0))))
        else:
            lr = float(getattr(self.model, "learning_rate", 0.0))

        report = {
            "iteration": int(self.current_iteration),
            "completed_episodes": int(self._completed_episodes),
            "collection_s": self._iter_collection_s,
            "learning_s": self._iter_learning_s,
            "learning_rate": lr,
            "episode": episode_summary,
        }
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with (self.log_dir / "training_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(report, allow_nan=False) + "\n")

        if self.save_interval > 0 and self.current_iteration % self.save_interval == 0:
            save_sb3_checkpoint(
                self.model,
                self.log_dir / f"model_{self.current_iteration}.zip",
                training_config=self.training_config,
                executor_action_contract=self.executor_action_contract,
                vec_normalize=self.vec_normalize,
                algorithm=self.algorithm,
            )
        self.last_saved_iteration = self.current_iteration
        self.current_iteration += 1
        self._iter_collection_s = 0.0
        self._iter_learning_s = 0.0
        self._completed_episodes = 0
        self._ep_metric_samples.clear()

    def _on_rollout_end(self) -> None:
        now = time.perf_counter()
        if self._rollout_start is not None:
            self._iter_collection_s += max(0.0, now - self._rollout_start)
            self._rollout_start = None
        if self.iteration_timesteps is None:
            self._emit_iteration()
        else:
            assert self._iter_timesteps_start is not None
            while self.num_timesteps - self._iter_timesteps_start >= self.iteration_timesteps:
                self._emit_iteration()
                self._iter_timesteps_start += self.iteration_timesteps
        self._learn_start = time.perf_counter()

    def _on_training_end(self) -> None:
        if self._learn_start is not None:
            self._iter_learning_s += max(0.0, time.perf_counter() - self._learn_start)
            self._learn_start = None


def sb3_inference_policy(
    model: BaseAlgorithm,
    *,
    device: Any,
    vec_normalize: Mapping[str, Any] | VecNormalize | None = None,
    deterministic: bool = True,
    obs_key: str | None = None,
) -> Callable[[Any], torch.Tensor]:
    """Adapt a Stable-Baselines3 policy to accept pure Tensor / Mapping observations."""

    def _policy(obs: Any) -> torch.Tensor:
        obs_np = _to_numpy_obs(_extract_obs(obs, obs_key))
        if vec_normalize is not None:
            obs_np = normalize_obs_with_stats(obs_np, vec_normalize)
        actions_np, _ = model.predict(obs_np, deterministic=deterministic)
        return torch.as_tensor(np.ascontiguousarray(actions_np, dtype=np.float32), device=device, dtype=torch.float32)

    return _policy


__all__ = [
    "ArtifactCheckpointCallback",
    "SB3_ALGORITHMS",
    "SB3_TRAINABLE_ALGORITHMS",
    "Sb3VecEnvWrapper",
    "apply_vec_normalize_stats",
    "build_sb3_model",
    "build_sb3_ppo_kwargs",
    "build_sb3_sac_kwargs",
    "load_vec_normalize_stats",
    "normalize_obs_with_stats",
    "resolve_sb3_algorithm",
    "save_sb3_checkpoint",
    "save_vec_normalize_stats",
    "sb3_inference_policy",
    "sb3_train_gamma",
    "validate_and_load_sb3_checkpoint",
]

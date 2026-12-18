"""Resolved task configuration builders shared by RL entry points and tests."""

from __future__ import annotations

import math
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

from ufactory.config import ConfigError, load_runtime_config
from ufactory.robots.paths import robot_urdf
from ufactory.robots.registry import robot_cli_choices
from ufactory.training.env_protocol import SB3_ALGORITHMS, SB3_TRAINABLE_ALGORITHMS
from ufactory.training.pick_place_config import (
    PICK_PLACE_CONTROL,
    PICK_PLACE_ENV_VERSION,
    PICK_PLACE_NUM_ACTIONS,
    PICK_PLACE_NUM_OBS,
    SPAWN_XY_LOWER,
    SPAWN_XY_UPPER,
    validate_pick_place_contact_force_sensor_config,
)
from ufactory.training.reach_config import REACH_ENV_VERSION, REACH_SUCCESS_DISTANCE_M, effective_max_joint_delta_rad
from ufactory.training.recipe import load_training_recipe

PICK_PLACE_RL_ROBOTS = ("xarm6", "xarm6_1305")
REACH_RL_ROBOTS = tuple(robot_cli_choices())
# RL keeps the post-solve no-slip PGS pass off (noslip_iterations=5 slows a 512-env
# batch ~3.5x on an RTX 5090). Tangential contact stability is handled directly by
# the elliptic Signorini Newton solver configuration.
PICK_PLACE_RL_NOSLIP_ITERATIONS = 0


_PICK_PLACE_RUNTIME_OVERRIDES = frozenset(
    {
        "task.parameters.control_dt_s",
        "task.parameters.workspace_lower_m",
        "task.parameters.workspace_upper_m",
        "task.parameters.object_mass_kg",
        "gripper.damping",
        "gripper.frictionloss",
        "simulation.substeps",
        "simulation.constraint_solver",
        "simulation.solver_iterations",
        "simulation.friction_cone",
        "simulation.contact_resolution",
        "simulation.constraint_time_constant_s",
        "simulation.use_gjk_collision",
        "simulation.g2.speed_percent",
        "simulation.g2.force_percent",
    }
)
_PICK_PLACE_RECIPE_FIELDS = frozenset(
    {
        "task_name",
        "env_version",
        "num_envs",
        "num_obs",
        "num_actions",
        "control",
        "genesis_performance_mode",
        "high_fidelity",
        "action_scale",
        "action_clip",
        "gap_action_scale",
        "setpoint_leash_m",
        "pre_grasp_gap_m",
        "close_floor_gap_m",
        "reward_gamma",
        "place_clearance_m",
        "release_max_height_m",
        "press_limit_m",
        "near_table_m",
        "max_near_table_descent_m_s",
        "table_overload_margin_n",
        "place_success_dist_m",
        "drag_limit_m",
        "tilt_limit_deg",
        "success_hold_steps",
        "contact_force_sensor",
    }
)


def _validate_pick_place_runtime_overrides(config_path: str | Path | None) -> None:
    if config_path is None:
        return
    import yaml

    try:
        overlay = yaml.safe_load(Path(config_path).expanduser().read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"cannot read pick-place RL runtime configuration: {exc}") from exc
    if not isinstance(overlay, dict) or overlay.get("schema_version") != 1:
        raise ConfigError("pick-place RL runtime configuration requires schema_version 1")

    def validate(mapping: dict[str, Any], prefix: str = "") -> None:
        for key, value in mapping.items():
            if not prefix and key == "schema_version":
                continue
            field = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                if not any(allowed.startswith(field + ".") for allowed in _PICK_PLACE_RUNTIME_OVERRIDES):
                    raise ConfigError(f"unsupported pick-place RL runtime override: {field}")
                validate(value, field)
            elif field not in _PICK_PLACE_RUNTIME_OVERRIDES:
                raise ConfigError(f"unsupported pick-place RL runtime override: {field}")

    validate(overlay)


def load_pick_place_rl_runtime_config(robot: str, *, config_path: str | Path | None = None) -> Any:
    """Resolve the runtime configuration shared by pick-place RL training and evaluation."""

    _validate_pick_place_runtime_overrides(config_path)
    return load_runtime_config(
        robot,
        task="pick_place",
        config_path=config_path,
        overrides={
            "simulation.noslip_iterations": PICK_PLACE_RL_NOSLIP_ITERATIONS,
        },
    )


def _resolve_sb3_batch_size(total_rollout_steps: int, target_mini_batches: int) -> int:
    if total_rollout_steps < 1:
        raise ValueError("total_rollout_steps must be positive")
    target = max(1, total_rollout_steps // max(1, int(target_mini_batches)))
    while target > 1 and total_rollout_steps % target != 0:
        target -= 1
    return max(1, target)


_SB3_ACTIVATIONS = frozenset({"elu", "relu", "tanh", "silu", "gelu"})
_SB3_COMMON_KEYS = frozenset(
    {
        "algorithm",
        "n_steps",
        "batch_size",
        "activation",
        "log_std_init",
        "vec_normalize",
        "seed",
        "save_interval",
        "learning_rate",
        "gamma",
        "ent_coef",
        "multi_input",
    }
)
_SB3_PPO_ONLY_KEYS = frozenset(
    {
        "ppo",
        "num_mini_batches",
        "gae_lambda",
        "clip_range",
        "vf_coef",
        "max_grad_norm",
        "n_epochs",
        "target_kl",
    }
)
_SB3_SAC_ONLY_KEYS = frozenset(
    {
        "sac",
        "buffer_size",
        "learning_starts",
        "tau",
        "train_freq",
        "gradient_steps",
        "target_update_interval",
        "target_entropy",
        "use_sde",
        "sde_sample_freq",
        "use_sde_at_warmup",
        "n_critics",
        "net_arch",
        "share_features_extractor",
    }
)
_SB3_PPO_SUBKEYS = frozenset(
    {
        "learning_rate",
        "gamma",
        "gae_lambda",
        "clip_range",
        "ent_coef",
        "vf_coef",
        "max_grad_norm",
        "n_epochs",
        "target_kl",
    }
)
_SB3_SAC_SUBKEYS = frozenset(
    {
        "learning_rate",
        "buffer_size",
        "learning_starts",
        "batch_size",
        "tau",
        "gamma",
        "train_freq",
        "gradient_steps",
        "ent_coef",
        "target_update_interval",
        "target_entropy",
        "use_sde",
        "sde_sample_freq",
        "use_sde_at_warmup",
        "activation",
        "net_arch",
        "log_std_init",
        "n_critics",
        "share_features_extractor",
    }
)
_SB3_VEC_NORM_KEYS = frozenset({"norm_obs", "norm_reward", "clip_obs"})


def _require_int(value: Any, *, label: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {out}")
    return out


def _require_float(
    value: Any,
    *,
    label: str,
    minimum: float | None = None,
    exclusive_min: bool = False,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{label} must be finite, got {value!r}")
    if minimum is not None and (out <= minimum if exclusive_min else out < minimum):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"{label} must be {op} {minimum}, got {out}")
    if maximum is not None and out > maximum:
        raise ValueError(f"{label} must be <= {maximum}, got {out}")
    return out


def _require_bool(value: Any, *, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean, got {value!r}")
    return value


def _validate_sb3_activation(value: Any, *, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string, got {value!r}")
    act = value.strip().lower()
    if act not in _SB3_ACTIVATIONS:
        raise ValueError(f"unsupported activation {value!r}; expected one of {sorted(_SB3_ACTIVATIONS)}")
    return act


def _validate_positive_int_seq(value: Any, *, label: str) -> list[int]:
    if not isinstance(value, list | tuple) or not value:
        raise ValueError(f"{label} must be a non-empty list of positive integers, got {value!r}")
    return [_require_int(dim, label=label, minimum=1) for dim in value]


def _validate_sb3_sac_net_arch(
    value: Any,
    *,
    default_pi: list[int],
    default_qf: list[int],
) -> list[int] | dict[str, list[int]]:
    if value is None:
        return {"pi": list(default_pi), "qf": list(default_qf)}
    if isinstance(value, list | tuple):
        return _validate_positive_int_seq(value, label="SB3 SAC net_arch")
    if isinstance(value, Mapping):
        if set(value) != {"pi", "qf"}:
            raise ValueError(
                f"SB3 SAC dict net_arch must contain exactly keys ['pi', 'qf'], got {sorted(map(str, value))}"
            )
        return {
            "pi": _validate_positive_int_seq(value["pi"], label="SB3 SAC net_arch.pi"),
            "qf": _validate_positive_int_seq(value["qf"], label="SB3 SAC net_arch.qf"),
        }
    raise ValueError(f"SB3 SAC net_arch must be a list or {{'pi': ..., 'qf': ...}} mapping, got {value!r}")


def _validate_sb3_train_freq(value: Any, *, num_envs: int) -> int | list[Any]:
    if not isinstance(value, bool) and isinstance(value, int):
        if int(value) < 1:
            raise ValueError(f"SB3 SAC train_freq must be >= 1, got {value!r}")
        return int(value)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        freq = _require_int(value[0], label="SB3 SAC train_freq[0]", minimum=1)
        if not isinstance(value[1], str):
            raise ValueError(f"SB3 SAC train_freq[1] must be 'step' or 'episode', got {value[1]!r}")
        unit = value[1].strip().lower()
        if unit not in {"step", "episode"}:
            raise ValueError(f"SB3 SAC train_freq[1] must be 'step' or 'episode', got {value[1]!r}")
        if unit == "episode" and int(num_envs) > 1:
            raise ValueError("SB3 SAC episodic train_freq requires num_envs == 1")
        return [freq, unit]
    raise ValueError(f"SB3 SAC train_freq must be a positive int or [freq, 'step'|'episode'], got {value!r}")


def _validate_sb3_sac_ent_coef(value: Any) -> str | float:
    if isinstance(value, str):
        text = value.strip()
        if text == "auto":
            return text
        if text.startswith("auto_"):
            suffix = text[len("auto_") :]
            try:
                init_val = float(suffix)
            except ValueError as exc:
                raise ValueError(f"SB3 SAC ent_coef {value!r} has invalid auto scale") from exc
            if not math.isfinite(init_val) or init_val <= 0.0:
                raise ValueError(f"SB3 SAC ent_coef auto scale must be finite and > 0, got {value!r}")
            return text
        raise ValueError(f"SB3 SAC ent_coef string must be 'auto' or 'auto_<positive>', got {value!r}")
    return _require_float(value, label="SB3 SAC ent_coef", minimum=0.0)


def _validate_sb3_sac_target_entropy(value: Any) -> str | float:
    if isinstance(value, str):
        text = value.strip()
        if text != "auto":
            raise ValueError(f"SB3 SAC target_entropy string must be 'auto', got {value!r}")
        return text
    return _require_float(value, label="SB3 SAC target_entropy")


def _normalize_sb3_algorithm_for_recipe(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"unsupported SB3 algorithm {raw!r}; expected one of {SB3_TRAINABLE_ALGORITHMS}")
    algorithm = raw.strip().upper()
    if algorithm not in SB3_TRAINABLE_ALGORITHMS:
        if algorithm in SB3_ALGORITHMS:
            raise ValueError(
                f"SB3 algorithm {algorithm!r} is not supported by build_sb3_train_config "
                f"(supported: {SB3_TRAINABLE_ALGORITHMS}); use Sb3VecEnvWrapper directly for custom algorithms"
            )
        raise ValueError(f"unsupported SB3 algorithm {raw!r}; expected one of {SB3_TRAINABLE_ALGORITHMS}")
    return algorithm


def build_train_config(
    recipe_path: str | Path,
    *,
    experiment_name: str,
    max_iterations: int,
) -> dict[str, Any]:
    """Resolve RSL-RL PPO settings with command-line run settings taking precedence."""

    train_cfg: dict[str, Any] = deepcopy(load_training_recipe(recipe_path)["train"])
    train_cfg.pop("sb3", None)
    train_cfg["runner"]["experiment_name"] = experiment_name
    train_cfg["runner"]["max_iterations"] = int(max_iterations)
    return train_cfg


def build_sb3_train_config(
    recipe_path: str | Path,
    *,
    experiment_name: str,
    max_iterations: int,
    num_envs: int,
    seed: int | None = None,
) -> dict[str, Any]:
    """Resolve Stable-Baselines3 PPO or SAC settings from a strict training recipe."""

    _require_int(num_envs, label="num_envs", minimum=1)
    _require_int(max_iterations, label="max_iterations", minimum=1)
    raw_train: dict[str, Any] = deepcopy(load_training_recipe(recipe_path)["train"])
    raw_sb3 = raw_train.pop("sb3", None)
    if raw_sb3 is None:
        sb3_override: dict[str, Any] = {}
    elif isinstance(raw_sb3, dict):
        sb3_override = deepcopy(raw_sb3)
    else:
        raise ValueError("recipe train.sb3 must be a mapping when present")

    alg = raw_train.get("algorithm", {})
    actor = raw_train.get("actor", {})
    critic = raw_train.get("critic", {})
    runner = raw_train.get("runner", {})

    algorithm = _normalize_sb3_algorithm_for_recipe(sb3_override.get("algorithm", "PPO"))
    allowed_sb3_keys = _SB3_COMMON_KEYS | (_SB3_PPO_ONLY_KEYS if algorithm == "PPO" else _SB3_SAC_ONLY_KEYS)
    unsupported_sb3_keys = sorted(set(sb3_override) - allowed_sb3_keys)
    if unsupported_sb3_keys:
        raise ValueError(f"unsupported recipe train.sb3 fields for {algorithm}: {', '.join(unsupported_sb3_keys)}")

    n_steps = _require_int(
        sb3_override.get("n_steps", raw_train.get("num_steps_per_env", 24)),
        label="SB3 n_steps",
        minimum=1,
    )
    save_interval = _require_int(
        sb3_override.get("save_interval", raw_train.get("save_interval", 25)),
        label="SB3 save_interval",
        minimum=0,
    )
    total_rollout_steps = int(num_envs) * n_steps

    pi_dims = _validate_positive_int_seq(actor.get("hidden_dims", [256, 256]), label="actor hidden_dims")
    vf_dims = _validate_positive_int_seq(critic.get("hidden_dims", pi_dims), label="critic hidden_dims")

    raw_vec_norm = sb3_override.get("vec_normalize")
    if raw_vec_norm is None:
        vec_norm_override: dict[str, Any] = {}
    elif isinstance(raw_vec_norm, dict):
        vec_norm_override = raw_vec_norm
    else:
        raise ValueError("recipe train.sb3.vec_normalize must be a mapping when present")
    unsupported_vec_keys = sorted(set(vec_norm_override) - _SB3_VEC_NORM_KEYS)
    if unsupported_vec_keys:
        raise ValueError(f"unsupported recipe train.sb3.vec_normalize fields: {', '.join(unsupported_vec_keys)}")
    vec_normalize = {
        "norm_obs": _require_bool(
            vec_norm_override.get("norm_obs", actor.get("obs_normalization", False)),
            label="SB3 vec_normalize.norm_obs",
        ),
        "norm_reward": _require_bool(
            vec_norm_override.get("norm_reward", False),
            label="SB3 vec_normalize.norm_reward",
        ),
        "clip_obs": _require_float(
            vec_norm_override.get("clip_obs", 10.0),
            label="SB3 vec_normalize.clip_obs",
            minimum=0.0,
            exclusive_min=True,
        ),
    }

    resolved_seed = _require_int(
        seed if seed is not None else sb3_override.get("seed", raw_train.get("seed", 0)),
        label="SB3 seed",
    )
    base_cfg: dict[str, Any] = {
        "framework": "sb3",
        "algorithm": algorithm,
        "experiment_name": str(experiment_name),
        "max_iterations": int(max_iterations),
        "save_interval": save_interval,
        "early_stop_evaluations": _require_int(
            runner.get("early_stop_evaluations", 2),
            label="early_stop_evaluations",
            minimum=0,
        ),
        "seed": resolved_seed,
        "n_steps": n_steps,
    }
    if "multi_input" in sb3_override:
        base_cfg["multi_input"] = _require_bool(sb3_override["multi_input"], label="SB3 multi_input")

    if algorithm == "PPO":
        raw_ppo = sb3_override.get("ppo")
        if raw_ppo is None:
            ppo_override: dict[str, Any] = {}
        elif isinstance(raw_ppo, dict):
            ppo_override = deepcopy(raw_ppo)
        else:
            raise ValueError("recipe train.sb3.ppo must be a mapping when present")
        unsupported_ppo = sorted(set(ppo_override) - _SB3_PPO_SUBKEYS)
        if unsupported_ppo:
            raise ValueError(f"unsupported recipe train.sb3.ppo fields: {', '.join(unsupported_ppo)}")

        num_mini_batches = _require_int(
            sb3_override.get("num_mini_batches", alg.get("num_mini_batches", 4)),
            label="SB3 num_mini_batches",
            minimum=1,
        )
        requested_batch = sb3_override.get("batch_size")
        if requested_batch is not None:
            req_batch = _require_int(requested_batch, label="SB3 PPO batch_size", minimum=1)
            if total_rollout_steps >= req_batch and total_rollout_steps % req_batch == 0:
                batch_size = req_batch
            else:
                batch_size = _resolve_sb3_batch_size(total_rollout_steps, num_mini_batches)
        else:
            batch_size = _resolve_sb3_batch_size(total_rollout_steps, num_mini_batches)

        activation = _validate_sb3_activation(
            sb3_override.get("activation", actor.get("activation", "elu")),
            label="SB3 PPO activation",
        )
        dist_cfg = actor.get("distribution_cfg", {})
        default_log_std = math.log(float(dist_cfg["init_std"])) if "init_std" in dist_cfg else -0.5
        log_std_init = _require_float(
            sb3_override.get("log_std_init", default_log_std),
            label="SB3 PPO log_std_init",
        )

        schedule = str(alg.get("schedule", "fixed")).lower()
        default_target_kl = None if schedule == "fixed" else alg.get("desired_kl")
        raw_target_kl = ppo_override.get("target_kl", sb3_override.get("target_kl", default_target_kl))
        target_kl = (
            None
            if raw_target_kl is None
            else _require_float(raw_target_kl, label="SB3 PPO target_kl", minimum=0.0, exclusive_min=True)
        )

        base_cfg.update(
            {
                "num_mini_batches": num_mini_batches,
                "batch_size": batch_size,
                "total_timesteps": int(max_iterations) * total_rollout_steps,
                "vec_normalize": vec_normalize,
                "policy_kwargs": {
                    "activation": activation,
                    "net_arch": {"pi": pi_dims, "vf": vf_dims},
                    "log_std_init": log_std_init,
                },
                "ppo": {
                    "learning_rate": _require_float(
                        ppo_override.get(
                            "learning_rate", sb3_override.get("learning_rate", alg.get("learning_rate", 3e-4))
                        ),
                        label="SB3 PPO learning_rate",
                        minimum=0.0,
                        exclusive_min=True,
                    ),
                    "gamma": _require_float(
                        ppo_override.get("gamma", sb3_override.get("gamma", alg.get("gamma", 0.99))),
                        label="SB3 PPO gamma",
                        minimum=0.0,
                        exclusive_min=True,
                        maximum=1.0,
                    ),
                    "gae_lambda": _require_float(
                        ppo_override.get("gae_lambda", sb3_override.get("gae_lambda", alg.get("lam", 0.95))),
                        label="SB3 PPO gae_lambda",
                        minimum=0.0,
                        maximum=1.0,
                    ),
                    "clip_range": _require_float(
                        ppo_override.get("clip_range", sb3_override.get("clip_range", alg.get("clip_param", 0.2))),
                        label="SB3 PPO clip_range",
                        minimum=0.0,
                        exclusive_min=True,
                    ),
                    "ent_coef": _require_float(
                        ppo_override.get("ent_coef", sb3_override.get("ent_coef", alg.get("entropy_coef", 0.0))),
                        label="SB3 PPO ent_coef",
                        minimum=0.0,
                    ),
                    "vf_coef": _require_float(
                        ppo_override.get("vf_coef", sb3_override.get("vf_coef", alg.get("value_loss_coef", 0.5))),
                        label="SB3 PPO vf_coef",
                        minimum=0.0,
                    ),
                    "max_grad_norm": _require_float(
                        ppo_override.get(
                            "max_grad_norm", sb3_override.get("max_grad_norm", alg.get("max_grad_norm", 0.5))
                        ),
                        label="SB3 PPO max_grad_norm",
                        minimum=0.0,
                    ),
                    "n_epochs": _require_int(
                        ppo_override.get("n_epochs", sb3_override.get("n_epochs", alg.get("num_learning_epochs", 5))),
                        label="SB3 PPO n_epochs",
                        minimum=1,
                    ),
                    "target_kl": target_kl,
                },
            }
        )
        return base_cfg

    raw_sac = sb3_override.get("sac")
    if raw_sac is None:
        sac_override: dict[str, Any] = {}
    elif isinstance(raw_sac, dict):
        sac_override = deepcopy(raw_sac)
    else:
        raise ValueError("recipe train.sb3.sac must be a mapping when present")
    unsupported_sac = sorted(set(sac_override) - _SB3_SAC_SUBKEYS)
    if unsupported_sac:
        raise ValueError(f"unsupported recipe train.sb3.sac fields: {', '.join(unsupported_sac)}")

    def _sac_pick(key: str, default: Any) -> Any:
        if key in sac_override:
            return sac_override[key]
        if key in sb3_override:
            return sb3_override[key]
        return default

    sac_batch_size = _require_int(_sac_pick("batch_size", 256), label="SB3 SAC batch_size", minimum=1)
    sac_activation = _validate_sb3_activation(
        _sac_pick("activation", actor.get("activation", "elu")),
        label="SB3 SAC activation",
    )
    sac_net_arch = _validate_sb3_sac_net_arch(
        _sac_pick("net_arch", None),
        default_pi=pi_dims,
        default_qf=vf_dims,
    )
    sac_log_std_init = _require_float(_sac_pick("log_std_init", -3.0), label="SB3 SAC log_std_init")
    sac_n_critics = _require_int(_sac_pick("n_critics", 2), label="SB3 SAC n_critics", minimum=1)
    sac_policy_kwargs: dict[str, Any] = {
        "activation": sac_activation,
        "net_arch": sac_net_arch,
        "log_std_init": sac_log_std_init,
        "n_critics": sac_n_critics,
    }
    raw_share = _sac_pick("share_features_extractor", None)
    if raw_share is not None:
        sac_policy_kwargs["share_features_extractor"] = _require_bool(
            raw_share,
            label="SB3 SAC share_features_extractor",
        )

    sde_sample_freq = _require_int(_sac_pick("sde_sample_freq", -1), label="SB3 SAC sde_sample_freq", minimum=-1)
    if sde_sample_freq == 0:
        raise ValueError("SB3 SAC sde_sample_freq cannot be 0; use -1 or a positive integer")

    base_cfg.update(
        {
            "batch_size": sac_batch_size,
            "total_timesteps": int(max_iterations) * total_rollout_steps,
            "vec_normalize": vec_normalize,
            "policy_kwargs": sac_policy_kwargs,
            "sac": {
                "learning_rate": _require_float(
                    _sac_pick("learning_rate", alg.get("learning_rate", 3e-4)),
                    label="SB3 SAC learning_rate",
                    minimum=0.0,
                    exclusive_min=True,
                ),
                "buffer_size": _require_int(
                    _sac_pick("buffer_size", 1_000_000),
                    label="SB3 SAC buffer_size",
                    minimum=1,
                ),
                "learning_starts": _require_int(
                    _sac_pick("learning_starts", 100),
                    label="SB3 SAC learning_starts",
                    minimum=0,
                ),
                "batch_size": sac_batch_size,
                "tau": _require_float(
                    _sac_pick("tau", 0.005),
                    label="SB3 SAC tau",
                    minimum=0.0,
                    exclusive_min=True,
                    maximum=1.0,
                ),
                "gamma": _require_float(
                    _sac_pick("gamma", alg.get("gamma", 0.99)),
                    label="SB3 SAC gamma",
                    minimum=0.0,
                    exclusive_min=True,
                    maximum=1.0,
                ),
                "train_freq": _validate_sb3_train_freq(_sac_pick("train_freq", 1), num_envs=int(num_envs)),
                "gradient_steps": _require_int(
                    _sac_pick("gradient_steps", 1),
                    label="SB3 SAC gradient_steps",
                    minimum=-1,
                ),
                "ent_coef": _validate_sb3_sac_ent_coef(_sac_pick("ent_coef", "auto")),
                "target_update_interval": _require_int(
                    _sac_pick("target_update_interval", 1),
                    label="SB3 SAC target_update_interval",
                    minimum=1,
                ),
                "target_entropy": _validate_sb3_sac_target_entropy(_sac_pick("target_entropy", "auto")),
                "use_sde": _require_bool(_sac_pick("use_sde", False), label="SB3 SAC use_sde"),
                "sde_sample_freq": sde_sample_freq,
                "use_sde_at_warmup": _require_bool(
                    _sac_pick("use_sde_at_warmup", False),
                    label="SB3 SAC use_sde_at_warmup",
                ),
            },
        }
    )
    return base_cfg


def build_pick_place_task_configs(
    robot: str,
    *,
    recipe_path: str | Path,
    runtime_config_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve the retained xArm6 + Gripper G2 pick-place RL task."""

    from ufactory.simulation import G2_PHYSICS_PROFILE
    from ufactory.simulation.g2_model import g2_physics_summary

    if robot not in PICK_PLACE_RL_ROBOTS:
        raise ValueError("the pick-place RL environment supports only xArm6 + Gripper G2")
    config = load_pick_place_rl_runtime_config(robot, config_path=runtime_config_path)
    if config.gripper is None or config.gripper.adapter != "g2":
        raise ValueError("the pick-place RL environment requires Gripper G2")
    params = config.task.parameters
    recipe = load_training_recipe(recipe_path)
    env_cfg = deepcopy(recipe["environment"])
    unsupported = sorted(set(env_cfg) - _PICK_PLACE_RECIPE_FIELDS)
    if unsupported:
        raise ValueError(f"unsupported pick-place RL environment fields: {', '.join(unsupported)}")
    if env_cfg.get("task_name", "pick_place") != "pick_place" or (
        env_cfg.get("env_version"),
        env_cfg.get("num_obs"),
        env_cfg.get("num_actions"),
        env_cfg.get("control"),
    ) != (PICK_PLACE_ENV_VERSION, PICK_PLACE_NUM_OBS, PICK_PLACE_NUM_ACTIONS, PICK_PLACE_CONTROL):
        raise ValueError(
            f"pick-place v{PICK_PLACE_ENV_VERSION} requires 70 observations and 4 continuous command increments"
        )
    env_cfg["task_name"] = "pick_place"
    sensor_cfg = validate_pick_place_contact_force_sensor_config(
        env_cfg.get("contact_force_sensor"),
        ctrl_dt=float(params["control_dt_s"]),
    )
    if sensor_cfg:
        env_cfg["contact_force_sensor"] = sensor_cfg
    else:
        env_cfg.pop("contact_force_sensor", None)
    if float(env_cfg.get("reward_gamma", 0.995)) != float(recipe["train"]["algorithm"]["gamma"]):
        raise ValueError("pick-place reward_gamma must match PPO gamma for potential shaping")
    sb3_cfg = recipe["train"].get("sb3")
    if isinstance(sb3_cfg, dict):
        sb3_algo = str(sb3_cfg.get("algorithm", "PPO")).strip().upper()
        algo_cfg = sb3_cfg.get("ppo") if sb3_algo == "PPO" else (sb3_cfg.get("sac") if sb3_algo == "SAC" else None)
        sb3_gamma = algo_cfg.get("gamma", sb3_cfg.get("gamma")) if isinstance(algo_cfg, dict) else sb3_cfg.get("gamma")
        if sb3_gamma is not None and float(env_cfg.get("reward_gamma", 0.995)) != float(sb3_gamma):
            raise ValueError(f"pick-place reward_gamma must match SB3 {sb3_algo} gamma for potential shaping")
    for key in ("place_clearance_m", "release_max_height_m", "press_limit_m"):
        if float(env_cfg.get(key, 0.0)) <= 0.0:
            raise ValueError(f"pick-place v{PICK_PLACE_ENV_VERSION} requires positive {key}")
    env_cfg.update(
        {
            "runtime_config_sha256": config.sha256,
            "physics_profile": G2_PHYSICS_PROFILE,
            "g2": {
                "speed_percent": config.simulation.g2.speed_percent,
                "force_percent": config.simulation.g2.force_percent,
            },
            "g2_physics": g2_physics_summary(simulation=config.simulation, rate_hz=float(config.simulation.rate_hz)),
            "episode_length_s": float(params["episode_length_s"]),
            "ctrl_dt": float(params["control_dt_s"]),
            "sim_rate_hz": float(config.simulation.rate_hz),
            "spawn_xy_lower": list(SPAWN_XY_LOWER),
            "spawn_xy_upper": list(SPAWN_XY_UPPER),
            "workspace_lower": list(params["workspace_lower_m"]),
            "workspace_upper": list(params["workspace_upper_m"]),
            "substeps": int(config.simulation.substeps),
            "constraint_solver": config.simulation.constraint_solver,
            "solver_iterations": config.simulation.solver_iterations,
            "noslip_iterations": config.simulation.noslip_iterations,
            "friction_cone": config.simulation.friction_cone,
            "contact_resolution": config.simulation.contact_resolution,
            "constraint_time_constant_s": config.simulation.constraint_time_constant_s,
            "use_gjk_collision": config.simulation.use_gjk_collision,
            "obj_mass_kg": float(params["object_mass_kg"]),
        }
    )
    robot_cfg = {
        "gripper_damping": config.gripper.damping,
        "gripper_frictionloss": config.gripper.frictionloss,
    }
    return env_cfg, deepcopy(recipe["reward"]), robot_cfg


def build_reach_task_configs(
    robot: str,
    *,
    recipe_path: str | Path,
    runtime_config_path: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Resolve the bare-arm reach task for any supported UFACTORY robot."""

    if robot not in REACH_RL_ROBOTS:
        raise ValueError(f"unsupported reach RL robot {robot!r}; expected one of {REACH_RL_ROBOTS}")
    config = load_runtime_config(robot, task="reach", config_path=runtime_config_path)
    params = config.task.parameters
    if float(params["success_distance_m"]) != REACH_SUCCESS_DISTANCE_M:
        raise ValueError("reach success_distance_m must be 0.005 (5 mm)")
    recipe = load_training_recipe(recipe_path)
    env_cfg = deepcopy(recipe["environment"])
    ctrl_dt = float(params["control_dt_s"])
    action_scale = float(params["action_scale_rad"])
    action_clip = float(params["action_clip"])
    servo_speed = float(params["servo_speed_rad_s"])
    max_joint_delta = effective_max_joint_delta_rad(
        action_scale=action_scale,
        action_clip=action_clip,
        ctrl_dt=ctrl_dt,
        servo_speed_rad_s=servo_speed,
    )
    num_obs = int(config.robot.dof) * 3 + 6
    num_actions = int(config.robot.dof)
    if "num_obs" in env_cfg and int(env_cfg["num_obs"]) != num_obs:
        raise ValueError(f"reach recipe num_obs must be {num_obs}, got {env_cfg['num_obs']}")
    if "num_actions" in env_cfg and int(env_cfg["num_actions"]) != num_actions:
        raise ValueError(f"reach recipe num_actions must be {num_actions}, got {env_cfg['num_actions']}")
    env_cfg.update(
        {
            "task_name": "reach",
            "env_version": REACH_ENV_VERSION,
            "num_obs": num_obs,
            "num_actions": num_actions,
            "runtime_config_sha256": config.sha256,
            "episode_length_s": float(params["episode_length_s"]),
            "ctrl_dt": ctrl_dt,
            "sim_rate_hz": float(config.simulation.rate_hz),
            "success_distance_m": float(params["success_distance_m"]),
            "action_scale": action_scale,
            "action_clip": action_clip,
            "servo_speed_rad_s": servo_speed,
            "max_joint_delta_rad": max_joint_delta,
            "target_pos_lower": list(params["target_position_lower_m"]),
            "target_pos_upper": list(params["target_position_upper_m"]),
            "substeps": int(config.simulation.substeps),
            "constraint_solver": config.simulation.constraint_solver,
            "solver_iterations": config.simulation.solver_iterations,
            "noslip_iterations": config.simulation.noslip_iterations,
            "friction_cone": config.simulation.friction_cone,
            "contact_resolution": config.simulation.contact_resolution,
            "constraint_time_constant_s": config.simulation.constraint_time_constant_s,
            "use_gjk_collision": config.simulation.use_gjk_collision,
        }
    )
    joint_dyn = config.arm.resolve_joint_dynamics()
    robot_cfg: dict[str, Any] = {
        "robot_key": config.robot.key,
        "urdf_path": robot_urdf(config.robot.key, config.robot.urdf, ft_sensor=config.robot.ft_sensor),
        "base_pos": [0.0, 0.0, 0.0],
        "ee_link_name": config.robot.ee_link,
        "joint_names": list(config.robot.joint_names),
        "default_qpos": list(config.arm.default_qpos_rad),
        "kp": list(config.arm.kp),
        "kv": list(config.arm.kv),
        "force_lower": list(config.arm.force_lower_nm),
        "force_upper": list(config.arm.force_upper_nm),
        "dynamics_profile": config.arm.dynamics_profile,
    }
    if joint_dyn is not None:
        robot_cfg["armature"] = list(joint_dyn.armature)
        robot_cfg["damping"] = list(joint_dyn.damping)
        robot_cfg["frictionloss"] = list(joint_dyn.frictionloss)
    return env_cfg, deepcopy(recipe["reward"]), robot_cfg

"""Framework adapter tests for RSL-RL and Stable-Baselines3 over pure-Tensor batched envs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ufactory.training import (
    TERMINAL_OBS_ENV_IDS_KEY,
    TERMINAL_OBSERVATIONS_KEY,
    ArtifactError,
    BatchedEnvProtocol,
    load_training_config,
    validate_and_load_rsl_checkpoint,
    wrap_vec_env,
    write_training_config,
)


class _SyntheticBatchedEnv:
    """Pure PyTorch batched environment implementing ``BatchedEnvProtocol`` without Genesis."""

    def __init__(
        self,
        *,
        num_envs: int = 4,
        obs_dim: int = 6,
        action_dim: int = 3,
        max_steps: int = 4,
        dict_obs: bool = False,
        privileged_obs: bool = False,
        finite_horizon_timeout: bool = False,
        action_bounds: tuple[Any, Any] = (-1.0, 1.0),
    ) -> None:
        self.num_envs = num_envs
        self.num_obs = obs_dim
        self.num_actions = action_dim
        self.max_episode_length = max_steps
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.int64)
        self.device = torch.device("cpu")
        self.cfg: dict[str, Any] = {"num_envs": num_envs}
        self.action_bounds = action_bounds
        self.render_mode = None
        self._dict_obs = dict_obs
        self._privileged_obs = privileged_obs
        self._finite_horizon_timeout = finite_horizon_timeout
        self.num_privileged_obs = obs_dim + 2 if privileged_obs else None
        self._state = torch.zeros(num_envs, obs_dim, dtype=torch.float32)
        self._target = torch.full((num_envs, obs_dim), 0.5, dtype=torch.float32)
        self.extras: dict[str, Any] = {}
        self.closed = False

    def _format_obs(self, state: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        if not self._dict_obs:
            return state
        return {
            "policy": state,
            "aux": state[:, :2],
        }

    def get_observations(self) -> torch.Tensor | dict[str, torch.Tensor]:
        return self._format_obs(self._state.clone())

    def get_privileged_observations(self) -> torch.Tensor | None:
        if not self._privileged_obs:
            return None
        return torch.cat([self._state, torch.ones(self.num_envs, 2)], dim=-1)

    def reset(self) -> tuple[Any, dict[str, Any]]:
        self._state.zero_()
        self.episode_length_buf.zero_()
        self.extras = {}
        return self.get_observations(), self.extras

    def step(self, actions: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        self.episode_length_buf += 1
        self._state[:, : self.num_actions] += 0.25 * actions.clamp(-1.0, 1.0)
        dist = torch.linalg.norm(self._state - self._target, dim=-1)
        rewards = -dist
        success = dist < 0.15
        timeout = self.episode_length_buf >= self.max_episode_length
        if self._finite_horizon_timeout:
            terminated = success | timeout
            truncated = torch.zeros_like(timeout, dtype=torch.bool)
        else:
            terminated = success
            truncated = timeout & ~success

        dones = terminated | truncated
        extras: dict[str, Any] = {"episode": {}}
        if dones.any():
            done_idx = dones.nonzero(as_tuple=False).flatten()
            pre_reset_obs = self.get_observations()
            if isinstance(pre_reset_obs, dict):
                extras[TERMINAL_OBSERVATIONS_KEY] = {k: v[done_idx].detach().clone() for k, v in pre_reset_obs.items()}
            else:
                extras[TERMINAL_OBSERVATIONS_KEY] = pre_reset_obs[done_idx].detach().clone()
            extras[TERMINAL_OBS_ENV_IDS_KEY] = done_idx.detach().clone()
            extras["episode"] = {
                "success_rate": success[done_idx].float(),
                "collision_failed": torch.zeros(len(done_idx)),
                "press_failed": torch.zeros(len(done_idx)),
            }
            self._state[done_idx] = 0.0
            self.episode_length_buf[done_idx] = 0
        self.extras = extras
        return self.get_observations(), rewards, terminated, truncated, extras

    def training_state_dict(self) -> dict[str, Any]:
        return {"episode_length_buf": self.episode_length_buf.clone()}

    def load_training_state_dict(self, state: dict[str, Any]) -> None:
        self.episode_length_buf.copy_(state["episode_length_buf"])

    def close(self) -> None:
        self.closed = True


def _training_config(
    tmp_path: Path, *, obs_dim: int = 6, action_dim: int = 3, algorithm: str = "PPO"
) -> dict[str, Any]:
    cfg_path = tmp_path / f"config_{algorithm.lower()}.yaml"
    write_training_config(
        cfg_path,
        task="reach",
        robot_key="xarm6_1305",
        env={
            "task_name": "reach",
            "env_version": 3,
            "num_obs": obs_dim,
            "num_actions": action_dim,
            "success_distance_m": 0.005,
        },
        reward={},
        robot={"joint_names": [f"joint{i}" for i in range(1, action_dim + 1)]},
        train={"framework": "sb3", "algorithm": algorithm, "seed": 1},
    )
    return load_training_config(cfg_path)


def test_rsl_rl_wrapper_semantics_and_on_policy_runner(tmp_path: Path) -> None:
    import json

    pytest.importorskip("rsl_rl")
    from rsl_rl.env import VecEnv as RslVecEnv

    from ufactory.training.rsl_rl import RslRlVecEnvWrapper, rsl_rl_inference_policy
    from ufactory.training.runner import ArtifactOnPolicyRunner

    env = _SyntheticBatchedEnv(num_envs=4, obs_dim=6, action_dim=3, max_steps=2, privileged_obs=True)
    assert isinstance(env, BatchedEnvProtocol)
    wrapped = wrap_vec_env(env, "rsl_rl")
    assert isinstance(wrapped, RslRlVecEnvWrapper)
    assert isinstance(wrapped, RslVecEnv)
    assert wrapped.unwrapped is env

    obs_td = wrapped.get_observations()
    assert set(obs_td.keys()) == {"policy", "critic"}
    assert obs_td["policy"].shape == (4, 6)
    assert obs_td["critic"].shape == (4, 8)

    wrapped.episode_length_buf = torch.tensor([1, 0, 1, 0])
    assert env.episode_length_buf.tolist() == [1, 0, 1, 0]

    _obs, _rew, dones, extras = wrapped.step(torch.zeros(4, 3))
    assert dones.tolist() == [True, False, True, False]
    assert extras["time_outs"].tolist() == [1.0, 0.0, 1.0, 0.0]

    finite_env = _SyntheticBatchedEnv(num_envs=4, obs_dim=6, action_dim=3, max_steps=1, finite_horizon_timeout=True)
    finite_wrapped = RslRlVecEnvWrapper(finite_env)
    _obs2, _rew2, dones2, extras2 = finite_wrapped.step(torch.zeros(4, 3))
    assert dones2.tolist() == [True] * 4
    assert extras2["time_outs"].tolist() == [0.0] * 4

    train_cfg = {
        "seed": 1,
        "num_steps_per_env": 4,
        "save_interval": 1,
        "logger": "tensorboard",
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "actor": {
            "class_name": "MLPModel",
            "hidden_dims": [16],
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
                "init_std": 0.5,
                "std_type": "scalar",
            },
        },
        "critic": {"class_name": "MLPModel", "hidden_dims": [16], "activation": "elu", "obs_normalization": True},
        "algorithm": {
            "class_name": "PPO",
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.0,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 1e-3,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 1,
            "num_mini_batches": 2,
            "schedule": "fixed",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
            "rnd_cfg": None,
            "symmetry_cfg": None,
        },
        "runner": {
            "experiment_name": "test",
            "max_iterations": 2,
            "log_interval": 1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
        },
    }
    rsl_dir = tmp_path / "rsl_run"
    rsl_cfg_path = tmp_path / "config_rsl.yaml"
    write_training_config(
        rsl_cfg_path,
        task="reach",
        robot_key="xarm6_1305",
        env={
            "task_name": "reach",
            "env_version": 3,
            "num_obs": 6,
            "num_actions": 3,
            "success_distance_m": 0.005,
        },
        reward={},
        robot={"joint_names": ["joint1", "joint2", "joint3"]},
        train={"framework": "rsl_rl", "algorithm": {"class_name": "PPO"}, "seed": 1},
    )
    rsl_training_cfg = load_training_config(rsl_cfg_path)
    runner = ArtifactOnPolicyRunner(
        wrapped,
        train_cfg,
        log_dir=str(rsl_dir),
        device="cpu",
        executor_action_contract="normalized_joint_position_delta",
    )
    runner.checkpoint_training_config = rsl_training_cfg
    runner.checkpoint_env = env
    runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
    metrics_lines = (rsl_dir / "training_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metrics_lines) == 2
    for line in metrics_lines:
        row = json.loads(line)
        assert {"iteration", "action_std", "loss", "episode"} <= set(row)
    assert (rsl_dir / "model_1.pt").is_file()
    assert (rsl_dir / "model_1.checkpoint_meta.json").is_file()
    saved, _loaded_cfg, _meta = validate_and_load_rsl_checkpoint(rsl_dir / "model_1.pt", rsl_cfg_path)
    assert "episode_length_buf" in saved["infos"]["ufactory_env_state"]
    actor = rsl_rl_inference_policy(runner.get_inference_policy(device="cpu"))
    act = actor(env.get_observations())
    assert act.shape == (4, 3)


def test_sb3_wrapper_spaces_terminal_obs_ppo_sac_and_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("stable_baselines3")
    from gymnasium import spaces
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import VecEnv, VecMonitor, VecNormalize

    from ufactory.training.sb3 import (
        ArtifactCheckpointCallback,
        Sb3VecEnvWrapper,
        apply_vec_normalize_stats,
        build_sb3_model,
        build_sb3_ppo_kwargs,
        load_vec_normalize_stats,
        save_sb3_checkpoint,
        sb3_inference_policy,
        sb3_train_gamma,
        validate_and_load_sb3_checkpoint,
    )

    env = _SyntheticBatchedEnv(num_envs=4, obs_dim=6, action_dim=3, max_steps=2, finite_horizon_timeout=False)
    sb3_env = wrap_vec_env(env, "sb3", randomize_initial_episode_length=True)
    assert isinstance(sb3_env, Sb3VecEnvWrapper)
    assert isinstance(sb3_env, VecEnv)
    assert isinstance(sb3_env.observation_space, spaces.Box)
    assert isinstance(sb3_env.action_space, spaces.Box)
    assert np.all(sb3_env.action_space.low == -1.0)
    assert np.all(sb3_env.action_space.high == 1.0)

    first_reset = sb3_env.reset()
    assert first_reset.shape == (4, 6)
    assert not sb3_env._randomize_initial_ep_len_pending
    sb3_env.reset()
    assert env.episode_length_buf.tolist() == [0, 0, 0, 0]

    env.episode_length_buf[:] = torch.tensor([1, 0, 1, 0])
    obs, _rewards, dones, infos = sb3_env.step(np.ones((4, 3), dtype=np.float32))
    assert dones.tolist() == [True, False, True, False]
    assert infos[0]["TimeLimit.truncated"] is True
    assert "terminal_observation" in infos[0]
    assert not np.allclose(infos[0]["terminal_observation"], obs[0])
    assert infos[0]["episode"]["l"] == 1
    assert infos[1] == {}

    # Dict observations and obs_key projection
    dict_env = _SyntheticBatchedEnv(num_envs=2, obs_dim=6, action_dim=3, dict_obs=True)
    dict_sb3 = Sb3VecEnvWrapper(dict_env)
    assert isinstance(dict_sb3.observation_space, spaces.Dict)
    dict_obs = dict_sb3.reset()
    assert set(dict_obs) == {"policy", "aux"}
    keyed_sb3 = Sb3VecEnvWrapper(dict_env, obs_key="policy")
    assert isinstance(keyed_sb3.observation_space, spaces.Box)

    # Real SB3 PPO (via build_sb3_model) + VecNormalize + VecMonitor + ArtifactCheckpointCallback + JSON stats
    training_cfg = _training_config(tmp_path)
    ppo_train_cfg = {
        "framework": "sb3",
        "algorithm": "PPO",
        "seed": 1,
        "n_steps": 4,
        "batch_size": 8,
        "num_mini_batches": 2,
        "policy_kwargs": {"activation": "elu", "net_arch": [16]},
        "ppo": {
            "learning_rate": 3e-4,
            "n_epochs": 1,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_range": 0.2,
            "ent_coef": 0.0,
            "vf_coef": 0.5,
            "max_grad_norm": 1.0,
            "target_kl": None,
        },
    }
    assert sb3_train_gamma(ppo_train_cfg) == pytest.approx(0.99)
    bad_batch_kwargs = build_sb3_ppo_kwargs({**ppo_train_cfg, "batch_size": 7}, num_envs=4, device="cpu")
    assert (4 * 4) % bad_batch_kwargs["batch_size"] == 0
    vec_norm = VecNormalize(VecMonitor(sb3_env), norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = build_sb3_model(ppo_train_cfg, env=vec_norm, num_envs=4, device="cpu")
    assert isinstance(model, PPO)
    run_dir = tmp_path / "sb3_ppo"
    cb = ArtifactCheckpointCallback(
        log_dir=run_dir,
        training_config=training_cfg,
        executor_action_contract="normalized_joint_position_delta",
        save_interval=1,
        vec_normalize=vec_norm,
        algorithm="PPO",
    )
    model.learn(total_timesteps=32, callback=cb)
    assert (run_dir / "training_metrics.jsonl").is_file()
    ckpt_zip = save_sb3_checkpoint(
        model,
        run_dir / "model_final.zip",
        training_config=training_cfg,
        executor_action_contract="normalized_joint_position_delta",
        vec_normalize=vec_norm,
        algorithm="PPO",
    )
    vec_json = ckpt_zip.with_suffix(".vec_normalize.json")
    assert vec_json.is_file()
    loaded_stats = load_vec_normalize_stats(vec_json)
    assert loaded_stats["format_version"] == 1

    # Read-only inference must not mutate obs_rms.count
    count_before = float(vec_norm.obs_rms.count)
    policy = sb3_inference_policy(model, device="cpu", vec_normalize=vec_norm, deterministic=True)
    action = policy(env.get_observations())
    assert action.shape == (4, 3)
    assert float(vec_norm.obs_rms.count) == count_before

    # Reload via checkpoint metadata + JSON VecNormalize
    restored_env = VecNormalize(
        Sb3VecEnvWrapper(_SyntheticBatchedEnv(num_envs=4, obs_dim=6, action_dim=3)), norm_obs=True, norm_reward=False
    )
    restored_model, restored_stats, _cfg, meta = validate_and_load_sb3_checkpoint(
        ckpt_zip,
        tmp_path / "config_ppo.yaml",
        env=restored_env,
        device="cpu",
        expected_task="reach",
        expected_robot_key="xarm6_1305",
    )
    assert meta.framework == "sb3"
    assert restored_stats is not None
    # validate_and_load_sb3_checkpoint must automatically restore stats onto restored_env
    assert float(restored_env.obs_rms.count) == pytest.approx(count_before)
    assert restored_model.predict(np.zeros((4, 6), dtype=np.float32), deterministic=True)[0].shape == (4, 3)

    # Explicit apply_vec_normalize_stats contract (valid restore + shape mismatch rejection)
    fresh_norm = VecNormalize(
        Sb3VecEnvWrapper(_SyntheticBatchedEnv(num_envs=4, obs_dim=6, action_dim=3)), norm_obs=True, norm_reward=False
    )
    apply_vec_normalize_stats(fresh_norm, restored_stats)
    assert float(fresh_norm.obs_rms.count) == pytest.approx(count_before)
    mismatch_norm = VecNormalize(
        Sb3VecEnvWrapper(_SyntheticBatchedEnv(num_envs=4, obs_dim=4, action_dim=3)), norm_obs=True, norm_reward=False
    )
    with pytest.raises(ArtifactError, match="shape mismatch"):
        apply_vec_normalize_stats(mismatch_norm, restored_stats)

    # sb3_inference_policy with dict vec_stats matches live VecNormalize output
    dict_policy = sb3_inference_policy(restored_model, device="cpu", vec_normalize=restored_stats, deterministic=True)
    dict_action = dict_policy(env.get_observations())
    torch.testing.assert_close(dict_action, action, atol=1e-6, rtol=1e-5)

    # Contract checks: PPO.load must never be called on mismatched framework, action contract, or missing vec_normalize.
    def _forbidden_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("PPO.load called before artifact contract verification")

    monkeypatch.setattr(PPO, "load", _forbidden_load)
    with pytest.raises(ArtifactError, match="framework"):
        validate_and_load_rsl_checkpoint(ckpt_zip, tmp_path / "config_ppo.yaml")

    with pytest.raises(ArtifactError, match="executor action contract"):
        validate_and_load_sb3_checkpoint(
            ckpt_zip, tmp_path / "config_ppo.yaml", expected_action_contract="other_contract"
        )

    vec_backup = vec_json.read_text(encoding="utf-8")
    vec_json.unlink()
    try:
        with pytest.raises(ArtifactError, match="vec_normalize file"):
            validate_and_load_sb3_checkpoint(ckpt_zip, tmp_path / "config_ppo.yaml")
    finally:
        vec_json.write_text(vec_backup, encoding="utf-8")

    # Off-policy SAC training over finite-horizon environment (truncated=False)
    sac_base = Sb3VecEnvWrapper(
        _SyntheticBatchedEnv(num_envs=2, obs_dim=6, action_dim=3, max_steps=3, finite_horizon_timeout=True)
    )
    sac_base.reset()
    for step_idx in range(3):
        _obs_s, _rew_s, dones_s, infos_s = sac_base.step(np.zeros((2, 3), dtype=np.float32))
        if step_idx == 2:
            assert dones_s.tolist() == [True, True]
            assert infos_s[0]["TimeLimit.truncated"] is False
            assert infos_s[1]["TimeLimit.truncated"] is False
    sac_model = SAC(
        "MlpPolicy",
        sac_base,
        learning_starts=2,
        batch_size=4,
        buffer_size=64,
        train_freq=1,
        gradient_steps=1,
        policy_kwargs={"net_arch": [16]},
        device="cpu",
        seed=2,
        verbose=0,
    )
    sac_model.learn(total_timesteps=8)
    sb3_env.close()
    assert env.closed is True


def test_sb3_sac_model_builder_iteration_callback_and_algorithm_mismatch_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import zipfile

    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import DDPG, PPO, SAC
    from stable_baselines3.common.vec_env import VecNormalize

    from ufactory.training.sb3 import (
        ArtifactCheckpointCallback,
        Sb3VecEnvWrapper,
        build_sb3_model,
        build_sb3_sac_kwargs,
        save_sb3_checkpoint,
        sb3_inference_policy,
        sb3_train_gamma,
        validate_and_load_sb3_checkpoint,
    )

    sac_train_cfg = {
        "framework": "sb3",
        "algorithm": "SAC",
        "seed": 3,
        "n_steps": 4,
        "save_interval": 1,
        "vec_normalize": {"norm_obs": True, "norm_reward": False, "clip_obs": 10.0},
        "policy_kwargs": {
            "activation": "elu",
            "net_arch": {"pi": [16], "qf": [16]},
            "log_std_init": -2.5,
            "n_critics": 2,
        },
        "sac": {
            "learning_rate": 3e-4,
            "buffer_size": 256,
            "learning_starts": 4,
            "batch_size": 8,
            "tau": 0.005,
            "gamma": 0.99,
            "train_freq": [1, "step"],
            "gradient_steps": 1,
            "ent_coef": "auto",
            "target_update_interval": 1,
            "target_entropy": "auto",
            "use_sde": False,
            "sde_sample_freq": -1,
            "use_sde_at_warmup": False,
        },
    }
    assert sb3_train_gamma(sac_train_cfg) == pytest.approx(0.99)
    sac_kwargs = build_sb3_sac_kwargs(sac_train_cfg, num_envs=2, device="cpu")
    assert sac_kwargs["train_freq"] == (1, "step")
    assert sac_kwargs["policy_kwargs"]["n_critics"] == 2
    assert "n_steps" not in sac_kwargs

    raw_env = _SyntheticBatchedEnv(num_envs=2, obs_dim=6, action_dim=3, max_steps=3)
    vec_norm = VecNormalize(Sb3VecEnvWrapper(raw_env), norm_obs=True, norm_reward=False, clip_obs=10.0, gamma=0.99)

    with pytest.raises(ValueError, match="not supported"):
        build_sb3_model({"algorithm": "TD3"}, env=vec_norm, num_envs=2, device="cpu")

    sac_model = build_sb3_model(sac_train_cfg, env=vec_norm, num_envs=2, device="cpu")
    assert isinstance(sac_model, SAC)

    # Mismatch guards on save_sb3_checkpoint must reject before writing any zip.
    ppo_cfg = _training_config(tmp_path, algorithm="PPO")
    sac_cfg = _training_config(tmp_path, algorithm="SAC")
    rejected_zip = tmp_path / "should_not_exist" / "bad.zip"
    with pytest.raises(ValueError, match="algorithm mismatch"):
        save_sb3_checkpoint(
            sac_model,
            rejected_zip,
            training_config=sac_cfg,
            executor_action_contract="normalized_joint_position_delta",
            algorithm="PPO",
        )
    assert not rejected_zip.exists()
    with pytest.raises(ValueError, match="algorithm mismatch"):
        save_sb3_checkpoint(
            sac_model,
            rejected_zip,
            training_config=ppo_cfg,
            executor_action_contract="normalized_joint_position_delta",
        )
    assert not rejected_zip.exists()

    # DDPG inherits from TD3; MRO resolver must detect DDPG instead of TD3.
    ddpg_model = DDPG("MlpPolicy", vec_norm, policy_kwargs={"net_arch": [16]}, device="cpu", verbose=0)
    with pytest.raises(ValueError, match="model is 'DDPG'"):
        save_sb3_checkpoint(
            ddpg_model,
            rejected_zip,
            training_config=_training_config(tmp_path, algorithm="DDPG"),
            executor_action_contract="normalized_joint_position_delta",
            algorithm="TD3",
        )
    assert not rejected_zip.exists()

    # End-to-end SAC learn with iteration_timesteps = num_envs * n_steps = 8 over 2 iterations (16 timesteps).
    run_dir = tmp_path / "sac_iter_run"
    cb = ArtifactCheckpointCallback(
        log_dir=run_dir,
        training_config=sac_cfg,
        executor_action_contract="normalized_joint_position_delta",
        save_interval=1,
        iteration_timesteps=8,
        vec_normalize=vec_norm,
        algorithm="SAC",
    )
    sac_model.learn(total_timesteps=16, callback=cb)
    metrics_lines = (run_dir / "training_metrics.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(metrics_lines) == 2
    assert [json.loads(line)["iteration"] for line in metrics_lines] == [0, 1]
    assert (run_dir / "model_0.zip").is_file()
    assert (run_dir / "model_1.zip").is_file()
    assert (run_dir / "model_1.vec_normalize.json").is_file()
    meta_1 = json.loads((run_dir / "model_1.checkpoint_meta.json").read_text(encoding="utf-8"))
    assert meta_1["algorithm"] == "SAC"
    with zipfile.ZipFile(run_dir / "model_1.zip") as zf:
        archive_data = json.loads(zf.read("data").decode("utf-8"))
    assert "buffer_size" in archive_data and "gae_lambda" not in archive_data

    # Mismatched config vs metadata must fail BEFORE SAC.load() executes.
    mismatch_zip = run_dir / "mismatch.zip"
    mismatch_zip.write_bytes((run_dir / "model_1.zip").read_bytes())
    from ufactory.training import write_checkpoint_meta

    write_checkpoint_meta(
        mismatch_zip,
        training_config=ppo_cfg,
        executor_action_contract="normalized_joint_position_delta",
        framework="sb3",
        algorithm="SAC",
    )

    def _forbidden_sac_load(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("SAC.load called despite metadata/config algorithm mismatch")

    monkeypatch.setattr(SAC, "load", _forbidden_sac_load)
    with pytest.raises(ArtifactError, match="algorithm mismatch between metadata"):
        validate_and_load_sb3_checkpoint(mismatch_zip, tmp_path / "config_ppo.yaml")
    monkeypatch.undo()

    # Read-only inference must not mutate obs_rms.count.
    count_before = float(vec_norm.obs_rms.count)
    policy = sb3_inference_policy(sac_model, device="cpu", vec_normalize=vec_norm, deterministic=True)
    assert policy(raw_env.get_observations()).shape == (2, 3)
    assert float(vec_norm.obs_rms.count) == count_before

    # Reload and resume for 1 more iteration.
    resume_env = VecNormalize(
        Sb3VecEnvWrapper(_SyntheticBatchedEnv(num_envs=2, obs_dim=6, action_dim=3, max_steps=3)),
        norm_obs=True,
        norm_reward=False,
        clip_obs=10.0,
        gamma=0.99,
    )
    reloaded, restored_stats, _loaded_cfg, loaded_meta = validate_and_load_sb3_checkpoint(
        run_dir / "model_1.zip",
        tmp_path / "config_sac.yaml",
        env=resume_env,
        device="cpu",
        expected_task="reach",
        expected_robot_key="xarm6_1305",
    )
    assert isinstance(reloaded, SAC)
    assert loaded_meta.algorithm == "SAC"
    assert restored_stats is not None
    resume_cb = ArtifactCheckpointCallback(
        log_dir=run_dir / "resumed",
        training_config=sac_cfg,
        executor_action_contract="normalized_joint_position_delta",
        save_interval=1,
        start_iteration=2,
        iteration_timesteps=8,
        vec_normalize=resume_env,
        algorithm="SAC",
    )
    reloaded.learn(total_timesteps=8, reset_num_timesteps=False, callback=resume_cb)
    assert (run_dir / "resumed" / "model_2.zip").is_file()
    _ = PPO  # keep import symmetry explicit


def test_sb3_wrapper_snapshots_reused_cpu_obs_and_reward_buffers_for_ppo_and_sac() -> None:
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO, SAC

    from ufactory.training.sb3 import Sb3VecEnvWrapper

    class _ReusingCounterEnv:
        num_envs, num_actions, num_obs, max_episode_length = 1, 1, 1, 20
        cfg: dict[str, Any] = {}
        device = "cpu"

        def __init__(self, *, reuse: bool, dict_obs: bool = False) -> None:
            self.reuse = reuse
            self.dict_obs = dict_obs
            self.obs_buf = torch.zeros(1, 1, dtype=torch.float32)
            self.aux_buf = torch.zeros(1, 1, dtype=torch.float32)
            self.rew_buf = torch.zeros(1, dtype=torch.float32)
            self.episode_length_buf = torch.zeros(1, dtype=torch.long)

        def get_observations(self) -> Any:
            o = self.obs_buf if self.reuse else self.obs_buf.clone()
            if self.dict_obs:
                a = self.aux_buf if self.reuse else self.aux_buf.clone()
                return {"policy": o, "aux": a}
            return o

        def reset(self) -> tuple[Any, dict[str, Any]]:
            self.obs_buf.zero_()
            self.aux_buf.zero_()
            self.rew_buf.zero_()
            self.episode_length_buf.zero_()
            return self.get_observations(), {}

        def step(self, actions: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
            del actions
            self.obs_buf.add_(1.0)
            self.aux_buf.add_(10.0)
            self.rew_buf.copy_(self.obs_buf.reshape(-1))
            self.episode_length_buf.add_(1)
            done = torch.zeros(1, dtype=torch.bool)
            rew = self.rew_buf if self.reuse else self.rew_buf.clone()
            return self.get_observations(), rew, done, done.clone(), {}

    # 1. PPO rollout buffer: reused CPU tensor must record [0.0, 1.0] (never shifted [1.0, 2.0]) and rewards [1.0, 2.0].
    def _run_ppo(reuse: bool) -> tuple[list[float], list[float]]:
        env = Sb3VecEnvWrapper(_ReusingCounterEnv(reuse=reuse))
        model = PPO("MlpPolicy", env, n_steps=2, n_epochs=1, batch_size=2, device="cpu", seed=1, verbose=0)
        model.learn(total_timesteps=2)
        return (
            model.rollout_buffer.observations.ravel().tolist(),
            model.rollout_buffer.rewards.ravel().tolist(),
        )

    obs_fresh, rew_fresh = _run_ppo(reuse=False)
    obs_reused, rew_reused = _run_ppo(reuse=True)
    assert obs_fresh == [0.0, 1.0]
    assert obs_reused == obs_fresh
    assert rew_fresh == [1.0, 2.0]
    assert rew_reused == rew_fresh

    # 2. SAC replay buffer: reused obs/reward buffers produce identical stored transitions.
    def _run_sac(reuse: bool) -> tuple[list[float], list[float], list[float]]:
        env = Sb3VecEnvWrapper(_ReusingCounterEnv(reuse=reuse))
        model = SAC("MlpPolicy", env, buffer_size=16, learning_starts=10, device="cpu", seed=1, verbose=0)
        model.learn(total_timesteps=3)
        rb = model.replay_buffer
        return (
            rb.observations[:3].ravel().tolist(),
            rb.next_observations[:3].ravel().tolist(),
            rb.rewards[:3].ravel().tolist(),
        )

    assert _run_sac(reuse=True) == _run_sac(reuse=False) == ([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

    # 3. Dict observations: mutating env leaf tensors in-place does not mutate prior snapshots.
    raw_dict = _ReusingCounterEnv(reuse=True, dict_obs=True)
    dict_env = Sb3VecEnvWrapper(raw_dict)
    snap0 = dict_env.reset()
    assert isinstance(snap0, dict)
    snap1, rew1, _dones, _infos = dict_env.step(np.zeros((1, 1), dtype=np.float32))
    assert isinstance(snap1, dict)
    raw_dict.obs_buf.fill_(99.0)
    raw_dict.aux_buf.fill_(999.0)
    raw_dict.rew_buf.fill_(77.0)
    assert float(snap0["policy"][0, 0]) == 0.0 and float(snap0["aux"][0, 0]) == 0.0
    assert float(snap1["policy"][0, 0]) == 1.0 and float(snap1["aux"][0, 0]) == 10.0
    assert float(rew1[0]) == 1.0


def test_wrappers_mask_timeout_when_terminated_and_truncated_both_true() -> None:
    pytest.importorskip("stable_baselines3")
    pytest.importorskip("rsl_rl")
    from ufactory.training.rsl_rl import RslRlVecEnvWrapper
    from ufactory.training.sb3 import Sb3VecEnvWrapper

    class _FourCaseEnv:
        num_envs, num_actions, num_obs, max_episode_length = 4, 1, 2, 10
        cfg: dict[str, Any] = {}
        device = "cpu"

        def __init__(self) -> None:
            self.obs = torch.zeros(4, 2, dtype=torch.float32)
            self.episode_length_buf = torch.zeros(4, dtype=torch.long)

        def get_observations(self) -> torch.Tensor:
            return self.obs.clone()

        def reset(self) -> tuple[torch.Tensor, dict[str, Any]]:
            self.obs.zero_()
            return self.get_observations(), {}

        def step(
            self, actions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
            del actions
            # Envs: 0=(F,F), 1=(T,F), 2=(F,T), 3=(T,T)
            terminated = torch.tensor([False, True, False, True], dtype=torch.bool)
            truncated = torch.tensor([False, False, True, True], dtype=torch.bool)
            term_obs = torch.full((4, 2), 5.0, dtype=torch.float32)
            return self.get_observations(), torch.ones(4), terminated, truncated, {"terminal_observations": term_obs}

    sb3_env = Sb3VecEnvWrapper(_FourCaseEnv())
    sb3_env.reset()
    _obs, _rew, dones, infos = sb3_env.step(np.zeros((4, 1), dtype=np.float32))
    assert dones.tolist() == [False, True, True, True]
    assert infos[0] == {}
    assert infos[1]["TimeLimit.truncated"] is False
    assert infos[2]["TimeLimit.truncated"] is True
    assert infos[3]["TimeLimit.truncated"] is False
    assert np.allclose(infos[2]["terminal_observation"], 5.0)
    assert np.allclose(infos[3]["terminal_observation"], 5.0)

    rsl_env = RslRlVecEnvWrapper(_FourCaseEnv())
    rsl_env.reset()
    _td, _r, rsl_dones, rsl_extras = rsl_env.step(torch.zeros(4, 1))
    assert rsl_dones.tolist() == [False, True, True, True]
    assert rsl_extras["time_outs"].tolist() == [0.0, 0.0, 1.0, 0.0]

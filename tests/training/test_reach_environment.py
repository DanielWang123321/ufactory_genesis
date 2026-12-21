"""CPU regressions for ReachEnv transitions, realtime pacing, batch independence, and CLI entrypoints."""

from __future__ import annotations

import contextlib
import copy
import json
import os
import random
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

gs = pytest.importorskip("genesis")
from examples.rl.reach.env import XArm6ReachEnv  # noqa: E402
from ufactory.training.reach_evaluation import (  # noqa: E402
    evaluate_fixed_targets,
    sample_reach_targets,
    summarize_reach_reports,
)

SIM_DT = 0.004
N_PHYS_STEPS = 5  # 250 Hz physics / 50 Hz control tick


@pytest.fixture(autouse=True)
def cpu_tensor_types(monkeypatch):
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)
    monkeypatch.setattr(gs, "tc_int", torch.int64, raising=False)


class _FakeRobot:
    def __init__(self, count: int) -> None:
        self.q = torch.zeros(count, 6)
        self.v = torch.zeros_like(self.q)
        self.command = self.q.clone()

    def get_dofs_position(self, _idx):
        return self.q

    def get_dofs_velocity(self, _idx):
        return self.v

    def set_dofs_position(self, value, _idx, *, envs_idx=None, zero_velocity=False):
        idx = slice(None) if envs_idx is None else envs_idx
        self.q[idx] = value
        if zero_velocity:
            self.v[idx] = 0

    def set_dofs_velocity(self, value, _idx):
        self.v.copy_(value)

    def control_dofs_position(self, value, _idx, *, envs_idx=None):
        self.command[slice(None) if envs_idx is None else envs_idx] = value


def _build_env(cls, count: int = 2, *, realtime: bool = False):
    env = object.__new__(cls)
    env.num_envs, env.num_actions, env.num_obs = count, 6, 24
    env.device = torch.device("cpu")
    env.ctrl_dt, env.sim_dt, env.n_phys_steps = 0.02, SIM_DT, N_PHYS_STEPS
    env.max_episode_length = 250
    env.action_scale, env.action_clip, env.max_joint_delta_rad = 0.05, 1.0, 0.01
    env.success_distance_m = 0.005
    if realtime:
        env.success_hold_s, env.hold_steps = 1.0, 50
        env.hold_steps_left = torch.zeros(count, dtype=torch.int64)
    robot = _FakeRobot(count)
    env.robot, env.dof_idx = robot, list(range(6))
    env.ee_link = SimpleNamespace(get_pos=lambda: robot.q[:, :3] if realtime else torch.zeros(count, 3))
    env.target_marker = SimpleNamespace(set_pos=lambda *args, **kwargs: None)
    scene = SimpleNamespace(ticks=0, vis_flags=[])

    def step(*, update_visualizer=True):
        scene.ticks += 1
        scene.vis_flags.append(bool(update_visualizer))

    scene.step = step
    scene.get_state = lambda: (robot.q.clone(), robot.v.clone())
    scene.reset = lambda state: (robot.q.copy_(state[0]), robot.v.copy_(state[1]))
    env.scene = scene
    env.default_qpos = torch.zeros(6)
    env.joint_lower, env.joint_upper = torch.full((6,), -1.0), torch.ones(6)
    env.position_command = torch.zeros(count, 6)
    env.target_pos = torch.ones(count, 3)
    env.target_pos_lower, env.target_pos_upper = torch.ones(3), torch.full((3,), 2.0)
    env.episode_length_buf = torch.zeros(count, dtype=torch.int64)
    env.metric_steps = torch.zeros(count, dtype=torch.int64)
    env.reward_scales = {"reach": 0.02, "action_penalty": 0.00002, "success": 2.0}
    env.reward_functions = {name: getattr(env, "_reward_" + name) for name in env.reward_scales}
    env.episode_sums = {name: torch.zeros(count) for name in env.reward_scales}
    env.metric_sums = {name: torch.zeros(count) for name in ("action_saturation_rate", "command_tracking_error_rad")}
    env.extras = {}
    return env


def make_env(count: int = 2):
    return _build_env(XArm6ReachEnv, count=count, realtime=False)


@pytest.fixture
def rt_env(monkeypatch):
    pytest.importorskip("rsl_rl")
    from examples.rl.reach import visualize as vis_realtime
    from examples.rl.reach.realtime_env import RealtimeReachEnv

    monkeypatch.setattr(vis_realtime.gs, "tc_float", torch.float32, raising=False)
    monkeypatch.setattr(vis_realtime.gs, "tc_int", torch.int64, raising=False)
    return _build_env(RealtimeReachEnv, count=4, realtime=True)


def test_command_accumulates_despite_tracking_lag_and_clamps_then_resets():
    env = make_env()
    for _ in range(120):
        observation, _, terminated, truncated, _ = env.step(torch.ones(2, 6))
        assert not (terminated | truncated).any()
    assert env.scene.ticks == 120 * N_PHYS_STEPS
    assert env.scene.vis_flags[:N_PHYS_STEPS] == [False, False, False, False, True]
    assert torch.equal(env.position_command, torch.ones(2, 6))
    assert torch.equal(env.robot.q, torch.zeros(2, 6))
    assert torch.equal(observation[:, 18:], torch.ones(2, 6))
    env.reset_idx(torch.tensor([0]))
    assert torch.equal(env.position_command[0], env.default_qpos)
    assert torch.equal(env.robot.command[0], env.default_qpos)
    assert env.position_command[1, 0] == 1.0


def test_success_bonus_and_timeout_precedence_and_one_bonus_per_episode():
    env = make_env()
    env.target_pos[0] = 0
    env.episode_length_buf[:] = 249
    _, reward, terminated, truncated, info = env.step(torch.zeros(2, 6))
    done = terminated | truncated
    assert done.tolist() == [True, True]
    assert reward[0].item() == pytest.approx(2.02)
    assert terminated.tolist() == [True, False]
    assert truncated.tolist() == [False, True]
    assert info["terminal_observations"].shape == (2, 24)
    assert info["terminal_obs_env_ids"].tolist() == [0, 1]
    assert info["episode"]["success_rate"].tolist() == [1, 0]
    assert info["episode"]["reward/success"].tolist() == [2, 0]
    assert info["reach_done_steps"].tolist() == [250, 250]
    _, reward, _, _, _ = env.step(torch.zeros(2, 6))
    assert torch.all(reward < 0.02)


def test_velocity_penalty_is_scaled_by_control_period():
    env = make_env()
    env.robot.v[:] = 2
    _, reward, _, _, _ = env.step(torch.zeros(2, 6))
    expected = 0.02 * (torch.exp(-10 * torch.sqrt(torch.tensor(3.0))) - 0.001 * 24)
    assert torch.allclose(reward, expected.expand(2))


def test_state_restores_joint_state_commands_and_episode_accounting():
    env = make_env()
    env.robot.q[:] = 0.2
    env.robot.v[:] = -0.3
    env.position_command[:] = 0.4
    env.step(torch.zeros(2, 6))
    state = env.training_state_dict()
    env.reset()
    env.load_training_state_dict(state)
    assert torch.equal(env.robot.q, state["joint_pos"])
    assert torch.equal(env.robot.v, state["joint_vel"])
    assert torch.equal(env.robot.command, state["position_command"])
    assert torch.equal(env.episode_length_buf, state["episode_length_buf"])
    assert torch.equal(env.target_pos, state["target_pos"])
    assert torch.equal(env.episode_sums["reach"], state["episode_sums"]["reach"])
    assert torch.equal(env.metric_steps, state["metric_steps"])
    env.position_command[:] = 0
    assert state["position_command"][0, 0] == pytest.approx(0.4)
    state["env_version"] = 1
    with pytest.raises(ValueError, match="retrain"):
        env.load_training_state_dict(state)


def test_evaluation_waits_for_slow_episodes_and_handles_partial_batches():
    env = make_env()
    env.max_episode_length = 5
    targets = torch.tensor([[0.0, 0, 0], [1.0, 1, 1], [0.004, 0, 0]])
    reports = evaluate_fixed_targets(env, lambda _: torch.zeros(2, 6), targets)
    assert [report["index"] for report in reports] == [0, 1, 2]
    assert [report["steps"] for report in reports] == [1, 5, 1]
    assert [report["success"] for report in reports] == [True, False, True]
    assert summarize_reach_reports(reports)["success_rate"] == pytest.approx(2 / 3)
    bank = sample_reach_targets([0, 0, 0], [1, 1, 1], 128, 17002)
    assert torch.equal(bank[:32], sample_reach_targets([0, 0, 0], [1, 1, 1], 32, 17002))


def test_success_without_hold_resets_on_the_arrival_step():
    env = make_env(count=1)
    env.target_pos[0] = 0
    env.position_command[:] = 0.4
    env.robot.q[:] = 0.4
    _, reward, terminated, truncated, info = env.step(torch.zeros(1, 6))
    done = terminated | truncated
    assert done.tolist() == [True]
    assert env.scene.ticks == N_PHYS_STEPS
    assert env.scene.vis_flags == [False, False, False, False, True]
    assert info["reach_done_steps"].tolist() == [1]
    assert reward.item() == pytest.approx(2.02)
    assert torch.equal(env.position_command, torch.zeros(1, 6))


def test_training_success_is_strictly_below_5mm():
    env = make_env(count=3)
    env.success_distance_m = 0.005
    env.target_pos[:] = torch.tensor([[0.0049, 0, 0], [0.005, 0, 0], [0.0051, 0, 0]])
    _, _, terminated, truncated, _ = env.step(torch.zeros(3, 6))
    assert (terminated | truncated).tolist() == [True, False, False]


@pytest.mark.parametrize(("dof", "obs"), [(5, 21), (6, 24), (7, 27)])
def test_init_config_accepts_5_6_7_dof_and_rejects_mismatch(monkeypatch, dof: int, obs: int) -> None:
    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    env = object.__new__(XArm6ReachEnv)
    env_cfg = {
        "num_envs": 2,
        "num_obs": obs,
        "num_actions": dof,
        "env_version": 3,
        "ctrl_dt": 0.02,
        "episode_length_s": 5.0,
        "action_scale": 0.05,
        "action_clip": 1.0,
        "max_joint_delta_rad": 0.01,
        "success_distance_m": 0.005,
        "target_pos_lower": [0.15, -0.20, 0.05],
        "target_pos_upper": [0.35, 0.20, 0.35],
    }
    reward_cfg = {"reach": 1.0, "action_penalty": 0.001, "success": 2.0}
    robot_cfg = {"joint_names": [f"joint{i}" for i in range(1, dof + 1)]}
    env._init_config(env_cfg, reward_cfg, robot_cfg)
    assert env.num_obs == obs and env.num_actions == dof
    bad_cfg = dict(env_cfg, num_obs=24 if obs != 24 else 18)
    with pytest.raises(ValueError, match=f"retrain the policy with {obs} observations"):
        env._init_config(bad_cfg, reward_cfg, robot_cfg)


def test_reach_env_steps_joint_servo_and_roundtrips_integral_state() -> None:
    from ufactory.robots.runtime import get_robot_runtime_profile
    from ufactory.simulation import JointServoDrive

    env = make_env(count=2)
    servo_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    env.robot.control_dofs_position_velocity = lambda pos, vel, _idx: servo_calls.append((pos.clone(), vel.clone()))
    rt = get_robot_runtime_profile("xarm6_1305")
    env.arm_servo = JointServoDrive.from_runtime_profile(
        rt,
        enable_delay=True,
        enable_integral=True,
        num_envs=2,
        device="cpu",
        dtype=torch.float32,
    )
    env._home_tau_g0 = torch.tensor([0.0, -5.0, -12.0, 0.0, -1.5, 0.0], dtype=torch.float32)

    env.reset()
    torch.testing.assert_close(env.arm_servo.integral_torque_nm, env._home_tau_g0.unsqueeze(0).expand(2, -1))
    env.step(torch.full((2, 6), 0.5))
    assert len(servo_calls) == N_PHYS_STEPS
    assert servo_calls[0][0].shape == (2, 6)
    assert env.scene.vis_flags == [False, False, False, False, True]

    state = env.training_state_dict()
    assert "servo_integral_torque_nm" in state
    saved_tau = state["servo_integral_torque_nm"].clone()
    env.reset()
    env.arm_servo.integral_torque_nm.zero_()
    env.load_training_state_dict(state)
    torch.testing.assert_close(env.arm_servo.integral_torque_nm, saved_tau)


# --- Realtime ReachEnv & CLI regressions (merged from test_reach_realtime.py) ---


def test_visualize_import_does_not_force_glx() -> None:
    import subprocess

    env = os.environ.copy()
    env.pop("PYOPENGL_PLATFORM", None)
    env["DISPLAY"] = ":0"
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import os, sys, examples.rl.reach.visualize; "
                "assert 'examples.rl.reach.visualize' in sys.modules; "
                "assert os.environ.get('PYOPENGL_PLATFORM') != 'glx', os.environ.get('PYOPENGL_PLATFORM')"
            ),
        ],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("entry", ["evaluate", "visualize"])
def test_inference_requires_an_explicit_checkpoint(entry, monkeypatch, capsys):
    pytest.importorskip("rsl_rl")
    module = import_module("examples.rl.reach." + entry)
    monkeypatch.setattr(sys, "argv", [entry])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert "--checkpoint" in capsys.readouterr().err


@pytest.mark.parametrize("entry", ["evaluate", "visualize"])
def test_missing_checkpoint_fails_before_genesis_initialization(entry, tmp_path, monkeypatch):
    pytest.importorskip("rsl_rl")
    module = import_module("examples.rl.reach." + entry)
    monkeypatch.setattr(sys, "argv", [entry, "--checkpoint", str(tmp_path / "missing.pt")])
    monkeypatch.setattr(module.gs, "init", lambda **kwargs: pytest.fail("initialized before validating the checkpoint"))
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        module.main()


def test_resume_environment_count_is_checked_before_creating_output(tmp_path, monkeypatch, capsys):
    pytest.importorskip("rsl_rl")
    from examples.rl.reach import train

    checkpoint = tmp_path / "model_0.pt"
    checkpoint.touch()
    (tmp_path / "config.yaml").touch()
    output = tmp_path / "resume"
    monkeypatch.setattr(
        train, "validate_and_load_rsl_checkpoint", lambda *args, **kwargs: ({}, {"env": {"num_envs": 64}}, None)
    )
    monkeypatch.setattr(sys, "argv", ["train", "--resume", str(checkpoint), "--log-dir", str(output), "-B", "2"])
    with pytest.raises(SystemExit) as exc:
        train.main()
    assert exc.value.code == 2
    assert "original --num-envs" in capsys.readouterr().err
    assert not output.exists()


def test_resolve_reach_robot_prefers_cli_then_config_yaml_then_default(tmp_path):
    from examples.rl.reach.runtime import DEFAULT_RECIPE, resolve_reach_robot
    from ufactory.training import build_reach_task_configs, write_training_config

    config_path = tmp_path / "config.yaml"
    assert resolve_reach_robot(None, config_path) == "xarm6"
    env_cfg, reward_cfg, robot_cfg = build_reach_task_configs("xarm5", recipe_path=DEFAULT_RECIPE)
    write_training_config(
        config_path,
        task="reach",
        robot_key="xarm5_1305",
        env=env_cfg,
        reward=reward_cfg,
        robot=robot_cfg,
        train={"seed": 7},
    )
    assert resolve_reach_robot(None, config_path) == "xarm5_1305"
    assert resolve_reach_robot("lite6", config_path) == "lite6"


def test_one_arm_holds_for_50_ticks_while_other_commands_keep_updating(rt_env):
    rt_env.target_pos[0] = 0
    actions = torch.ones(4, 6)
    actions[0] = 0
    _, _, terminated, truncated, info = rt_env.step(actions)
    assert (terminated | truncated).tolist() == [True, False, False, False]
    assert info["reach_done_steps"].tolist() == [1]
    assert rt_env.hold_steps_left.tolist() == [50, 0, 0, 0]
    assert rt_env.scene.vis_flags == [False] * N_PHYS_STEPS
    arrival_command = rt_env.position_command[0].clone()
    for tick in range(50):
        previous = rt_env.position_command[1:].clone()
        _, reward, terminated, truncated, info = rt_env.step(torch.ones(4, 6))
        assert rt_env.scene.ticks == (tick + 2) * N_PHYS_STEPS
        assert not (terminated | truncated).any()
        assert reward[0] == 0
        assert "reach_done_success" not in info
        assert torch.equal(rt_env.position_command[0], arrival_command)
        assert torch.allclose(rt_env.position_command[1:] - previous, torch.full((3, 6), 0.01))
        if tick < 49:
            assert torch.equal(rt_env.target_pos[0], torch.zeros(3))
            assert rt_env.episode_length_buf[0] == 1
            assert rt_env.metric_steps[0] == 1
    assert rt_env.hold_steps_left[0] == 0
    assert rt_env.episode_length_buf[0] == 0
    assert rt_env.metric_steps[0] == 0
    assert torch.all(rt_env.target_pos[0] >= 1)
    rt_env.step(torch.ones(4, 6))
    assert rt_env.position_command[0, 0] == pytest.approx(0.01)


def test_staggered_successes_reset_independently_without_duplicate_reports(rt_env):
    rt_env.target_pos[0] = 0
    reported = []
    for tick in range(62):
        if tick == 10:
            rt_env.target_pos[1] = 0
        _, _, _, _, info = rt_env.step(torch.zeros(4, 6))
        reported.extend(info.get("reach_done_envs_idx", torch.tensor([])).tolist())
        if tick == 50:
            assert rt_env.hold_steps_left.tolist() == [0, 10, 0, 0]
            assert torch.all(rt_env.target_pos[0] >= 1)
            assert torch.equal(rt_env.target_pos[1], torch.zeros(3))
        if tick == 60:
            assert rt_env.hold_steps_left.tolist() == [0, 0, 0, 0]
    assert reported == [0, 1]
    assert rt_env.scene.ticks == 62 * N_PHYS_STEPS


def test_all_arms_success_together_counts_once_and_steps_once_per_call(rt_env):
    rt_env.target_pos[:] = 0
    _, reward, terminated, truncated, info = rt_env.step(torch.zeros(4, 6))
    assert (terminated | truncated).tolist() == [True] * 4
    assert info["reach_done_envs_idx"].tolist() == [0, 1, 2, 3]
    assert torch.allclose(reward, torch.full((4,), 2.02))
    for _ in range(50):
        _, reward, terminated, truncated, _ = rt_env.step(torch.ones(4, 6))
        assert not (terminated | truncated).any()
        assert not reward.any()
    assert rt_env.scene.ticks == 51 * N_PHYS_STEPS
    assert torch.equal(rt_env.episode_length_buf, torch.zeros(4, dtype=torch.int64))


def test_timeout_resets_immediately_and_success_takes_precedence(rt_env):
    rt_env.target_pos[0] = 0
    rt_env.episode_length_buf[:2] = 249
    _, _, terminated, truncated, info = rt_env.step(torch.zeros(4, 6))
    assert (terminated | truncated).tolist() == [True, True, False, False]
    assert info["reach_done_success"].tolist() == [True, False]
    assert terminated.tolist() == [True, False, False, False]
    assert truncated.tolist() == [False, True, False, False]
    assert rt_env.hold_steps_left.tolist() == [50, 0, 0, 0]
    assert rt_env.episode_length_buf.tolist() == [250, 0, 1, 1]
    assert rt_env.scene.ticks == N_PHYS_STEPS


def test_success_threshold_remains_strictly_below_5mm(rt_env):
    rt_env.target_pos[:3] = torch.tensor([[0.0049, 0, 0], [0.005, 0, 0], [0.0051, 0, 0]])
    _, _, terminated, truncated, _ = rt_env.step(torch.zeros(4, 6))
    assert (terminated | truncated).tolist() == [True, False, False, False]


def test_zero_hold_resets_on_arrival(rt_env):
    rt_env.hold_steps = 0
    rt_env.target_pos[0] = 0
    _, _, terminated, truncated, _ = rt_env.step(torch.zeros(4, 6))
    assert (terminated | truncated)[0]
    assert rt_env.hold_steps_left[0] == 0
    assert rt_env.episode_length_buf[0] == 0
    assert torch.all(rt_env.target_pos[0] >= 1)


@pytest.mark.parametrize("actions", [torch.zeros(2, 6), torch.full((4, 6), float("nan"))])
def test_invalid_policy_actions_do_not_advance_scene(rt_env, actions):
    with pytest.raises((ValueError, RuntimeError)):
        rt_env.step(actions)
    assert rt_env.scene.ticks == 0


def test_active_transition_matches_training_environment(rt_env):
    state = rt_env.training_state_dict()
    actions = torch.tensor([[2.0, -2.0, 0.1, -0.1, 0.0, 0.5]]).expand(4, -1)
    expected_obs, expected_reward, expected_term, expected_trunc, _ = XArm6ReachEnv.step(rt_env, actions)
    expected_state = rt_env.training_state_dict()
    rt_env.load_training_state_dict(state)
    obs, reward, term, trunc, _ = rt_env.step(actions)
    assert torch.equal(obs, expected_obs)
    assert torch.equal(reward, expected_reward)
    assert torch.equal(term | trunc, expected_term | expected_trunc)
    for key in ("position_command", "episode_length_buf", "metric_steps"):
        assert torch.equal(rt_env.training_state_dict()[key], expected_state[key])


@pytest.mark.parametrize("fail", [False, True])
def test_warmup_restores_initial_pose_episode_and_all_rng_states(rt_env, fail):
    from examples.rl.reach.realtime_viewer import warmup

    rt_env.target_pos[0] = 0
    state = copy.deepcopy(rt_env.training_state_dict())
    torch_state = torch.get_rng_state().clone()
    python_state, numpy_state = random.getstate(), np.random.get_state()

    def policy(_):
        random.random()
        np.random.rand()
        actions = torch.rand(4, 6)
        if fail:
            raise RuntimeError("warmup failure")
        return actions

    if fail:
        with pytest.raises(RuntimeError, match="warmup failure"):
            warmup(rt_env, policy)
    else:
        warmup(rt_env, policy)
    restored = rt_env.training_state_dict()
    for key in ("joint_pos", "joint_vel", "position_command", "episode_length_buf", "target_pos", "metric_steps"):
        assert torch.equal(restored[key], state[key])
    for group in ("episode_sums", "metric_sums"):
        for key in state[group]:
            assert torch.equal(restored[group][key], state[group][key])
    assert not rt_env.hold_steps_left.any()
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])


def test_warmup_on_cpu_never_touches_cuda_rng(rt_env, monkeypatch):
    from examples.rl.reach.realtime_viewer import warmup

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_rng_state_all",
        lambda: (_ for _ in ()).throw(AssertionError("torch.cuda.get_rng_state_all called on CPU")),
    )
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda _state: (_ for _ in ()).throw(AssertionError("torch.cuda.set_rng_state_all called on CPU")),
    )
    warmup(rt_env, lambda _obs: torch.zeros(4, 6))


def test_realtime_clock_delays_deadline_after_overrun(monkeypatch):
    from examples.rl.reach.realtime_viewer import RealtimeClock

    now, sleeps = [0.0], []
    monkeypatch.setattr("examples.rl.reach.realtime_viewer.time.perf_counter", lambda: now[0])

    def sleep(duration):
        sleeps.append(duration)
        now[0] += duration

    monkeypatch.setattr("examples.rl.reach.realtime_viewer.time.sleep", sleep)
    clock = RealtimeClock(0.02)
    now[0] = 0.005
    clock.wait()
    assert sleeps == [pytest.approx(0.015)]
    now[0] = 0.1
    clock.wait()
    assert clock.deadline == pytest.approx(0.12)
    now[0] = 0.101
    clock.wait()
    assert sleeps[-1] == pytest.approx(0.019)


def _write_dummy_reach_checkpoint(directory: Path) -> Path:
    from examples.rl.reach.runtime import DEFAULT_RECIPE
    from ufactory.training import (
        build_reach_task_configs,
        load_training_config,
        write_checkpoint_manifest,
        write_training_config,
    )

    env_cfg, reward_cfg, robot_cfg = build_reach_task_configs("xarm6", recipe_path=DEFAULT_RECIPE)
    config_path = directory / "config.yaml"
    write_training_config(
        config_path,
        task="reach",
        robot_key="xarm6_1305",
        env=env_cfg,
        reward=reward_cfg,
        robot=robot_cfg,
        train={"seed": 7, "runner": {"max_iterations": 1}},
    )
    checkpoint = directory / "model_0.pt"
    torch.save({"actor_state_dict": {}, "critic_state_dict": {}, "iter": 0}, checkpoint)
    write_checkpoint_manifest(
        checkpoint,
        training_config=load_training_config(config_path),
        executor_action_contract="normalized_joint_position_delta",
    )
    return checkpoint


class _StopAfterInit(RuntimeError):
    pass


@pytest.mark.parametrize("entry", ["train", "evaluate", "visualize"])
@pytest.mark.parametrize("backend", ["cpu", "cuda", "amdgpu", "metal"])
def test_reach_cli_entries_forward_selected_backend_to_gs_init(entry, backend, tmp_path, monkeypatch):
    pytest.importorskip("rsl_rl")
    from examples.rl.reach.runtime import reach_backend_constant

    module = import_module("examples.rl.reach." + entry)
    recorded = {}

    def fake_init(**kwargs):
        recorded.update(kwargs)
        raise _StopAfterInit("stop after gs.init")

    monkeypatch.setattr(module, "require_genesis_runtime", lambda _gs: module.gs)
    monkeypatch.setattr(module.gs, "init", fake_init)
    if entry == "train":
        argv = ["train", "--log-dir", str(tmp_path / "run"), "-B", "4", "--max-iterations", "1", "--backend", backend]
    else:
        checkpoint = _write_dummy_reach_checkpoint(tmp_path)
        argv = [entry, "--checkpoint", str(checkpoint), "--backend", backend]
        if entry == "visualize":
            monkeypatch.setattr(module, "glb_pbr_surfaces", contextlib.nullcontext)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(_StopAfterInit):
        module.main()
    assert recorded["backend"] == reach_backend_constant(module.gs, backend)


def test_train_rejects_silent_gpu_fallback_and_destroys_genesis(tmp_path, monkeypatch):
    pytest.importorskip("rsl_rl")
    from examples.rl.reach import train

    destroyed = []
    monkeypatch.setattr(train, "require_genesis_runtime", lambda _gs: train.gs)
    monkeypatch.setattr(
        train.gs,
        "init",
        lambda **kwargs: (
            monkeypatch.setattr(train.gs, "device", torch.device("cpu"), raising=False),
            monkeypatch.setattr(train.gs, "backend", train.gs.cpu, raising=False),
        ),
    )
    monkeypatch.setattr(train.gs, "destroy", lambda: destroyed.append(True), raising=False)
    monkeypatch.setattr(sys, "argv", ["train", "--log-dir", str(tmp_path / "run"), "-B", "4", "--max-iterations", "1"])
    with pytest.raises(RuntimeError, match="use --backend cpu explicitly"):
        train.main()
    assert len(destroyed) >= 1


def test_evaluate_rejects_mismatched_summary_json_count_before_gs_init(tmp_path, monkeypatch):
    pytest.importorskip("rsl_rl")
    from examples.rl.reach import evaluate

    monkeypatch.setattr(
        evaluate,
        "require_genesis_runtime",
        lambda _gs: (_ for _ in ()).throw(AssertionError("gs should not be touched")),
    )
    with pytest.raises(SystemExit) as exc_info:
        evaluate.main(
            [
                "--checkpoint",
                str(tmp_path / "model_0.pt"),
                str(tmp_path / "model_25.pt"),
                "--seed",
                "17000",
                "17001",
                "--summary-json",
                str(tmp_path / "only_one.json"),
            ]
        )
    assert exc_info.value.code == 2


def test_evaluate_batches_multiple_checkpoints_and_seeds_on_single_env(tmp_path, monkeypatch):
    pytest.importorskip("rsl_rl")
    from examples.rl.reach import evaluate
    from ufactory.training import load_training_config, write_checkpoint_manifest

    ckpt_dir = tmp_path / "seed-7"
    ckpt_dir.mkdir()
    ckpt_a = _write_dummy_reach_checkpoint(ckpt_dir)
    ckpt_b = ckpt_dir / "model_25.pt"
    torch.save({"actor_state_dict": {"weight": 1}, "critic_state_dict": {}, "iter": 25}, ckpt_b)
    write_checkpoint_manifest(
        ckpt_b,
        training_config=load_training_config(ckpt_dir / "config.yaml"),
        executor_action_contract="normalized_joint_position_delta",
    )

    env_builds = []
    wrapped_envs = []
    loaded_iters = []
    destroyed = []

    class _FakeEnv:
        def __init__(self, **_kwargs):
            env_builds.append(True)

    class _FakeAlg:
        def load(self, loaded, *_args, **_kwargs):
            loaded_iters.append(loaded["iter"])

    class _FakeRunner:
        def __init__(self, wrapped_env, *_args, **_kwargs):
            wrapped_envs.append(wrapped_env)
            self.alg = _FakeAlg()

        def get_inference_policy(self, **_kwargs):
            return lambda obs: obs

    def _fake_eval(_env, _policy, targets):
        dist = 0.015 if len(loaded_iters) == 1 else 0.004
        return [
            {
                "index": i,
                "success": dist <= 0.010,
                "terminal_distance_m": dist,
                "elapsed_s": 0.5,
                "target_pos": [float(x) for x in targets[i].tolist()],
            }
            for i in range(len(targets))
        ]

    monkeypatch.setattr(evaluate, "require_genesis_runtime", lambda _gs: evaluate.gs)
    monkeypatch.setattr(evaluate.gs, "init", lambda **_kwargs: None)
    monkeypatch.setattr(evaluate.gs, "destroy", lambda: destroyed.append(True), raising=False)
    monkeypatch.setattr(evaluate.gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(evaluate, "require_backend", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(evaluate, "ReachEnv", _FakeEnv)
    monkeypatch.setattr(evaluate, "evaluate_fixed_targets", _fake_eval)
    monkeypatch.setitem(sys.modules, "rsl_rl", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "rsl_rl.runners", SimpleNamespace(OnPolicyRunner=_FakeRunner))
    monkeypatch.setitem(
        sys.modules,
        "ufactory.training.rsl_rl",
        SimpleNamespace(
            RslRlVecEnvWrapper=lambda e: ("wrapped", e),
            rsl_rl_inference_policy=lambda fn: fn,
        ),
    )

    reports = [tmp_path / f"r{i}.json" for i in range(4)]
    with pytest.raises(SystemExit) as exc_info:
        evaluate.main(
            [
                "--checkpoint",
                str(ckpt_a),
                str(ckpt_b),
                "--seed",
                "17000",
                "17001",
                "--episodes",
                "4",
                "-B",
                "4",
                "--min-success-rate",
                "0.95",
                "--max-mean-distance-m",
                "0.010",
                "--quiet-episodes",
                "--backend",
                "cpu",
                "--summary-json",
                *[str(path) for path in reports],
            ]
        )
    assert exc_info.value.code == 1
    assert len(env_builds) == 1
    assert len(wrapped_envs) == 2 and all(w[0] == "wrapped" for w in wrapped_envs)
    assert len(destroyed) == 1
    assert loaded_iters == [0, 25]
    payloads = [json.loads(path.read_text()) for path in reports]
    assert [(Path(p["checkpoint"]).name, p["seed"], p["passed"]) for p in payloads] == [
        ("model_0.pt", 17000, False),
        ("model_0.pt", 17001, False),
        ("model_25.pt", 17000, True),
        ("model_25.pt", 17001, True),
    ]

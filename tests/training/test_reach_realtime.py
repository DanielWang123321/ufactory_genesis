"""CPU regressions for batch independence, episode accounting and realtime pacing."""

from __future__ import annotations

import contextlib
import copy
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("genesis")
pytest.importorskip("rsl_rl")
pytest.importorskip("pyglet")

from examples.rl.reach import visualize as vis_realtime
from examples.rl.reach.env import XArm6ReachEnv
from examples.rl.reach.realtime_env import RealtimeReachEnv
from examples.rl.reach.realtime_viewer import RealtimeClock, warmup


def test_visualize_import_does_not_force_glx() -> None:
    assert os.environ.get("PYOPENGL_PLATFORM") != "glx"


@pytest.mark.parametrize("entry", ["evaluate", "visualize"])
def test_inference_requires_an_explicit_checkpoint(entry, monkeypatch, capsys):
    from importlib import import_module

    module = import_module("examples.rl.reach." + entry)
    monkeypatch.setattr(sys, "argv", [entry])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 2
    assert "--checkpoint" in capsys.readouterr().err


@pytest.mark.parametrize("entry", ["evaluate", "visualize"])
def test_missing_checkpoint_fails_before_genesis_initialization(entry, tmp_path, monkeypatch):
    from importlib import import_module

    module = import_module("examples.rl.reach." + entry)
    monkeypatch.setattr(sys, "argv", [entry, "--checkpoint", str(tmp_path / "missing.pt")])
    monkeypatch.setattr(module.gs, "init", lambda **kwargs: pytest.fail("initialized before validating the checkpoint"))
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        module.main()


def test_resume_environment_count_is_checked_before_creating_output(tmp_path, monkeypatch, capsys):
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


@pytest.mark.skipif(sys.platform != "linux", reason="X11 screen fallback is Linux-specific")
def test_default_screen_falls_back_without_randr_outputs_and_keeps_primary_selection(monkeypatch):
    from pyglet.display import xlib

    fallback = object.__new__(xlib.XlibScreen)
    primary = object.__new__(xlib.XlibScreenXrandr)
    primary._is_primary = True
    display = SimpleNamespace(_screens=[fallback])
    display.get_screens = lambda: display._screens
    monkeypatch.setattr(xlib, "_have_xrandr", True)
    assert xlib.XlibDisplay.get_default_screen(display) is fallback
    display._screens.append(primary)
    assert xlib.XlibDisplay.get_default_screen(display) is primary


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(vis_realtime.gs, "tc_float", torch.float32, raising=False)
    monkeypatch.setattr(vis_realtime.gs, "tc_int", torch.int64, raising=False)
    obj = object.__new__(RealtimeReachEnv)
    obj.num_envs, obj.num_obs, obj.num_actions = 4, 24, 6
    obj.device = torch.device("cpu")
    obj.ctrl_dt, obj.max_episode_length = 0.02, 250
    obj.action_scale, obj.action_clip, obj.max_joint_delta_rad = 0.05, 1.0, 0.01
    obj.success_distance_m, obj.success_hold_s, obj.hold_steps = 0.005, 1.0, 50
    obj.hold_steps_left = torch.zeros(4, dtype=torch.int64)
    obj.default_qpos, obj.dof_idx = torch.zeros(6), list(range(6))
    obj.joint_lower, obj.joint_upper = torch.full((6,), -1.0), torch.ones(6)
    obj.position_command = torch.zeros(4, 6)
    q, v = torch.zeros(4, 6), torch.zeros(4, 6)
    command = torch.zeros(4, 6)

    def set_position(value, _idx, *, envs_idx=None, zero_velocity=False):
        idx = slice(None) if envs_idx is None else envs_idx
        q[idx] = value
        if zero_velocity:
            v[idx] = 0

    def control(value, _idx, *, envs_idx=None):
        command[slice(None) if envs_idx is None else envs_idx] = value

    obj.robot = SimpleNamespace(
        get_dofs_position=lambda _: q,
        get_dofs_velocity=lambda _: v,
        set_dofs_position=set_position,
        set_dofs_velocity=lambda value, _: v.copy_(value),
        control_dofs_position=control,
        command=command,
    )
    obj.ee_link = SimpleNamespace(get_pos=lambda: q[:, :3])
    obj.target_marker = SimpleNamespace(set_pos=lambda *args, **kwargs: None)
    obj.scene = SimpleNamespace(ticks=0)

    def step(*, update_visualizer=True):
        obj.scene.ticks += 1

    obj.scene.step = step
    obj.scene.get_state = lambda: (q.clone(), v.clone())
    obj.scene.reset = lambda state: (q.copy_(state[0]), v.copy_(state[1]))
    obj.target_pos, obj.target_pos_lower, obj.target_pos_upper = torch.ones(4, 3), torch.ones(3), torch.full((3,), 2.0)
    obj.episode_length_buf, obj.metric_steps = torch.zeros(4, dtype=torch.int64), torch.zeros(4, dtype=torch.int64)
    obj.reward_scales = {"reach": 0.02, "action_penalty": 0.00002, "success": 2.0}
    obj.reward_functions = {name: getattr(obj, "_reward_" + name) for name in obj.reward_scales}
    obj.episode_sums = {name: torch.zeros(4) for name in obj.reward_scales}
    obj.metric_sums = {name: torch.zeros(4) for name in ("action_saturation_rate", "command_tracking_error_rad")}
    obj.extras = {}
    return obj


def test_one_arm_holds_for_50_ticks_while_other_commands_keep_updating(env):
    env.target_pos[0] = 0
    actions = torch.ones(4, 6)
    actions[0] = 0
    _, _, terminated, truncated, info = env.step(actions)
    done = terminated | truncated
    assert done.tolist() == [True, False, False, False]
    assert info["reach_done_steps"].tolist() == [1]
    assert env.hold_steps_left.tolist() == [50, 0, 0, 0]
    arrival_command = env.position_command[0].clone()
    for tick in range(50):
        previous = env.position_command[1:].clone()
        _, reward, terminated, truncated, info = env.step(torch.ones(4, 6))
        done = terminated | truncated
        assert env.scene.ticks == tick + 2
        assert not done.any()
        assert reward[0] == 0
        assert "reach_done_success" not in info
        assert torch.equal(env.position_command[0], arrival_command)
        assert torch.allclose(env.position_command[1:] - previous, torch.full((3, 6), 0.01))
        if tick < 49:
            assert torch.equal(env.target_pos[0], torch.zeros(3))
            assert env.episode_length_buf[0] == 1
            assert env.metric_steps[0] == 1
    assert env.hold_steps_left[0] == 0
    assert env.episode_length_buf[0] == 0
    assert env.metric_steps[0] == 0
    assert torch.all(env.target_pos[0] >= 1)
    env.step(torch.ones(4, 6))
    assert env.position_command[0, 0] == pytest.approx(0.01)


def test_staggered_successes_reset_independently_without_duplicate_reports(env):
    env.target_pos[0] = 0
    reported = []
    for tick in range(62):
        if tick == 10:
            env.target_pos[1] = 0
        _, _, _, _, info = env.step(torch.zeros(4, 6))
        reported.extend(info.get("reach_done_envs_idx", torch.tensor([])).tolist())
        if tick == 50:
            assert env.hold_steps_left.tolist() == [0, 10, 0, 0]
            assert torch.all(env.target_pos[0] >= 1)
            assert torch.equal(env.target_pos[1], torch.zeros(3))
        if tick == 60:
            assert env.hold_steps_left.tolist() == [0, 0, 0, 0]
    assert reported == [0, 1]
    assert env.scene.ticks == 62


def test_all_arms_success_together_counts_once_and_steps_once_per_call(env):
    env.target_pos[:] = 0
    _, reward, terminated, truncated, info = env.step(torch.zeros(4, 6))
    done = terminated | truncated
    assert done.tolist() == [True] * 4
    assert info["reach_done_envs_idx"].tolist() == [0, 1, 2, 3]
    assert torch.allclose(reward, torch.full((4,), 2.02))
    for _ in range(50):
        _, reward, terminated, truncated, _ = env.step(torch.ones(4, 6))
        done = terminated | truncated
        assert not done.any()
        assert not reward.any()
    assert env.scene.ticks == 51
    assert torch.equal(env.episode_length_buf, torch.zeros(4, dtype=torch.int64))


def test_timeout_resets_immediately_and_success_takes_precedence(env):
    env.target_pos[0] = 0
    env.episode_length_buf[:2] = 249
    _, _, terminated, truncated, info = env.step(torch.zeros(4, 6))
    done = terminated | truncated
    assert done.tolist() == [True, True, False, False]
    assert info["reach_done_success"].tolist() == [True, False]
    assert terminated.tolist() == [True, False, False, False]
    assert truncated.tolist() == [False, True, False, False]
    assert env.hold_steps_left.tolist() == [50, 0, 0, 0]
    assert env.episode_length_buf.tolist() == [250, 0, 1, 1]
    assert env.scene.ticks == 1


def test_success_threshold_remains_strictly_below_5mm(env):
    env.target_pos[:3] = torch.tensor([[0.0049, 0, 0], [0.005, 0, 0], [0.0051, 0, 0]])
    _, _, terminated, truncated, _ = env.step(torch.zeros(4, 6))
    assert (terminated | truncated).tolist() == [True, False, False, False]


def test_zero_hold_resets_on_arrival(env):
    env.hold_steps = 0
    env.target_pos[0] = 0
    _, _, terminated, truncated, _ = env.step(torch.zeros(4, 6))
    assert (terminated | truncated)[0]
    assert env.hold_steps_left[0] == 0
    assert env.episode_length_buf[0] == 0
    assert torch.all(env.target_pos[0] >= 1)


@pytest.mark.parametrize("actions", [torch.zeros(2, 6), torch.full((4, 6), float("nan"))])
def test_invalid_policy_actions_do_not_advance_scene(env, actions):
    with pytest.raises((ValueError, RuntimeError)):
        env.step(actions)
    assert env.scene.ticks == 0


def test_active_transition_matches_training_environment(env):
    # Switch the same fixture between both implementations, with no completion.
    state = env.training_state_dict()
    actions = torch.tensor([[2.0, -2.0, 0.1, -0.1, 0.0, 0.5]]).expand(4, -1)
    expected_obs, expected_reward, expected_term, expected_trunc, _ = XArm6ReachEnv.step(env, actions)
    expected_state = env.training_state_dict()
    env.load_training_state_dict(state)
    obs, reward, term, trunc, _ = env.step(actions)
    assert torch.equal(obs, expected_obs)
    assert torch.equal(reward, expected_reward)
    assert torch.equal(term | trunc, expected_term | expected_trunc)
    for key in ("position_command", "episode_length_buf", "metric_steps"):
        assert torch.equal(env.training_state_dict()[key], expected_state[key])


@pytest.mark.parametrize("fail", [False, True])
def test_warmup_restores_initial_pose_episode_and_all_rng_states(env, fail):
    env.target_pos[0] = 0
    state = copy.deepcopy(env.training_state_dict())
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
            warmup(env, policy)
    else:
        warmup(env, policy)
    restored = env.training_state_dict()
    for key in ("joint_pos", "joint_vel", "position_command", "episode_length_buf", "target_pos", "metric_steps"):
        assert torch.equal(restored[key], state[key])
    for group in ("episode_sums", "metric_sums"):
        for key in state[group]:
            assert torch.equal(restored[group][key], state[group][key])
    assert not env.hold_steps_left.any()
    assert torch.equal(torch.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert np.array_equal(np.random.get_state()[1], numpy_state[1])


def test_realtime_clock_delays_deadline_after_overrun(monkeypatch):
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
    from importlib import import_module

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


def test_warmup_on_cpu_never_touches_cuda_rng(env, monkeypatch):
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
    warmup(env, lambda _obs: torch.zeros(4, 6))


def test_evaluate_rejects_mismatched_summary_json_count_before_gs_init(tmp_path, monkeypatch):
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
    import json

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
    loaded_iters = []
    destroyed = []

    class _FakeEnv:
        def __init__(self, **_kwargs):
            env_builds.append(True)

    class _FakeAlg:
        def load(self, loaded, *_args, **_kwargs):
            loaded_iters.append(loaded["iter"])

    class _FakeRunner:
        def __init__(self, *_args, **_kwargs):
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
    monkeypatch.setattr(evaluate, "OnPolicyRunner", _FakeRunner)
    monkeypatch.setattr(evaluate, "evaluate_fixed_targets", _fake_eval)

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
    assert len(destroyed) == 1
    assert loaded_iters == [0, 25]
    payloads = [json.loads(path.read_text()) for path in reports]
    assert [(Path(p["checkpoint"]).name, p["seed"], p["passed"]) for p in payloads] == [
        ("model_0.pt", 17000, False),
        ("model_0.pt", 17001, False),
        ("model_25.pt", 17000, True),
        ("model_25.pt", 17001, True),
    ]


def test_realtime_viewer_falls_back_from_zero_display_size(monkeypatch):
    from examples.rl.reach import realtime_viewer
    from ufactory.visualization.viewer import resolve_default_viewer_res

    monkeypatch.setattr(realtime_viewer.gs.utils, "try_get_display_size", lambda: (0, 0, 1.0), raising=False)
    viewer_api = SimpleNamespace(default_aspect_ratio=0.75, default_height_ratio=0.5)

    assert resolve_default_viewer_res(realtime_viewer.gs, viewer_api) == (640, 480)


def test_set_viewer_save_directory_supports_legacy_and_1_5_1_windows(tmp_path):
    from examples.rl.reach.realtime_viewer import set_viewer_save_directory

    legacy_window = SimpleNamespace(viewer_flags={})
    set_viewer_save_directory(legacy_window, tmp_path / "legacy")
    assert legacy_window.viewer_flags["save_directory"] == str(tmp_path / "legacy")

    modern_window = SimpleNamespace(_save_directory=None)
    set_viewer_save_directory(modern_window, tmp_path / "modern")
    assert modern_window._save_directory == str(tmp_path / "modern")

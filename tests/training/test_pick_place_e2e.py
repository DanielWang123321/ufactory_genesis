"""Control and artifact regression tests for end-to-end pick-place PPO."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.training import (
    ArtifactError,
    load_training_config,
    validate_checkpoint_artifacts,
    write_checkpoint_manifest,
    write_training_config,
)
from ufactory.training.pick_place_config import PICK_PLACE_ACTION_CONTRACT


def controller(monkeypatch):
    torch = pytest.importorskip("torch")
    from examples.rl.pick_place.runtime import configure_runtime

    configure_runtime()
    pytest.importorskip("genesis")
    from examples.rl.pick_place import env as module
    from examples.rl.pick_place.env import XArm6PickPlaceEnv

    env = XArm6PickPlaceEnv.__new__(XArm6PickPlaceEnv)
    env.num_envs, env.num_actions = 2, 4
    env.action_scale, env.gap_action_scale, env.setpoint_leash_m = 0.005, 0.003, 0.025
    env.close_floor_gap_m, env.g2_speed_percent, env.g2_force_percent, env.ctrl_dt = 0.012, 50, 50, 0.02
    env.arm_dof_idx, env.gripper_dof_idx = list(range(6)), [6]
    env.ee_setpoint = torch.tensor([[0.3, 0.0, 0.3], [0.3, 0.3, 0.19]])
    env.gap_cmd = torch.tensor([0.04, 0.025])
    env.q_target = torch.zeros(2, 6)
    env.workspace_lower = torch.tensor([0.1, -0.35, -0.02])
    env.workspace_upper = torch.tensor([0.65, 0.35, 0.55])
    env.ee_link = SimpleNamespace(get_pos=lambda: env.ee_setpoint.clone())
    env.robot = SimpleNamespace(control_dofs_position=lambda *args: None)
    env.g2_controller = SimpleNamespace(command=lambda *args: None)
    env.last_actions = torch.zeros(2, 4)
    env._solve_ik = lambda target: (env.q_target.clone(), torch.zeros(2, dtype=torch.bool))
    monkeypatch.setattr(module, "apply_batch_control", lambda *args: None)
    return env


def test_all_four_channels_work_at_pickup_and_placement(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    old = env.ee_setpoint.clone()
    gap = env.gap_cmd.clone()
    actions = torch.tensor([[0.5, -0.5, -0.5, -0.5], [-0.5, 0.5, 0.5, 0.5]])
    env._apply_action(actions, torch.tensor([0.05, 0.03]))
    torch.testing.assert_close(env.ee_setpoint, old + actions[:, :3] * 0.005)
    torch.testing.assert_close(env.gap_cmd, gap + actions[:, 3] * 0.003)
    env._apply_action(-actions, torch.tensor([0.04, 0.04]))
    torch.testing.assert_close(env.ee_setpoint, old)
    torch.testing.assert_close(env.gap_cmd, gap)


def test_zero_actions_hold_commands_despite_measured_drift(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    old = env.ee_setpoint.clone()
    gap, q = env.gap_cmd.clone(), env.q_target.clone()
    env.ee_link = SimpleNamespace(get_pos=lambda: old + 0.04)
    env._apply_action(torch.zeros(2, 4), torch.tensor([0.08, 0.01]))
    torch.testing.assert_close(env.ee_setpoint, old, rtol=0, atol=0)
    torch.testing.assert_close(env.gap_cmd, gap, rtol=0, atol=0)
    torch.testing.assert_close(env.q_target, q, rtol=0, atol=0)


def test_approach_potential_prefers_open_gap_until_grasp_alignment(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    from examples.rl.pick_place import env as module

    obj = torch.tensor([[0.3, 0.0, 0.015]]).repeat(2, 1)
    pads = obj.clone()
    pads[:, 2] = 0.05
    env.obj = SimpleNamespace(get_pos=lambda: obj, get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1))
    monkeypatch.setattr(module, "pad_centers", lambda *args: (pads, pads))
    env.g2_model, env.left_finger_link, env.right_finger_link = None, None, None
    env.pre_grasp_gap_m, env.reward_scales = 0.05, {}
    env.target_xy = torch.tensor([[0.3, 0.3]])
    env.forces = torch.zeros(2, 2)
    env.place_rewarded = torch.zeros(2, dtype=torch.bool)
    env.metrics = SimpleNamespace(
        max_held_z=torch.full((2,), 0.015),
        ever_lifted_clear=torch.zeros(2, dtype=torch.bool),
        release_confirmed=torch.zeros(2, dtype=torch.bool),
        touchdown_seen=torch.zeros(2, dtype=torch.bool),
        touchdown_ee_z=torch.zeros(2),
        hold_steps=torch.zeros(2, dtype=torch.long),
        required_hold_steps=10,
        place_clearance=0.002,
        release_max_height=0.003,
    )
    env.measured_gap = lambda: torch.tensor([0.05, 0.012])
    potential = env._potential()
    assert potential[0] > potential[1] + 1.0
    # Once aligned, starting to close (50 -> 44 mm) and grasping must both increase potential monotonically.
    pads[:, 2] = 0.027
    env.gap_cmd = torch.tensor([0.050, 0.044])
    env.measured_gap = lambda: torch.tensor([0.050, 0.044])
    closing = env._potential()
    assert closing[1] > closing[0] + 0.1
    env.measured_gap = lambda: torch.tensor([0.05, 0.03])
    env.forces[1] = 2.0
    potential = env._potential()
    assert potential[1] > potential[0] + 2.0
    # A held cube at transport height still needs a usable descent signal.
    # Move pads with the cube so this tests placement rather than approach.
    obj[:, 1] = 0.3
    obj[:, 2] = torch.tensor([0.36, 0.35])
    pads[:] = obj
    env.metrics.ever_lifted_clear[:] = True
    env.measured_gap = lambda: torch.full((2,), 0.03)
    env.forces[:] = 2.0
    potential = env._potential()
    assert potential[1] > potential[0] + 0.001
    # Even at the closed command floor (gap_cmd=12 mm), less-negative gripper
    # actions must increase potential so PPO can escape negative saturation.
    obj[:, 2] = 0.017
    pads[:] = obj
    env.gap_cmd = torch.tensor([0.012, 0.012])
    env.last_actions = torch.tensor([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, -0.2]])
    potential = env._potential()
    assert potential[1] > potential[0] + 0.1
    # Opening must provide progress while the command traverses the preload
    # below measured gap; otherwise PPO cannot discover release from a hold.
    env.last_actions = torch.zeros(2, 4)
    env.gap_cmd = torch.tensor([0.012, 0.015])
    potential = env._potential()
    assert potential[1] > potential[0] + 0.01
    # Unclamping one or both fingers at the target table before release
    # confirmation must continue increasing potential rather than dipping.
    env.forces = torch.tensor([[20.0, 20.0], [0.0, 20.0]])
    env.gap_cmd = torch.tensor([0.030, 0.033])
    potential = env._potential()
    assert potential[1] > potential[0] + 0.01
    # Detaching fingers and opening to 50 mm at the target table must strictly
    # beat re-closing onto the resting cube after release confirmation.
    obj[:, 2] = 0.015
    pads[:, 2] = torch.tensor([0.027, 0.040])
    env.place_rewarded[:] = True
    env.metrics.release_confirmed[:] = True
    env.forces = torch.tensor([[2.0, 2.0], [0.0, 0.0]])
    env.gap_cmd = torch.tensor([0.015, 0.050])
    env.measured_gap = lambda: torch.tensor([0.030, 0.050])
    potential = env._potential()
    assert potential[1] > potential[0] + 5.0


def test_distant_spawn_lift_has_no_negative_transit_potential_jump(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    from examples.rl.pick_place import env as module

    spawns = torch.tensor([[0.50, -0.20], [0.30, 0.20]])
    obj = torch.tensor([[0.50, -0.20, 0.080], [0.30, 0.20, 0.080]])
    pads = obj.clone()
    env.obj = SimpleNamespace(get_pos=lambda: obj, get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1))
    monkeypatch.setattr(module, "pad_centers", lambda *args: (pads, pads))
    env.g2_model, env.left_finger_link, env.right_finger_link = None, None, None
    env.pre_grasp_gap_m, env.reward_scales = 0.05, {}
    env.target_xy = torch.tensor([[0.3, 0.3]])
    env.forces = torch.full((2, 2), 2.0)
    env.place_rewarded = torch.zeros(2, dtype=torch.bool)
    env.metrics = SimpleNamespace(
        spawn_xy=spawns.clone(),
        max_held_z=torch.full((2,), 0.080),
        ever_lifted_clear=torch.zeros(2, dtype=torch.bool),
        release_confirmed=torch.zeros(2, dtype=torch.bool),
        touchdown_seen=torch.zeros(2, dtype=torch.bool),
        touchdown_ee_z=torch.zeros(2),
        hold_steps=torch.zeros(2, dtype=torch.long),
        required_hold_steps=10,
        place_clearance=0.002,
        release_max_height=0.003,
    )
    env.measured_gap = lambda: torch.full((2,), 0.03)
    before_lift_flag = env._potential()
    env.metrics.ever_lifted_clear[:] = True
    after_lift_flag = env._potential()
    assert torch.all(after_lift_flag >= before_lift_flag)
    # Moving 50 mm closer to target from any spawn increases potential equally in transit term.
    obj[:, 1] += 0.05
    pads[:] = obj
    moved_closer = env._potential()
    assert torch.all(moved_closer > after_lift_flag + 0.35)
    # When horizontally far from a resting cube, hovering at z=65 mm beats diving to z=25 mm.
    env.metrics.ever_lifted_clear[:] = False
    env.metrics.max_held_z[:] = 0.015
    env.forces[:] = 0.0
    env.gap_cmd = torch.full((2,), 0.05)
    env.measured_gap = lambda: torch.full((2,), 0.05)
    obj[:] = torch.tensor([[0.50, -0.20, 0.015], [0.50, -0.20, 0.015]])
    env.metrics.spawn_xy[:] = obj[:, :2]
    pads[:] = torch.tensor([[0.30, 0.00, 0.065], [0.30, 0.00, 0.025]])
    far_potential = env._potential()
    assert far_potential[0] > far_potential[1] + 0.3
    # Once horizontally aligned over the spawn (even at 8 mm offset), open-gripper
    # descent from hover (65 mm -> 45 mm -> 25 mm) must be strictly monotonic.
    pads[:] = torch.tensor([[0.508, -0.20, 0.065], [0.508, -0.20, 0.045]])
    hover_vs_mid = env._potential()
    assert hover_vs_mid[1] > hover_vs_mid[0] + 0.8
    pads[:] = torch.tensor([[0.508, -0.20, 0.045], [0.508, -0.20, 0.025]])
    mid_vs_grasp = env._potential()
    assert mid_vs_grasp[1] > mid_vs_grasp[0] + 0.9
    # Even at an 8 mm horizontal offset at grasp height, closing from 50 -> 44 mm
    # must increase potential while opening wider (50 -> 60 mm) must decrease it.
    pads[:] = torch.tensor([[0.508, -0.20, 0.025], [0.508, -0.20, 0.025]])
    env.gap_cmd = torch.tensor([0.050, 0.044])
    env.measured_gap = lambda: torch.tensor([0.050, 0.044])
    close_at_8mm = env._potential()
    assert close_at_8mm[1] > close_at_8mm[0] + 0.1
    env.gap_cmd = torch.tensor([0.050, 0.060])
    env.measured_gap = lambda: torch.tensor([0.050, 0.060])
    open_wider_at_8mm = env._potential()
    assert open_wider_at_8mm[0] > open_wider_at_8mm[1] + 0.3
    # Lowering a held cube across release_max_height over the target with a 12 mm
    # horizontal pad grasp offset must strictly increase potential without a cliff.
    env.metrics.ever_lifted_clear[:] = True
    env.metrics.max_held_z[:] = 0.080
    env.forces[:] = 2.0
    env.gap_cmd = torch.full((2,), 0.012)
    env.measured_gap = lambda: torch.full((2,), 0.030)
    obj[:] = torch.tensor([[0.30, 0.30, 0.022], [0.30, 0.30, 0.017]])
    pads[:] = obj.clone()
    pads[:, 0] += 0.012
    descent_across_at_table = env._potential()
    assert descent_across_at_table[1] > descent_across_at_table[0] + 0.5
    # Before ever_lifted_clear, lowering a held cube from 35 mm back to 15 mm must lose lift potential.
    env.metrics.ever_lifted_clear[:] = False
    env.metrics.max_held_z[:] = 0.035
    obj[:] = torch.tensor([[0.50, -0.20, 0.035], [0.50, -0.20, 0.015]])
    pads[:] = obj.clone()
    partial_lift = env._potential()
    assert partial_lift[0] > partial_lift[1] + 0.5


def test_make_spawns_is_deterministic_and_within_configured_bounds():
    pytest.importorskip("genesis")
    import numpy as np

    from examples.rl.pick_place.evaluate import make_spawns

    first = make_spawns(64, seed=17000)
    second = make_spawns(64, seed=17000)
    other = make_spawns(64, seed=18001)
    assert first.shape == (64, 2)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)
    assert np.all((first[:, 0] >= 0.30) & (first[:, 0] <= 0.50))
    assert np.all((first[:, 1] >= -0.20) & (first[:, 1] <= 0.20))
    assert float(np.std(first[:, 0])) > 0.03
    assert float(np.std(first[:, 1])) > 0.06


def test_rejected_ik_keeps_command_and_gap_remains_active(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    old = env.ee_setpoint.clone()
    env._solve_ik = lambda target: (env.q_target, torch.ones(2, dtype=torch.bool))
    env._apply_action(torch.ones(2, 4), torch.tensor([0.03, 0.03]))
    torch.testing.assert_close(env.ee_setpoint, old)
    torch.testing.assert_close(env.gap_cmd, torch.tensor([0.043, 0.028]))


def test_identical_clipped_actions_have_a_gradient_out_of_saturation(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    env.action_clip, env.reward_scales = 1.0, {}
    raw = torch.tensor([[-1.7, -0.6, -1.0, -2.5], [-1.0, -0.6, -1.0, -1.0]])
    torch.testing.assert_close(raw[0].clamp(-1, 1), raw[1].clamp(-1, 1))
    penalty = env._action_penalty(raw)
    assert penalty[0] > penalty[1] + 0.25
    # Within the command bounds, the regularizer remains the existing small
    # action cost; all four channels still control the environment directly.
    torch.testing.assert_close(penalty[1], 0.001 * raw[1].square().sum())


def test_get_observations_uses_obs_forces_without_polluting_ground_truth(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    from examples.rl.pick_place import env as module

    obj = torch.tensor([[0.3, 0.0, 0.015]]).repeat(2, 1)
    pads = obj.clone()
    env.obj = SimpleNamespace(
        get_pos=lambda: obj,
        get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
        get_vel=lambda: torch.zeros(2, 3),
        get_ang=lambda: torch.zeros(2, 3),
    )
    env.robot = SimpleNamespace(
        get_dofs_position=lambda _idx: torch.zeros(2, 6),
        get_dofs_velocity=lambda _idx: torch.zeros(2, 6),
    )
    env.ee_link = SimpleNamespace(get_pos=lambda: env.ee_setpoint.clone(), get_vel=lambda: torch.zeros(2, 3))
    monkeypatch.setattr(module, "pad_centers", lambda *args: (pads, pads))
    env.g2_model, env.left_finger_link, env.right_finger_link = None, None, None
    env.target_xy = torch.tensor([[0.3, 0.3]])
    env.measured_gap = lambda: torch.full((2,), 0.03)
    env.num_obs = 70
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.max_episode_length = 400
    env.contact_rewarded = torch.zeros(2, dtype=torch.bool)
    env.place_rewarded = torch.zeros(2, dtype=torch.bool)
    env.table_force = torch.zeros(2)
    env.robot_table_force = torch.zeros(2)
    env.forces = torch.tensor([[0.0, 0.0], [10.0, 10.0]])
    env.obs_forces = torch.tensor([[4.0, 6.0], [2.0, 8.0]])
    env.metrics = SimpleNamespace(
        finger_contact=torch.zeros(2, 2, dtype=torch.bool),
        max_drag=torch.zeros(2),
        max_tilt_deg=torch.zeros(2),
        hold_steps=torch.zeros(2, dtype=torch.long),
        required_hold_steps=10,
        ever_carried=torch.zeros(2, dtype=torch.bool),
        ever_lifted_clear=torch.zeros(2, dtype=torch.bool),
        max_press=torch.zeros(2),
        touchdown_seen=torch.zeros(2, dtype=torch.bool),
        touchdown_ee_z=torch.zeros(2),
        release_height=torch.zeros(2),
        release_confirmed=torch.zeros(2, dtype=torch.bool),
        high_release=torch.zeros(2, dtype=torch.bool),
        max_held_z=torch.full((2,), 0.015),
    )
    obs = env.get_observations()
    assert obs.shape == (2, 70)
    # Force observation occupies dims 45..46 (before 2-dim finger_contact at 47..48).
    torch.testing.assert_close(obs[:, 45:47], (env.obs_forces / 20).clamp(0, 1))


def artifact(tmp_path: Path, env: dict, contract: str):
    torch = pytest.importorskip("torch")
    config = tmp_path / "config.yaml"
    write_training_config(config, task="pick_place", robot_key="xarm6_1305", env=env, reward={}, robot={}, train={})
    checkpoint = tmp_path / "model_0.pt"
    torch.save({"actor_state_dict": {}, "critic_state_dict": {}}, checkpoint)
    write_checkpoint_manifest(
        checkpoint, training_config=load_training_config(config), executor_action_contract=contract
    )
    return checkpoint, config


def test_old_phase_checkpoint_requires_retraining(tmp_path):
    for old_ver, old_obs, old_contract in (
        (2, 42, "phase_guarded_cartesian_and_g2_gap_delta"),
        (3, 70, "cartesian_and_g2_gap_delta_v3"),
        (4, 70, "cartesian_and_g2_gap_delta_v4"),
    ):
        env = {"env_version": old_ver, "num_obs": old_obs, "num_actions": 4, "physics_profile": G2_PHYSICS_PROFILE}
        checkpoint, config = artifact(tmp_path, env, old_contract)
        with pytest.raises(ArtifactError, match="v5.*retrain"):
            validate_checkpoint_artifacts(
                checkpoint,
                config,
                expected_task="pick_place",
                expected_runtime_env={"env_version": 5},
            )


@pytest.mark.parametrize(
    "field,value",
    [
        ("action_scale", 0.01),
        ("press_limit_m", 0.002),
        ("control", "guarded"),
        ("contact_force_sensor", {"delay": 0.02, "noise": 0.05}),
    ],
)
def test_v3_control_contract_is_validated(tmp_path, field, value):
    env = {
        "task_name": "pick_place",
        "env_version": 5,
        "num_obs": 70,
        "num_actions": 4,
        "action_scale": 0.005,
        "press_limit_m": 0.001,
        "control": "cartesian_and_g2_gap_increment",
        "physics_profile": G2_PHYSICS_PROFILE,
    }
    checkpoint, config = artifact(tmp_path, env, PICK_PLACE_ACTION_CONTRACT)
    expected = deepcopy(env)
    expected[field] = value
    with pytest.raises(ArtifactError, match="runtime config body"):
        validate_checkpoint_artifacts(checkpoint, config, expected_task="pick_place", expected_runtime_env=expected)


def test_v3_manifest_rejects_wrong_executor(tmp_path):
    env = {
        "task_name": "pick_place",
        "env_version": 5,
        "num_obs": 70,
        "num_actions": 4,
        "physics_profile": G2_PHYSICS_PROFILE,
    }
    checkpoint, config = artifact(tmp_path, env, "guarded")
    with pytest.raises(ArtifactError, match="action contract"):
        validate_checkpoint_artifacts(checkpoint, config)


def test_v3_checkpoint_loads_when_contract_matches(tmp_path):
    from ufactory.training import build_pick_place_task_configs, validate_and_load_rsl_checkpoint

    recipe = Path(__file__).resolve().parents[2] / "examples/rl/pick_place/recipe.yaml"
    expected, _, _ = build_pick_place_task_configs("xarm6", recipe_path=recipe)
    assert expected["substeps"] == 2
    assert expected["sim_rate_hz"] == pytest.approx(250.0)
    assert expected["g2_physics"]["rate_hz"] == 250.0
    assert expected["constraint_time_constant_s"] == pytest.approx(0.005)
    checkpoint, config = artifact(tmp_path, expected, PICK_PLACE_ACTION_CONTRACT)
    state, saved, manifest = validate_and_load_rsl_checkpoint(
        checkpoint,
        config,
        expected_task="pick_place",
        expected_runtime_env=expected,
        expected_runtime_config_sha256=expected["runtime_config_sha256"],
    )
    assert state == {"actor_state_dict": {}, "critic_state_dict": {}}
    assert saved["env"] == expected
    assert manifest.executor_action_contract == PICK_PLACE_ACTION_CONTRACT
    with checkpoint.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ArtifactError, match="checkpoint hash"):
        validate_checkpoint_artifacts(checkpoint, config, expected_runtime_env=expected)


def test_public_pick_place_policy_samples_stay_finite_and_bounded() -> None:
    torch = pytest.importorskip("torch")
    from importlib import metadata

    from packaging.version import Version
    from tensordict import TensorDict

    from ufactory.training import load_training_recipe

    pytest.importorskip("rsl_rl")
    try:
        version = Version(metadata.version("rsl-rl-lib"))
    except metadata.PackageNotFoundError:
        pytest.skip("rsl-rl-lib is not installed")
    if version < Version("5.4.2"):
        pytest.skip("requires rsl-rl-lib >= 5.4.2")

    from rsl_rl.models import MLPModel

    recipe = load_training_recipe(Path(__file__).resolve().parents[2] / "examples/rl/pick_place/recipe.yaml")
    obs = TensorDict({"policy": torch.randn(4096, 70)}, batch_size=[4096])
    actor_cfg = deepcopy(recipe["train"]["actor"])
    assert actor_cfg.pop("class_name") == "MLPModel"
    actor = MLPModel(
        obs,
        recipe["train"]["obs_groups"],
        "actor",
        output_dim=4,
        **actor_cfg,
    )
    stochastic = actor(obs, stochastic_output=True)
    deterministic = actor(obs, stochastic_output=False)
    assert stochastic.shape == (4096, 4)
    assert deterministic.shape == (4096, 4)
    assert torch.isfinite(stochastic).all()
    assert torch.isfinite(deterministic).all()
    assert float(stochastic.std().item()) > 0.0
    assert not torch.allclose(stochastic, deterministic)


def test_fixed_learning_rate_guard_checks_every_update() -> None:
    torch = pytest.importorskip("torch")
    from examples.rl.pick_place.train import _install_fixed_learning_rate_guard

    parameter = torch.nn.Parameter(torch.tensor([0.0]))
    optimizer = torch.optim.Adam([parameter], lr=3e-5)
    algorithm = SimpleNamespace(
        learning_rate=3e-5,
        optimizer=optimizer,
        update=lambda: "ok",
    )
    runner = SimpleNamespace(alg=algorithm)
    cfg = {"algorithm": {"schedule": "fixed", "learning_rate": 3e-5}}
    _install_fixed_learning_rate_guard(runner, cfg)
    assert runner.alg.update() == "ok"

    def changes_rate() -> None:
        runner.alg.learning_rate = 1e-3
        optimizer.param_groups[0]["lr"] = 1e-3

    runner.alg.update = changes_rate
    _install_fixed_learning_rate_guard(runner, cfg)
    with pytest.raises(RuntimeError, match="fixed learning rate changed after"):
        runner.alg.update()


def test_checkpoint_ranking_and_acceptance_use_pressing():
    pytest.importorskip("genesis")
    from examples.rl.pick_place.evaluate import acceptance_passed, checkpoint_score

    def summary(success, press, error, touchdown=1.0, high_release=0.0):
        return {
            "success_rate": success,
            "touchdown_seen_rate": touchdown,
            "high_release_rate": high_release,
            "press_mm": {"max": press},
            "target_error_mm": {"mean": error},
        }

    assert checkpoint_score(summary(1.0, 0.2, 5.0)) > checkpoint_score(summary(1.0, 0.8, 1.0))
    assert checkpoint_score(summary(1.0, 0.8, 5.0)) > checkpoint_score(summary(0.98, 0.2, 1.0))
    assert checkpoint_score(summary(0.0, 1.04, 3.3, touchdown=1.0)) > checkpoint_score(
        summary(0.0, 0.0, 3.5, touchdown=0.0)
    )
    assert acceptance_passed(summary(63 / 64, 1.0, 5.0))
    assert not acceptance_passed(summary(62 / 64, 0.5, 5.0))
    assert not acceptance_passed(summary(1.0, 1.01, 5.0))


def test_three_seed_runner_preserves_failed_evaluation_and_still_records(monkeypatch, tmp_path):
    import json
    import subprocess

    from examples.rl.pick_place import run_seeds

    monkeypatch.setattr(run_seeds, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["run_seeds"])
    commands = []

    def run(command, log):
        commands.append(command)
        module = command[3]
        if module.endswith(".train"):
            assert command[command.index("--max-iterations") + 1] == "2000"
            assert command[command.index("-B", 4) + 1] == "2048"
            assert command[command.index("--eval-interval") + 1] == "50"
            assert "--resume" not in command
            name = command[command.index("-e") + 1]
            (tmp_path / name).mkdir()
        else:
            out = Path(command[command.index("--out") + 1])
            failed = "s2" in str(out) and module.endswith(".evaluate")
            out.write_text(json.dumps({"passed": not failed}))
            if module.endswith(".evaluate"):
                assert command[command.index("--episodes") + 1] == "64"
            else:
                assert command[command.index("-B", 4) + 1] == "1"
                assert "--record" in command
            if failed:
                raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(run_seeds, "run", run)
    with pytest.raises(SystemExit) as error:
        run_seeds.main()
    assert error.value.code == 1
    assert len(commands) == 9
    report = json.loads((tmp_path / "e2e_validation" / "summary.json").read_text())
    assert set(report["seeds"]) == {"1", "2", "3"}
    assert not report["passed"]
    assert report["seeds"]["1"]["passed"] and report["seeds"]["3"]["passed"]
    assert "glb" in report["seeds"]["2"]


def test_outer_margin_linear_spring_relaxes_without_dead_zone(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    env.obj = SimpleNamespace(
        get_pos=lambda: torch.tensor([[0.30, 0.00, 0.080], [0.30, 0.00, 0.080]]),
        get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
    )
    env.target_xy = torch.tensor([[0.3, 0.3]])
    env.near_table_m = 0.020
    env.metrics = SimpleNamespace(
        ever_lifted_clear=torch.tensor([True, True]),
        release_confirmed=torch.tensor([False, False]),
        high_release=torch.tensor([False, False]),
        touchdown_seen=torch.tensor([False, False]),
        touchdown_ee_z=torch.zeros(2),
        hold_steps=torch.zeros(2, dtype=torch.long),
        contact_steps=torch.zeros(2, dtype=torch.long),
        ever_carried=torch.tensor([True, True]),
        target_tol=0.020,
        place_clearance=0.002,
        release_max_height=0.003,
    )
    # Env 0 inside inner box -> zero spring drift; Env 1 above soft ceiling z=0.262 -> spring pulls back smoothly.
    env.ee_setpoint = torch.tensor([[0.35, 0.10, 0.24], [0.35, 0.10, 0.29]])
    env.ee_link = SimpleNamespace(get_pos=lambda: env.ee_setpoint.clone())
    env._apply_action(torch.zeros(2, 4), torch.tensor([0.03, 0.03]))
    torch.testing.assert_close(env.ee_setpoint[0], torch.tensor([0.35, 0.10, 0.24]))
    assert env.ee_setpoint[1, 2].item() == pytest.approx(0.29 - 0.16 * (0.29 - 0.262), abs=1e-6)


def test_unclamping_ratchet_blocks_negative_jitter_only_after_unclamp_starts(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    env.obj = SimpleNamespace(
        get_pos=lambda: torch.tensor([[0.30, 0.30, 0.016], [0.30, 0.30, 0.016]]),
        get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
    )
    env.target_xy = torch.tensor([[0.3, 0.3]])
    env.near_table_m = 0.020
    env.metrics = SimpleNamespace(
        ever_lifted_clear=torch.tensor([True, True]),
        release_confirmed=torch.tensor([False, False]),
        high_release=torch.tensor([False, False]),
        touchdown_seen=torch.tensor([True, True]),
        touchdown_ee_z=torch.tensor([0.185, 0.185]),
        hold_steps=torch.zeros(2, dtype=torch.long),
        contact_steps=torch.zeros(2, dtype=torch.long),
        ever_carried=torch.tensor([True, True]),
        target_tol=0.020,
        place_clearance=0.002,
        release_max_height=0.003,
    )
    # Env 0 is still clamped (gap_cmd=0.015 < measured 0.030); Env 1 has started unclamping (gap_cmd=0.031 >= measured 0.030).
    env.gap_cmd = torch.tensor([0.015, 0.031])
    env._apply_action(torch.tensor([[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, -1.0]]), torch.tensor([0.030, 0.030]))
    assert env.gap_cmd[0].item() == pytest.approx(0.012, abs=1e-6)
    assert env.gap_cmd[1].item() == pytest.approx(0.031, abs=1e-6)


def test_c10_lift_drive_gives_positive_gradient_at_negative_az_and_no_drop_at_lift(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    from examples.rl.pick_place import env as module

    obj = torch.tensor([[0.35, 0.0, 0.019], [0.35, 0.0, 0.019]])
    pads = obj.clone()
    env.obj = SimpleNamespace(get_pos=lambda: obj, get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1))
    monkeypatch.setattr(module, "pad_centers", lambda *args: (pads, pads))
    env.g2_model, env.left_finger_link, env.right_finger_link = None, None, None
    env.pre_grasp_gap_m, env.reward_scales = 0.05, {"lift_drive_potential": 1.2}
    env.target_xy = torch.tensor([[0.3, 0.3]])
    env.forces = torch.full((2, 2), 4.0)
    env.place_rewarded = torch.zeros(2, dtype=torch.bool)
    env.gap_cmd = torch.full((2,), 0.015)
    env.measured_gap = lambda: torch.full((2,), 0.030)
    env.metrics = SimpleNamespace(
        spawn_xy=obj[:, :2].clone(),
        max_held_z=torch.full((2,), 0.019),
        ever_lifted_clear=torch.zeros(2, dtype=torch.bool),
        ever_carried=torch.zeros(2, dtype=torch.bool),
        contact_steps=torch.tensor([5, 5], dtype=torch.long),
        release_confirmed=torch.zeros(2, dtype=torch.bool),
        touchdown_seen=torch.zeros(2, dtype=torch.bool),
        touchdown_ee_z=torch.zeros(2),
        hold_steps=torch.zeros(2, dtype=torch.long),
        required_hold_steps=10,
        place_clearance=0.002,
        release_max_height=0.003,
    )
    # Even when both sampled a_z < 0 (clamped physically to 0), less-negative a_z must raise potential.
    env.last_actions = torch.tensor([[0.0, 0.0, -1.0, 0.0], [0.0, 0.0, -0.2, 0.0]])
    pot_neg = env._potential()
    assert pot_neg[1] > pot_neg[0] + 0.4

    # Crossing ever_lifted_clear must never cause a negative jump in lift_drive.
    obj[:, 2] = 0.080
    pads[:] = obj
    env.metrics.max_held_z[:] = 0.080
    before = env._potential()
    env.metrics.ever_lifted_clear[:] = True
    after = env._potential()
    assert torch.all(after >= before)


def test_c10_lift_off_xy_damping_active_only_below_15mm(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    # Env 0 cube at 4 mm clearance (< 15 mm) -> damped by 0.35; Env 1 at 25 mm (>= 15 mm) -> full 1.0 XY control.
    env.obj = SimpleNamespace(
        get_pos=lambda: torch.tensor([[0.35, 0.00, 0.019], [0.35, 0.00, 0.040]]),
        get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
    )
    env.target_xy = torch.tensor([[0.3, 0.3]])
    env.near_table_m = 0.020
    env.metrics = SimpleNamespace(
        ever_lifted_clear=torch.tensor([False, False]),
        release_confirmed=torch.tensor([False, False]),
        high_release=torch.tensor([False, False]),
        touchdown_seen=torch.tensor([False, False]),
        touchdown_ee_z=torch.zeros(2),
        hold_steps=torch.zeros(2, dtype=torch.long),
        contact_steps=torch.tensor([5, 5], dtype=torch.long),
        ever_carried=torch.tensor([False, True]),
        target_tol=0.020,
        place_clearance=0.002,
        release_max_height=0.003,
    )
    env.ee_setpoint = torch.tensor([[0.35, 0.00, 0.20], [0.35, 0.00, 0.22]])
    env.ee_link = SimpleNamespace(get_pos=lambda: env.ee_setpoint.clone())
    env._apply_action(torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]), torch.tensor([0.03, 0.03]))
    assert env.ee_setpoint[0, 0].item() == pytest.approx(0.35 + 0.35 * 0.005, abs=1e-6)
    assert env.ee_setpoint[1, 0].item() == pytest.approx(0.35 + 1.00 * 0.005, abs=1e-6)


def test_c10_lift_only_potential_zero_at_rest_and_positive_when_lifted(monkeypatch):
    torch = pytest.importorskip("torch")
    env = controller(monkeypatch)
    # Env 0 rests on table (0 mm), Env 1 lifted cleanly to 25 mm.
    env.obj = SimpleNamespace(
        get_pos=lambda: torch.tensor([[0.35, 0.00, 0.015], [0.35, 0.00, 0.040]]),
        get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
    )
    env.forces = torch.tensor([[4.0, 4.0], [4.0, 4.0]])
    env.reward_scales = {"lift_potential": 40.0}
    env.metrics = SimpleNamespace(
        max_held_z=torch.tensor([0.015, 0.040]),
        ever_lifted_clear=torch.tensor([False, False]),
    )
    lift_pot = env._lift_only_potential()
    assert lift_pot[0].item() == pytest.approx(0.0, abs=1e-7)
    assert lift_pot[1].item() == pytest.approx(40.0 * 0.025, abs=1e-6)


@pytest.mark.gpu
def test_c10_gpu_flange_limits_and_finite_horizon_timeout() -> None:
    import json
    import subprocess
    import sys
    import textwrap

    pytest.importorskip("genesis")
    from ufactory.training.pick_place_config import PRE_LIFT_PAD_FLOOR_Z, TOUCHDOWN_REF_MARGIN_Z

    project_root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent(
        """
        import json
        from pathlib import Path
        import genesis as gs
        import torch

        from examples.rl.pick_place.env import XArm6PickPlaceEnv
        from examples.rl.pick_place.runtime import DEFAULT_RECIPE, configure_runtime
        from ufactory.simulation.compat import require_genesis_runtime
        from ufactory.simulation.g2_adapter import pad_centers
        from ufactory.training import build_pick_place_task_configs

        configure_runtime()
        env_cfg, reward_cfg, robot_cfg = build_pick_place_task_configs("xarm6", recipe_path=DEFAULT_RECIPE)
        env_cfg["num_envs"] = 4
        require_genesis_runtime(gs)
        gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=1)
        env = XArm6PickPlaceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, robot_cfg=robot_cfg, show_viewer=False)
        left, right = pad_centers(env.g2_model, env.left_finger_link, env.right_finger_link)
        flange_to_pad_z = float((env.ee_link.get_pos()[:, 2] - (left[:, 2] + right[:, 2]) / 2).mean())
        env.episode_length_buf[:] = env.max_episode_length - 1
        _, _, terminated, truncated, timeout_info = env.step(torch.zeros(4, 4, device=gs.device))
        print(
            json.dumps(
                {
                    "pre_lift_flange_floor_z": env.pre_lift_flange_floor_z,
                    "touchdown_ref_ee_z": env.touchdown_ref_ee_z,
                    "flange_to_pad_z": flange_to_pad_z,
                    "terminated": terminated.bool().tolist(),
                    "truncated": truncated.bool().tolist(),
                    "terminal_obs_count": len(timeout_info["terminal_observations"]),
                }
            )
        )
        gs.destroy()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["pre_lift_flange_floor_z"] == pytest.approx(PRE_LIFT_PAD_FLOOR_Z + data["flange_to_pad_z"], abs=1e-5)
    assert data["touchdown_ref_ee_z"] == pytest.approx(
        data["pre_lift_flange_floor_z"] + TOUCHDOWN_REF_MARGIN_Z, abs=1e-9
    )
    assert data["terminated"] == [True, True, True, True]
    assert data["truncated"] == [False, False, False, False]
    assert data["terminal_obs_count"] == 4


@pytest.mark.gpu
def test_pick_place_direct_table_contact_sensor_criteria_gpu() -> None:
    import json
    import subprocess
    import sys
    import textwrap

    pytest.importorskip("genesis")
    project_root = Path(__file__).resolve().parents[2]
    script = textwrap.dedent(
        """
        import json
        import genesis as gs
        import torch

        from examples.rl.pick_place.env import XArm6PickPlaceEnv
        from examples.rl.pick_place.runtime import DEFAULT_RECIPE, configure_runtime
        from ufactory.simulation import contact_sensor_filter_link_ids
        from ufactory.simulation.compat import require_genesis_runtime
        from ufactory.training import build_pick_place_task_configs

        configure_runtime()
        env_cfg, reward_cfg, robot_cfg = build_pick_place_task_configs("xarm6", recipe_path=DEFAULT_RECIPE)
        env_cfg["num_envs"] = 4
        require_genesis_runtime(gs)
        gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=1)
        env = XArm6PickPlaceEnv(env_cfg=env_cfg, reward_cfg=reward_cfg, robot_cfg=robot_cfg, show_viewer=False)
        env.reset()

        # Verify table_robot sensors monitor moving links only (fixed base excluded).
        expected_robot_links = [lk.idx for lk in env.robot.links[1:]]
        unfiltered = {}
        for name, sensor in (
            ("contact", env.table_robot_contact_sensor),
            ("force", env.table_robot_force_sensor),
        ):
            filtered = set(contact_sensor_filter_link_ids(sensor))
            unfiltered[name] = [
                lk.idx for ent in env.scene.entities for lk in ent.links if lk.idx not in filtered
            ]

        q = env.home_q.repeat(4, 1)
        pos = torch.tensor(
            [
                [0.35, -0.10, 0.175],  # env 0: fingertip light touch
                [0.35, 0.00, 0.300],   # env 1: overwritten with arm-link table touch
                [0.35, 0.10, 0.174],   # env 2: bilateral fingers touching & closing on tabletop
                [0.35, 0.00, 0.184],   # env 3: cube-only contact (fingers above table)
            ],
            device=gs.device,
        )
        ik = env.robot.inverse_kinematics(
            link=env.ee_link, pos=pos, quat=env.ee_quat_wxyz, dofs_idx_local=env.arm_dof_idx
        )[:, env.arm_dof_idx]
        q[0], q[2], q[3] = ik[0], ik[2], ik[3]
        q[1] = torch.tensor([0.0, 1.50, -0.45, 0.0, 1.40, 0.0], device=gs.device)

        obj_xy = torch.tensor([[0.45, 0.15], [0.45, 0.15], [0.45, 0.15], [0.35, 0.0]], device=gs.device)
        env.obj.set_pos(torch.cat([obj_xy, torch.full((4, 1), 0.015, device=gs.device)], dim=-1), zero_velocity=True)
        env.robot.set_dofs_position(q, env.arm_dof_idx, zero_velocity=True)
        env1_finger_min_z = float(
            min(env.left_finger_link.get_pos()[1, 2].item(), env.right_finger_link.get_pos()[1, 2].item())
        )
        env.metrics.reset(torch.arange(4, device=gs.device), obj_xy, env.ee_link.get_pos()[:, 2])
        env.q_target[:] = q
        env.ee_setpoint[:] = env.ee_link.get_pos()
        env.pre_lift_flange_floor_z = 0.0
        if env.arm_servo is not None:
            env.arm_servo.reset(
                torch.arange(4, device=gs.device), initial_q=q, initial_tau_i=torch.zeros(4, 6, device=gs.device)
            )

        act = torch.tensor(
            [
                [0.0, 0.0, -0.5, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, -0.5, -1.0],
                [0.0, 0.0, 0.0, -1.0],
            ],
            device=gs.device,
        )
        col_seen = torch.zeros(4, dtype=torch.bool, device=gs.device)
        term_seen = torch.zeros(4, dtype=torch.bool, device=gs.device)
        obs_shapes = []
        step_col = []
        after_reset_contacts = []
        after_reset_ever = []
        env3_table_forces = []
        for _ in range(4):
            obs, _, term, _, info = env.step(act)
            obs_shapes.append(list(obs.shape))
            step_col.append(info["terminal"]["collision_failed"].tolist())
            col_seen |= info["terminal"]["collision_failed"]
            term_seen |= term
            after_reset_contacts.append(env.robot_table_contact.tolist())
            after_reset_ever.append(env.metrics.ever_robot_table_contact.tolist())
            env3_table_forces.append(float(env.table_force[3].item()))

        print(
            json.dumps(
                {
                    "expected_links": expected_robot_links,
                    "unfiltered": unfiltered,
                    "env1_finger_min_z": env1_finger_min_z,
                    "col_seen": col_seen.tolist(),
                    "term_seen": term_seen.tolist(),
                    "step_col": step_col,
                    "obs_shapes": obs_shapes,
                    "after_reset_contacts": after_reset_contacts,
                    "after_reset_ever": after_reset_ever,
                    "env3_min_table_force": min(env3_table_forces),
                }
            )
        )
        gs.destroy()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, f"stderr:\n{result.stderr}\nstdout:\n{result.stdout}"
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["unfiltered"]["contact"] == data["expected_links"]
    assert data["unfiltered"]["force"] == data["expected_links"]
    assert data["env1_finger_min_z"] > 0.10
    assert data["col_seen"] == [True, True, True, False]
    assert data["term_seen"] == [True, True, True, False]
    assert data["step_col"][-1] == [False, False, False, False]
    assert all(shape == [4, 70] for shape in data["obs_shapes"])
    assert data["after_reset_contacts"][-1] == [False, False, False, False]
    assert data["after_reset_ever"][-1] == [False, False, False, False]
    assert data["env3_min_table_force"] > 0.1


def test_pick_place_apply_action_routes_arm_servo_without_droop_offset(monkeypatch):
    torch = pytest.importorskip("torch")
    from ufactory.robots.runtime import get_robot_runtime_profile
    from ufactory.simulation import JointServoDrive

    env = controller(monkeypatch)
    servo_calls: list[tuple[torch.Tensor, torch.Tensor]] = []
    env.robot = SimpleNamespace(
        control_dofs_position=lambda *args: (_ for _ in ()).throw(
            AssertionError("unexpected raw control_dofs_position")
        ),
        get_dofs_position=lambda _idx: torch.zeros(2, 6),
        get_dofs_velocity=lambda _idx: torch.zeros(2, 6),
        control_dofs_position_velocity=lambda pos, vel, _idx: servo_calls.append((pos.clone(), vel.clone())),
    )
    env.arm_servo = JointServoDrive.from_runtime_profile(
        get_robot_runtime_profile("xarm6"),
        enable_delay=True,
        enable_integral=True,
        num_envs=2,
        device="cpu",
        dtype=torch.float32,
    )
    env.arm_servo.reset(initial_q=torch.zeros(2, 6), initial_tau_i=torch.zeros(2, 6))
    env.obj = SimpleNamespace(
        get_pos=lambda: torch.tensor([[0.30, 0.30, 0.016], [0.30, 0.30, 0.016]]),
        get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
    )
    env.target_xy = torch.tensor([[0.30, 0.30]])
    env.near_table_m = 0.020
    env.metrics = SimpleNamespace(
        ever_lifted_clear=torch.tensor([True, True]),
        release_confirmed=torch.tensor([False, False]),
        high_release=torch.tensor([False, False]),
        touchdown_seen=torch.tensor([True, True]),
        touchdown_ee_z=torch.tensor([0.185, 0.185]),
        hold_steps=torch.zeros(2, dtype=torch.long),
        contact_steps=torch.zeros(2, dtype=torch.long),
        ever_carried=torch.tensor([True, True]),
        target_tol=0.020,
        place_clearance=0.002,
        release_max_height=0.003,
    )
    env.ee_setpoint = torch.tensor([[0.30, 0.30, 0.184], [0.30, 0.30, 0.184]])
    env.ee_link = SimpleNamespace(get_pos=lambda: env.ee_setpoint.clone())
    step_calls: list[bool] = []
    env.scene = SimpleNamespace(step=lambda update_visualizer=True: step_calls.append(bool(update_visualizer)))
    env.measured_gap = lambda: torch.tensor([0.03, 0.03])
    env.sim_dt = 0.004
    env.n_phys_steps = 5
    q_prev = env._apply_action(torch.zeros(2, 4), torch.tensor([0.03, 0.03]))
    assert len(servo_calls) == 0
    env._step_physics(q_prev)
    assert len(servo_calls) == 5
    assert step_calls == [False, False, False, False, True]
    # Without legacy +0.0036 m hack, target_z relaxes strictly to table_ee_z=0.185 (not 0.1886).
    assert env.ee_setpoint[0, 2].item() == pytest.approx(0.185, abs=1e-6)


def test_step_separates_ground_truth_and_noisy_obs_forces(monkeypatch):
    torch = pytest.importorskip("torch")
    from examples.rl.pick_place import env as module

    env = controller(monkeypatch)
    env.device = torch.device("cpu")
    env.action_clip = 1.0
    env.episode_length_buf = torch.zeros(2, dtype=torch.long)
    env.max_episode_length = 100
    env.total_env_steps = 0
    env.num_obs = 70
    env.reward_gamma = 0.99
    env.reward_scales = {}
    env.env_cfg = {}
    env.object_mass_kg = 0.05
    env.table_overload_margin_n = 2.0
    env.near_table_m = 0.02
    env.max_near_table_descent_m_s = 0.05
    env.contact_rewarded = torch.zeros(2, dtype=torch.bool)
    env.touchdown_rewarded = torch.zeros(2, dtype=torch.bool)
    env.place_rewarded = torch.zeros(2, dtype=torch.bool)
    env.ep_return = torch.zeros(2)
    env.prev_raw_table_force = torch.zeros(2)
    env.table_force = torch.zeros(2)
    env.robot_table_force = torch.zeros(2)
    env.robot_table_contact = torch.zeros(2, dtype=torch.bool)
    env.pre_lift_grip_steps = torch.zeros(2, dtype=torch.long)
    env.ik_rejects = torch.zeros(2)
    env.episode_id = torch.zeros(2, dtype=torch.long)
    env.scenario_id = torch.zeros(2, dtype=torch.long)
    env.target_xy = torch.tensor([[0.3, 0.3]])
    obj_pos = torch.tensor([[0.3, 0.0, 0.015]]).repeat(2, 1)
    pads = obj_pos.clone()
    env.obj = SimpleNamespace(
        get_pos=lambda: obj_pos,
        get_quat=lambda: torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
        get_vel=lambda: torch.zeros(2, 3),
        get_ang=lambda: torch.zeros(2, 3),
    )
    env.robot = SimpleNamespace(
        get_dofs_position=lambda _idx: torch.zeros(2, 6),
        get_dofs_velocity=lambda _idx: torch.zeros(2, 6),
    )
    env.ee_link = SimpleNamespace(get_pos=lambda: env.ee_setpoint.clone(), get_vel=lambda: torch.zeros(2, 3))
    env.g2_model, env.left_finger_link, env.right_finger_link = None, None, None
    monkeypatch.setattr(module, "pad_centers", lambda *args: (pads, pads))
    env.measured_gap = lambda: torch.full((2,), 0.03)
    env._step_physics = lambda _q: None
    env._potential = lambda: torch.zeros(2)
    env._lift_only_potential = lambda: torch.zeros(2)
    env.reset_idx = lambda _idx: None

    gt_f = torch.tensor([[0.0, 0.0, 10.0], [0.0, 0.0, 12.0]])
    obs_f = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 4.0]])
    sensor = SimpleNamespace(read_ground_truth=lambda: gt_f, read=lambda: obs_f)
    env.left_contact_sensor = sensor
    env.right_contact_sensor = sensor
    env.table_obj_contact_sensor = SimpleNamespace(read=lambda: torch.zeros(2, 3))
    env.table_robot_force_sensor = SimpleNamespace(read=lambda: torch.zeros(2, 3))
    env.table_robot_contact_sensor = SimpleNamespace(read=lambda: torch.zeros(2, dtype=torch.bool))

    seen_forces: list[torch.Tensor] = []

    def _update(_obj, _quat, forces, *_args, **_kw):
        seen_forces.append(forces.clone())
        z_bool = torch.zeros(2, dtype=torch.bool)
        return {
            "success": z_bool,
            "drag_failed": z_bool,
            "tilt_failed": z_bool,
            "dropped": z_bool,
            "press_failed": z_bool,
            "high_release": z_bool,
            "collision_failed": z_bool,
            "stable_contact": z_bool,
            "quality_ok": z_bool,
            "first_release": z_bool,
            "in_target_xy": z_bool,
            "first_carry": z_bool,
            "first_lift_clear": z_bool,
            "first_touchdown": z_bool,
            "any_contact": z_bool,
            "press_increment": torch.zeros(2),
            "recontact": z_bool,
        }

    env.metrics = SimpleNamespace(
        update=_update,
        high_release=torch.zeros(2, dtype=torch.bool),
        ever_lifted_clear=torch.zeros(2, dtype=torch.bool),
        touchdown_seen=torch.zeros(2, dtype=torch.bool),
        release_confirmed=torch.zeros(2, dtype=torch.bool),
        target_error=torch.zeros(2),
        clearance=torch.zeros(2),
        max_press=torch.zeros(2),
        max_drag=torch.zeros(2),
        max_tilt_deg=torch.zeros(2),
        release_height=torch.zeros(2),
        ever_carried=torch.zeros(2, dtype=torch.bool),
        max_table_force=torch.zeros(2),
        max_place_table_force=torch.zeros(2),
        max_held_table_force=torch.zeros(2),
        max_robot_table_force=torch.zeros(2),
        touchdown_ee_z=torch.zeros(2),
        min_ee_z=torch.zeros(2),
        hold_steps=torch.zeros(2, dtype=torch.long),
        required_hold_steps=10,
        release_max_height=0.003,
        place_clearance=0.002,
        spawn_xy=torch.zeros(2, 2),
        max_held_z=torch.full((2,), 0.015),
        finger_contact=torch.zeros(2, 2, dtype=torch.bool),
    )

    env._finger_sensor_imperfect = True
    obs, *_ = env.step(torch.zeros(2, 4))
    torch.testing.assert_close(env.forces, torch.tensor([[10.0, 10.0], [12.0, 12.0]]))
    torch.testing.assert_close(seen_forces[-1], env.forces)
    torch.testing.assert_close(env.obs_forces, torch.tensor([[3.0, 3.0], [4.0, 4.0]]))
    torch.testing.assert_close(obs[:, 45:47], (env.obs_forces / 20.0).clamp(0, 1))

    env._finger_sensor_imperfect = False
    obs_clean, *_ = env.step(torch.zeros(2, 4))
    assert env.forces is env.obs_forces
    torch.testing.assert_close(env.forces, torch.tensor([[3.0, 3.0], [4.0, 4.0]]))
    torch.testing.assert_close(obs_clean[:, 45:47], (env.obs_forces / 20.0).clamp(0, 1))


def test_reset_idx_calls_reset_scene_sensors_when_imperfect(monkeypatch):
    torch = pytest.importorskip("torch")
    from examples.rl.pick_place import env as module

    env = controller(monkeypatch)
    monkeypatch.setattr(module, "gs", SimpleNamespace(tc_float=torch.float32))
    env.device = torch.device("cpu")
    env.home_q = torch.zeros(1, 6)
    env.all_gripper_dof_idx = [6]
    env.pre_grasp_gap_m = 0.05
    env.fixed_spawns = None
    env.spawn_xy_lower = torch.tensor([0.30, -0.20])
    env.spawn_xy_upper = torch.tensor([0.50, 0.20])
    env.scenario_id = torch.zeros(2, dtype=torch.long)
    env.episode_length_buf = torch.ones(2, dtype=torch.long)
    env.ep_return = torch.ones(2)
    env.contact_rewarded = torch.ones(2, dtype=torch.bool)
    env.touchdown_rewarded = torch.ones(2, dtype=torch.bool)
    env.place_rewarded = torch.ones(2, dtype=torch.bool)
    env.pre_lift_grip_steps = torch.ones(2, dtype=torch.long)
    env.ik_rejects = torch.ones(2)
    env.episode_id = torch.zeros(2, dtype=torch.long)
    env.gap_cmd = torch.zeros(2)
    env.forces = torch.ones(2, 2)
    env.obs_forces = torch.ones(2, 2)
    env.table_force = torch.ones(2)
    env.prev_raw_table_force = torch.ones(2)
    env.robot_table_force = torch.ones(2)
    env.robot_table_contact = torch.ones(2, dtype=torch.bool)
    env.last_actions = torch.ones(2, 4)
    env.scene = object()
    robot_calls: list[str] = []
    env.robot = SimpleNamespace(
        set_dofs_position=lambda *_a, **_kw: robot_calls.append("set"),
        control_dofs_position=lambda *_a, **_kw: robot_calls.append("ctrl"),
    )
    env.obj = SimpleNamespace(set_pos=lambda *_a, **_kw: None, set_quat=lambda *_a, **_kw: None)
    env.metrics = SimpleNamespace(reset=lambda *_a, **_kw: None)
    env.g2_model = SimpleNamespace(linkage=SimpleNamespace(drive_for_gap_m=lambda _g: 0.2))
    env.g2_controller = SimpleNamespace(reset=lambda *_a, **_kw: None)

    sensor_resets: list[tuple[object, list[int]]] = []
    monkeypatch.setattr(module, "reset_scene_sensors", lambda scene, idx: sensor_resets.append((scene, idx.tolist())))

    # Empty idx returns early without touching robot or sensors
    env._finger_sensor_needs_reset = True
    env.reset_idx(torch.tensor([], dtype=torch.long))
    assert robot_calls == []
    assert sensor_resets == []

    # Imperfect sensor triggers reset_scene_sensors for requested env only
    env.reset_idx(torch.tensor([1]))
    assert sensor_resets == [(env.scene, [1])]
    assert env.forces[1].tolist() == [0.0, 0.0]
    assert env.obs_forces[1].tolist() == [0.0, 0.0]
    assert env.forces[0].tolist() == [1.0, 1.0]

    # Non-imperfect sensor skips reset_scene_sensors
    sensor_resets.clear()
    env._finger_sensor_needs_reset = False
    env.reset_idx(torch.tensor([0]))
    assert sensor_resets == []


def test_fixed_learning_rate_guard_clamps_std_range():
    import math

    torch = pytest.importorskip("torch")
    pytest.importorskip("genesis")
    from examples.rl.pick_place.train import _install_fixed_learning_rate_guard

    cfg = {"algorithm": {"schedule": "fixed", "learning_rate": 3e-5}}
    cases = [
        ("dist_std", torch.tensor([0.05, 0.30, 0.90]), torch.tensor([0.16, 0.30, 0.65])),
        (
            "dist_log_std",
            torch.tensor([math.log(0.05), math.log(0.90)]),
            torch.tensor([math.log(0.16), math.log(0.65)]),
        ),
        ("actor_std", torch.tensor([0.01, 0.40, 2.0]), torch.tensor([0.16, 0.40, 0.65])),
        (
            "actor_log_std",
            torch.tensor([math.log(0.01), math.log(2.0)]),
            torch.tensor([math.log(0.16), math.log(0.65)]),
        ),
    ]
    for kind, initial, expected in cases:
        param = torch.nn.Parameter(torch.tensor([0.0]))
        optimizer = torch.optim.Adam([param], lr=3e-5)
        tensor = initial.clone()
        if kind == "dist_std":
            actor = SimpleNamespace(distribution=SimpleNamespace(std_param=tensor))
        elif kind == "dist_log_std":
            actor = SimpleNamespace(distribution=SimpleNamespace(log_std_param=tensor))
        elif kind == "actor_std":
            actor = SimpleNamespace(std=tensor)
        else:
            actor = SimpleNamespace(log_std=tensor)
        runner = SimpleNamespace(
            alg=SimpleNamespace(learning_rate=3e-5, optimizer=optimizer, actor=actor, update=lambda: None)
        )
        _install_fixed_learning_rate_guard(runner, cfg)
        runner.alg.update()
        torch.testing.assert_close(tensor, expected, atol=1e-6, rtol=1e-5)


def test_pick_place_sb3_config_checkpoint_and_inference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize

    from ufactory.training import (
        TERMINAL_OBS_ENV_IDS_KEY,
        TERMINAL_OBSERVATIONS_KEY,
        build_pick_place_task_configs,
        build_sb3_train_config,
        detect_checkpoint_framework,
    )
    from ufactory.training.sb3 import (
        Sb3VecEnvWrapper,
        build_sb3_model,
        save_sb3_checkpoint,
        sb3_inference_policy,
        validate_and_load_sb3_checkpoint,
    )

    class _MiniPickPlaceEnv:
        num_envs = 2
        num_obs = 70
        num_actions = 4
        max_episode_length = 4
        device = torch.device("cpu")
        action_bounds = (-1.0, 1.0)
        cfg = {"num_envs": 2}

        def __init__(self) -> None:
            self.episode_length_buf = torch.zeros(2, dtype=torch.int64)

        def get_observations(self):
            return torch.zeros(2, 70, dtype=torch.float32)

        def reset(self):
            self.episode_length_buf.zero_()
            return self.get_observations(), {}

        def step(self, _actions):
            self.episode_length_buf += 1
            done = self.episode_length_buf >= self.max_episode_length
            extras: dict = {}
            if done.any():
                idx = done.nonzero(as_tuple=False).flatten()
                extras[TERMINAL_OBSERVATIONS_KEY] = self.get_observations()[idx]
                extras[TERMINAL_OBS_ENV_IDS_KEY] = idx
                self.episode_length_buf[idx] = 0
            return self.get_observations(), torch.zeros(2), done, torch.zeros_like(done), extras

    recipe = Path(__file__).resolve().parents[2] / "examples/rl/pick_place/recipe.yaml"
    expected_env, reward_cfg, robot_cfg = build_pick_place_task_configs("xarm6", recipe_path=recipe)
    train_cfg = build_sb3_train_config(
        recipe,
        experiment_name="pp_sb3_test",
        max_iterations=1,
        num_envs=2,
        seed=7,
    )
    assert train_cfg["framework"] == "sb3"
    assert train_cfg["algorithm"] == "PPO"
    assert train_cfg["vec_normalize"]["norm_obs"] is False

    vec_norm = VecNormalize(Sb3VecEnvWrapper(_MiniPickPlaceEnv()), norm_obs=True, norm_reward=False, clip_obs=10.0)
    model = build_sb3_model(train_cfg, env=vec_norm, num_envs=2, device="cpu")
    config_path = tmp_path / "config.yaml"
    write_training_config(
        config_path,
        task="pick_place",
        robot_key="xarm6_1305",
        env=expected_env,
        reward=reward_cfg,
        robot=robot_cfg,
        train=train_cfg,
    )
    loaded_cfg = load_training_config(config_path)
    ckpt = save_sb3_checkpoint(
        model,
        tmp_path / "model_0.zip",
        training_config=loaded_cfg,
        executor_action_contract=PICK_PLACE_ACTION_CONTRACT,
        vec_normalize=vec_norm,
        algorithm="PPO",
    )
    assert detect_checkpoint_framework(ckpt, config_path) == "sb3"
    restored_model, vec_stats, _cfg, manifest = validate_and_load_sb3_checkpoint(
        ckpt,
        config_path,
        expected_task="pick_place",
        expected_robot_key="xarm6_1305",
        expected_runtime_config_sha256=expected_env["runtime_config_sha256"],
        expected_runtime_env=expected_env,
    )
    assert manifest.framework == "sb3"
    policy = sb3_inference_policy(restored_model, device="cpu", vec_normalize=vec_stats, deterministic=True)
    act = policy(torch.zeros(2, 70))
    assert act.shape == (2, 4)
    assert torch.isfinite(act).all()

    monkeypatch.setattr(
        PPO,
        "load",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("PPO.load called before env check")),
    )
    tampered_env = deepcopy(expected_env)
    tampered_env["action_scale"] = 0.02
    with pytest.raises(ArtifactError, match="runtime config body"):
        validate_and_load_sb3_checkpoint(
            ckpt,
            config_path,
            expected_task="pick_place",
            expected_robot_key="xarm6_1305",
            expected_runtime_config_sha256=expected_env["runtime_config_sha256"],
            expected_runtime_env=tampered_env,
        )

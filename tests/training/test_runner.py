"""Shared runner metrics and saved artifact behavior for both RL tasks."""

import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("rsl_rl")

from ufactory.training import load_training_config, validate_checkpoint_artifacts, write_training_config
from ufactory.training.runner import ArtifactOnPolicyRunner, OnPolicyRunner


@pytest.mark.parametrize(
    "task,contract,obs,actions",
    [
        ("joint_task", "normalized_joint_position_delta", 24, 6),
        ("custom_arm_task", "cartesian_delta_v1", 70, 4),
    ],
)
def test_shared_runner_logs_completed_episodes_and_saves_task_contract(
    tmp_path, monkeypatch, task, contract, obs, actions
):
    logged = []
    logger = SimpleNamespace(
        log_dir=str(tmp_path),
        ep_extras=[
            {"success_rate": torch.tensor([1.0, 0.0]), "distance": torch.tensor([0.002, 0.1])},
            {"success_rate": torch.tensor(1.0)},
        ],
        log=lambda **values: logged.append(values),
    )
    monkeypatch.setattr(OnPolicyRunner, "__init__", lambda self: setattr(self, "logger", logger))
    monkeypatch.setattr(OnPolicyRunner, "save", lambda self, path, infos: torch.save({"infos": infos}, path))
    runner = ArtifactOnPolicyRunner(executor_action_contract=contract)
    runner.checkpoint_env = SimpleNamespace(training_state_dict=lambda: {"counter": torch.tensor([7])})
    config_path = tmp_path / "config.yaml"
    write_training_config(
        config_path,
        task=task,
        robot_key="xarm6_1305",
        env={
            "task_name": task,
            "env_version": 1,
            "num_obs": obs,
            "num_actions": actions,
        },
        reward={},
        robot={},
        train={},
    )
    runner.checkpoint_training_config = load_training_config(config_path)
    metrics = dict(
        it=4,
        collect_time=0.1,
        learn_time=0.2,
        learning_rate=3e-4,
        action_std=torch.ones(actions),
        loss_dict={"value": 0.5},
    )
    runner.logger.log(**metrics)
    report = json.loads((tmp_path / "training_metrics.jsonl").read_text())
    assert logged == [metrics]
    assert report["completed_episodes"] == 3
    assert report["learning_rate"] == pytest.approx(3e-4)
    assert report["action_std"] == pytest.approx(1.0)
    assert report["episode"]["success_rate"] == pytest.approx(2 / 3)
    assert report["episode"]["distance"] == pytest.approx(0.051)
    # rsl-rl-lib 6.x logger signature uses stats_dict instead of learning_rate/action_std kwargs.
    metrics_v6 = dict(
        it=5,
        collect_time=0.1,
        learn_time=0.2,
        loss_dict={"value": 0.25},
        stats_dict={"Optimizer/learning_rate": 2e-4, "Model/mean_policy_std": 0.45},
    )
    runner.logger.log(**metrics_v6)
    report_v6 = json.loads((tmp_path / "training_metrics.jsonl").read_text().splitlines()[-1])
    assert report_v6["iteration"] == 5
    assert report_v6["learning_rate"] == pytest.approx(2e-4)
    assert report_v6["action_std"] == pytest.approx(0.45)
    infos = {"validation": "passed"}
    checkpoint = tmp_path / "model_4.pt"
    runner.save(str(checkpoint), infos)
    assert infos == {"validation": "passed"}
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["infos"]["validation"] == "passed"
    assert saved["infos"]["ufactory_env_state"]["counter"].tolist() == [7]
    _, meta = validate_checkpoint_artifacts(checkpoint, config_path)
    assert meta.executor_action_contract == contract


@pytest.mark.parametrize("auto_advance", [False, True])
def test_runner_iteration_alignment_for_resume_chunks_and_initial_none(tmp_path, monkeypatch, auto_advance: bool):
    """Verify 5.5/6.0 (init=0) and 6.1+ (init=None, auto +1) produce identical iteration indices."""
    ran_iters: list[int] = []
    loaded_states: list[dict] = []

    def fake_init(self):
        self.logger = SimpleNamespace(log_dir=str(tmp_path), ep_extras=[], log=lambda **_: None)
        self.current_learning_iteration = None if auto_advance else 0
        self.alg = SimpleNamespace(load=lambda state, _cfg, strict=True: loaded_states.append(state) or True)

    def fake_learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        _ = init_at_random_ep_len
        if auto_advance:
            start_it = 0 if self.current_learning_iteration is None else self.current_learning_iteration + 1
        else:
            start_it = int(self.current_learning_iteration)
        for it in range(start_it, start_it + num_learning_iterations):
            ran_iters.append(it)
            self.current_learning_iteration = it

    monkeypatch.setattr(OnPolicyRunner, "__init__", fake_init)
    monkeypatch.setattr(OnPolicyRunner, "learn", fake_learn)

    # 1) Segmented training (2 + 1) -> [0, 1, 2]
    runner = ArtifactOnPolicyRunner(executor_action_contract="test_contract")
    assert runner.last_completed_iteration == 0
    runner.learn_segment(2)
    runner.learn_segment(1)
    assert ran_iters == [0, 1, 2]
    assert runner.last_completed_iteration == 2

    # 2) Resume from model_1 (iter=1) for 1 iteration -> [2]
    ran_iters.clear()
    env_restored: list[dict] = []
    fake_env = SimpleNamespace(load_training_state_dict=lambda s: env_restored.append(s))
    resumed = ArtifactOnPolicyRunner(executor_action_contract="test_contract")
    resumed.restore_training_state({"iter": 1, "infos": {"ufactory_env_state": {"step": 5}}}, env=fake_env)
    resumed.learn_segment(1)
    assert ran_iters == [2]
    assert env_restored == [{"step": 5}]

    # 3) Resume from initial-eval checkpoint with iter=None -> starts cleanly at [0, 1]
    ran_iters.clear()
    from_init = ArtifactOnPolicyRunner(executor_action_contract="test_contract")
    from_init.restore_training_state({"iter": None, "infos": {}})
    from_init.learn_segment(2)
    assert ran_iters == [0, 1]


@pytest.mark.parametrize("auto_advance", [False, True])
def test_runner_initial_eval_save_preserves_completed_iteration_on_reload(tmp_path, monkeypatch, auto_advance: bool):
    """Saving before learn() (fresh or right after resume) must persist completed iter, not next start."""
    ran_iters: list[int] = []

    def fake_init(self):
        self.logger = SimpleNamespace(
            log_dir=str(tmp_path),
            ep_extras=[],
            log=lambda **_: None,
            save_model=lambda _p, _it: None,
        )
        self.current_learning_iteration = None if auto_advance else 0
        self.alg = SimpleNamespace(
            save=lambda: {"model_state_dict": {}},
            load=lambda _state, _cfg, strict=True: True,
        )

    def fake_learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False):
        _ = init_at_random_ep_len
        if auto_advance:
            start_it = 0 if self.current_learning_iteration is None else self.current_learning_iteration + 1
        else:
            start_it = int(self.current_learning_iteration)
        for it in range(start_it, start_it + num_learning_iterations):
            ran_iters.append(it)
            self.current_learning_iteration = it

    # Use real OnPolicyRunner.save so saved_dict["iter"] matches production behavior on 5.5.2 and 6.1.0.
    monkeypatch.setattr(OnPolicyRunner, "__init__", fake_init)
    monkeypatch.setattr(OnPolicyRunner, "learn", fake_learn)

    # Case A: fresh runner -> save before training -> reload -> first trained iteration must be 0.
    fresh = ArtifactOnPolicyRunner(executor_action_contract="test_contract")
    p_fresh = tmp_path / "fresh_init.pt"
    fresh.save(str(p_fresh))
    saved_fresh = torch.load(p_fresh, weights_only=True)
    assert saved_fresh["iter"] is None

    reloaded_fresh = ArtifactOnPolicyRunner(executor_action_contract="test_contract")
    reloaded_fresh.restore_training_state(saved_fresh)
    reloaded_fresh.learn_segment(2)
    assert ran_iters == [0, 1]

    # Case B: resume from completed iter 12 -> initial-eval save before training -> reload -> next iter must be 13.
    ran_iters.clear()
    resumed = ArtifactOnPolicyRunner(executor_action_contract="test_contract")
    resumed.restore_training_state({"iter": 12, "infos": {}})
    p_resumed = tmp_path / "resumed_init.pt"
    resumed.save(str(p_resumed))
    saved_resumed = torch.load(p_resumed, weights_only=True)
    assert saved_resumed["iter"] == 12

    reloaded = ArtifactOnPolicyRunner(executor_action_contract="test_contract")
    reloaded.restore_training_state(saved_resumed)
    reloaded.learn_segment(2)
    assert ran_iters == [13, 14]


def test_runtime_version_boundaries_match_pyproject(monkeypatch):
    import importlib.metadata as meta
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet

    from ufactory.training.env_setup import (
        GYMNASIUM_VERSION_SPEC,
        RSL_RL_VERSION_SPEC,
        SB3_VERSION_SPEC,
        check_rsl_rl_installed,
        check_sb3_installed,
    )

    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    rl_reqs = {
        Requirement(item).name.lower(): Requirement(item).specifier
        for item in pyproject["project"]["optional-dependencies"]["rl"]
    }
    assert rl_reqs["rsl-rl-lib"] == SpecifierSet(RSL_RL_VERSION_SPEC)
    assert rl_reqs["stable-baselines3"] == SpecifierSet(SB3_VERSION_SPEC)
    assert rl_reqs["gymnasium"] == SpecifierSet(GYMNASIUM_VERSION_SPEC)

    for ok_ver in ("5.5.0", "6.0.0", "6.1.0"):
        monkeypatch.setattr(
            meta,
            "version",
            lambda name, v=ok_ver: (_ for _ in ()).throw(meta.PackageNotFoundError(name)) if name == "rsl-rl" else v,
        )
        check_rsl_rl_installed("test")

    for bad_ver in ("5.4.2", "7.0.0rc1", "7.0.0"):
        monkeypatch.setattr(
            meta,
            "version",
            lambda name, v=bad_ver: (_ for _ in ()).throw(meta.PackageNotFoundError(name)) if name == "rsl-rl" else v,
        )
        with pytest.raises(ImportError, match="rsl-rl-lib>=5.5.0,<7"):
            check_rsl_rl_installed("test")

    monkeypatch.setattr(meta, "version", lambda name: "2.4.0" if name == "stable-baselines3" else "1.0.0")
    check_sb3_installed("test")
    for sb3_v, gym_v in (("2.3.9", "1.0.0"), ("3.0.0rc1", "1.0.0"), ("2.4.0", "2.0.0rc1")):
        monkeypatch.setattr(meta, "version", lambda name, sv=sb3_v, gv=gym_v: sv if name == "stable-baselines3" else gv)
        with pytest.raises(ImportError, match="stable-baselines3>=2.4,<3"):
            check_sb3_installed("test")

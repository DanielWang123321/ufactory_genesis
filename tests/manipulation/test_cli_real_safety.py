"""P0 safety rules of the pick-place / packaging CLIs (no Genesis, Torch or controller needed)."""

from __future__ import annotations

import pickle
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ufactory.cli import packaging, pick_place
from ufactory.config import load_robot_config
from ufactory.manipulation import task_runner
from ufactory.manipulation.commands import sdk_report_path
from ufactory.simulation import override_simulation_backend
from ufactory.trajectory.mirror_process import MirrorConfigSpec, effective_config_json


def _forbid(name: str):
    def _fail(*_args, **_kwargs):
        pytest.fail(f"{name} must not run")

    return _fail


@pytest.mark.parametrize(
    ("cli", "cli_name", "gripper", "expected_err"),
    [
        (pick_place, "pick_place", "default", "real pick-place motion requires --confirm-real"),
        (pick_place, "pick_place", "bio_gripper_g2", "real pick-place motion requires --confirm-real"),
        (packaging, "packaging", "default", "requires --confirm-real"),
    ],
)
def test_real_mode_requires_confirm_before_config_or_connection(
    monkeypatch, capsys, cli, cli_name, gripper, expected_err
):
    monkeypatch.setattr(cli, "load_robot_config", _forbid(f"{cli_name}.load_robot_config"))
    monkeypatch.setattr(task_runner, "connect", _forbid("task_runner.connect"))
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "--robot",
                "xarm6",
                "--gripper",
                gripper,
                "--mode",
                "real",
                "--executor",
                "servo_j",
                "--ip",
                "192.0.2.1",
                "--calibration",
                "/tmp/never-read.yaml",
            ]
        )
    assert exc.value.code == 2
    assert expected_err in capsys.readouterr().err


def test_sdk_report_goes_beside_report_without_overwriting_it():
    default = Path("reports/sdk_sim_xarm6.json")
    assert sdk_report_path(None, default=default) == default
    assert sdk_report_path(Path("out/run.json"), default=default) == Path("out/run_sdk_sim.json")
    assert sdk_report_path(Path("out/run"), default=default) == Path("out/run_sdk_sim")


def test_bio_g2_sim_mode_is_rejected_with_examples_repo_hint(monkeypatch, capsys):
    monkeypatch.setattr(pick_place, "load_robot_config", _forbid("load_robot_config"))
    with pytest.raises(SystemExit) as exc:
        pick_place.main(["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "ufactory_genesis_examples" in err
    assert "examples/simulation/bio_g2_microplate" in err


@pytest.mark.parametrize(
    ("fn", "argv"),
    [
        (pick_place.main, ["--robot", "xarm6", "--mode", "dry-run", "--sim-rate-hz", "250"]),
        (pick_place.main, ["--robot", "xarm6", "--mode", "dry-run", "--substeps", "32"]),
        (pick_place.main, ["--robot", "xarm6", "--mode", "dry-run", "--speed-mm-s", "100"]),
        (pick_place.main, ["--robot", "xarm6", "--mode", "dry-run", "--transport-speed-mm-s", "250"]),
        (packaging.main, ["--robot", "xarm6", "--mode", "dry-run", "--sim-rate-hz", "250"]),
    ],
)
def test_removed_sim_rate_substeps_and_bio_sim_cli_flags_are_rejected(capsys, fn, argv):
    with pytest.raises(SystemExit) as exc:
        fn(argv)
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def _packaging_spec(config, **overrides):
    kwargs = dict(
        task="packaging",
        gripper="g2",
        config_path=None,
        overrides={"motion.allow_approx_motion": True},
        backend="cpu",
    )
    kwargs.update(overrides)
    return MirrorConfigSpec.for_config(config, **kwargs)


def test_mirror_config_spec_reproduces_parent_config_across_pickle():
    parent = load_robot_config(
        "xarm6",
        task="packaging",
        gripper="g2",
        overrides={"motion.allow_approx_motion": True},
    )
    parent = override_simulation_backend(parent, "cpu")

    spec = pickle.loads(pickle.dumps(_packaging_spec(parent)))
    child = spec.resolve()

    assert effective_config_json(child) == effective_config_json(parent)
    assert child.simulation.backend == "cpu"
    assert child.motion.allow_approx_motion is True


def test_mirror_refuses_a_config_that_differs_from_the_executing_process():
    parent = override_simulation_backend(
        load_robot_config("xarm6", task="packaging", gripper="g2"),
        "cpu",
    )
    # The pre-fix mirror dropped --backend and CLI overrides; that must now be detected.
    dropped = _packaging_spec(parent, overrides={}, backend=None)
    with pytest.raises(RuntimeError, match="refusing to mirror a different configuration"):
        dropped.resolve()


@pytest.mark.parametrize(
    ("module", "argv"),
    [
        (
            pick_place,
            [
                "--robot",
                "xarm6",
                "--mode",
                "sdk-sim",
                "--executor",
                "servo_j",
                "--ip",
                "192.0.2.1",
                "--calibration",
                "calib.yaml",
            ],
        ),
        (
            packaging,
            [
                "--robot",
                "xarm6",
                "--mode",
                "sdk-sim",
                "--executor",
                "servo_j",
                "--ip",
                "192.0.2.1",
                "--calibration",
                "calib.yaml",
            ],
        ),
    ],
)
def test_cli_disconnects_when_identity_validation_fails_after_connect(monkeypatch, module, argv):
    fake_arm = MagicMock(connected=True)
    monkeypatch.setattr(task_runner, "connect", lambda _ip: fake_arm)
    monkeypatch.setattr(task_runner, "get_robot_sn", lambda _arm: "WRONG_SN")
    monkeypatch.setattr(
        task_runner,
        "validate_robot_identity",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("wrong robot")),
    )

    with pytest.raises(RuntimeError, match="wrong robot"):
        module.main(argv)

    fake_arm.disconnect.assert_called_once()


@pytest.mark.parametrize("module", [pick_place, packaging])
@pytest.mark.parametrize("flag", [["--collision-sensitivity", "3"], ["--collision-rebound"]])
def test_collision_flags_require_sim_mode(capsys, module, flag):
    with pytest.raises(SystemExit) as exc:
        module.main(["--robot", "xarm6", "--mode", "dry-run", *flag])
    assert exc.value.code == 2
    assert "require --mode sim" in capsys.readouterr().err

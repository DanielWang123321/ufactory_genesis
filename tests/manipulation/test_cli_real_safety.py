"""P0 safety contract of the pick-place / packaging CLIs (no Genesis, Torch or controller needed)."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import pytest
import yaml

import ufactory.trajectory as trajectory_pkg
from ufactory.cli import packaging, pick_place
from ufactory.config import load_runtime_config
from ufactory.manipulation.commands import sdk_evidence_path
from ufactory.simulation import override_simulation_backend
from ufactory.trajectory.mirror_process import MirrorConfigRequest, effective_config_sha256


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
    monkeypatch.setattr(cli, "load_runtime_config", _forbid(f"{cli_name}.load_runtime_config"))
    monkeypatch.setattr(cli, "_connect", _forbid(f"{cli_name}._connect"))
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


def test_sdk_evidence_goes_beside_report_without_overwriting_it():
    default = Path("reports/sdk_sim_xarm6.json")
    assert sdk_evidence_path(None, default=default) == default
    assert sdk_evidence_path(Path("out/run.json"), default=default) == Path("out/run_sdk_sim.json")
    assert sdk_evidence_path(Path("out/run"), default=default) == Path("out/run_sdk_sim")


BIO_SIM = ["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim"]


@pytest.mark.parametrize("backend", ["cpu", "gpu"])
def test_bio_sim_print_config_prints_resolved_config_without_running(monkeypatch, capsys, backend):
    monkeypatch.setattr(pick_place, "_run_bio_sim", _forbid("Bio G2 simulation"))
    assert pick_place.main([*BIO_SIM, "--backend", backend, "--print-config"]) == 0
    out = capsys.readouterr().out
    printed = yaml.safe_load(out)
    assert printed["gripper"]["adapter"] == "bio_g2"
    assert printed["simulation"]["backend"] == backend


def _fake_replay(monkeypatch) -> list[dict]:
    from types import SimpleNamespace

    from ufactory.safety.approved import issue_approved_program
    from ufactory.safety.gate import program_sha256
    from ufactory.safety.models import TrajectoryCheckReport
    from ufactory.simulation import bio_g2_collision
    from ufactory.trajectory.segments import Program

    calls: list[dict] = []
    fake = ModuleType("ufactory.trajectory.bio_g2_replay")
    fake.DEFAULT_PICK_PLACE_SPEED_MM_S = 200.0  # type: ignore[attr-defined]
    fake.DEFAULT_TRANSPORT_SPEED_MM_S = 250.0  # type: ignore[attr-defined]
    fake.DEFAULT_SUBSTEPS = 2  # type: ignore[attr-defined]
    fake.BioG2SimContext = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    fake.default_phases = lambda *_args, **_kw: ()  # type: ignore[attr-defined]
    fake.bio_g2_safety_config = lambda cfg, **_kw: cfg  # type: ignore[attr-defined]
    fake.build_bio_g2_program = (  # type: ignore[attr-defined]
        lambda frames, *_a, **kw: Program(
            rate=50.0,
            robot_key=frames.runtime.model.key,
            metadata={"task": "bio_g2_microplate", "robot_name": frames.runtime.model.robot_name, **kw},
        )
    )
    fake.run_bio_g2_pick_place = lambda **kw: calls.append(kw) or {"passed": True, "metrics": {}}  # type: ignore[attr-defined]

    def _replay_bio_g2(program, ctx, *, csv_path=None, sim_report_path=None):
        summary = fake.run_bio_g2_pick_place(
            backend=ctx.backend,
            robot=program.metadata["robot_name"],
            headless=ctx.headless,
            executor=program.metadata["executor"],
            speed_mm_s=program.metadata["speed_mm_s"],
            transport_speed_mm_s=program.metadata["transport_speed_mm_s"],
            substeps=program.metadata["substeps"],
            force_percent=program.metadata["force_percent"],
            csv_path=csv_path,
            summary_path=sim_report_path,
        )
        return SimpleNamespace(completed=bool(summary.get("passed")), acceptance=summary)

    fake.replay_bio_g2 = _replay_bio_g2  # type: ignore[attr-defined]
    fake_exec = ModuleType("ufactory.trajectory.sim_executor")
    fake_exec.replay_sim = _replay_bio_g2  # type: ignore[attr-defined]

    class _FakeGate:
        def __init__(self, config, **_kw) -> None:
            self.config = config

        def check_trajectory(self, program, *, executor: str) -> TrajectoryCheckReport:
            return TrajectoryCheckReport(
                format_version=1,
                passed=True,
                program_sha256=program_sha256(program),
                robot_key=self.config.robot.key,
                executor=executor,
                config_sha256=self.config.sha256,
                urdf_sha256="",
                calibration_sha256="",
                scene_sha256="",
                checks=(),
                violations=(),
            )

        def approve_simulation(self, program, report) -> object:
            return issue_approved_program(
                program,
                report,
                expected_serial_number=f"SIMULATED-{self.config.robot.key}",
            )

    monkeypatch.setattr(bio_g2_collision, "BioG2WorkstationCollisionBackend", lambda _frames: object())
    monkeypatch.setattr(pick_place, "build_arm_controller", lambda *_a, **_kw: object())
    monkeypatch.setattr(pick_place, "create_safety_gate", lambda cfg, **_kw: _FakeGate(cfg))
    monkeypatch.setitem(sys.modules, "ufactory.trajectory.sim_executor", fake_exec)
    monkeypatch.setitem(sys.modules, "ufactory.trajectory.bio_g2_replay", fake)
    monkeypatch.setattr(trajectory_pkg, "bio_g2_replay", fake, raising=False)
    monkeypatch.setattr(trajectory_pkg, "sim_executor", fake_exec, raising=False)
    return calls


def test_bio_sim_takes_backend_from_config_override_and_cli(monkeypatch, tmp_path):
    calls = _fake_replay(monkeypatch)
    override_yaml = tmp_path / "cpu.yaml"
    override_yaml.write_text("format_version: 1\nsimulation:\n  backend: cpu\n", encoding="utf-8")

    assert pick_place.main(BIO_SIM) == 0
    assert pick_place.main([*BIO_SIM, "--config", str(override_yaml)]) == 0
    assert pick_place.main([*BIO_SIM, "--config", str(override_yaml), "--backend", "gpu"]) == 0

    assert [call["backend"] for call in calls] == ["gpu", "cpu", "gpu"]
    assert calls[0]["executor"] == "servo_cartesian"
    assert (calls[0]["speed_mm_s"], calls[0]["transport_speed_mm_s"], calls[0]["substeps"]) == (200.0, 250.0, 2)
    assert all(call["headless"] is True for call in calls)


def test_bio_sim_honors_config_show_viewer(monkeypatch, tmp_path):
    calls = _fake_replay(monkeypatch)
    override_yaml = tmp_path / "viewer.yaml"
    override_yaml.write_text("format_version: 1\nsimulation:\n  show_viewer: true\n", encoding="utf-8")

    assert pick_place.main([*BIO_SIM, "--config", str(override_yaml)]) == 0
    assert calls[0]["headless"] is False


@pytest.mark.parametrize(
    "flag",
    [
        ["--calibration", "x.yaml"],
        ["--position-mm", "40"],
        ["--allow-approx-motion"],
        ["--arm-servo-delay"],
        ["--arm-feedforward"],
        ["--collision-sensitivity", "3"],
        ["--collision-rebound"],
    ],
)
def test_bio_sim_rejects_flags_the_replay_cannot_honor(monkeypatch, capsys, flag):
    monkeypatch.setattr(pick_place, "_run_bio_sim", _forbid("Bio G2 simulation"))
    with pytest.raises(SystemExit) as exc:
        pick_place.main([*BIO_SIM, *flag])
    assert exc.value.code == 2
    assert f"Bio Gripper G2 simulation does not support {flag[0]}" in capsys.readouterr().err


@pytest.mark.parametrize("gripper", ["default", "gripper_g2", "robotiq_2f_85", "vacuum_gripper"])
@pytest.mark.parametrize("flag", [["--speed-mm-s", "100"], ["--transport-speed-mm-s", "100"]])
def test_bio_only_flags_are_rejected_for_other_grippers(monkeypatch, capsys, gripper, flag):
    monkeypatch.setattr(pick_place, "load_runtime_config", _forbid("load_runtime_config"))
    argv = ["--robot", "xarm6", "--gripper", gripper, "--mode", "dry-run", "--executor", "servo_j", *flag]
    with pytest.raises(SystemExit) as exc:
        pick_place.main(argv)
    assert exc.value.code == 2
    assert f"{flag[0]}: only supported with --gripper bio_gripper_g2" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("fn", "argv"),
    [
        (pick_place.main, ["--robot", "xarm6", "--mode", "dry-run", "--sim-rate-hz", "250"]),
        (pick_place.main, ["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim", "--substeps", "32"]),
        (packaging.main, ["--robot", "xarm6", "--mode", "dry-run", "--sim-rate-hz", "250"]),
    ],
)
def test_removed_sim_rate_and_substeps_cli_flags_are_rejected(capsys, fn, argv):
    with pytest.raises(SystemExit) as exc:
        fn(argv)
    assert exc.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def _packaging_request(config, **overrides):
    kwargs = dict(
        task="packaging_showcase",
        gripper="g2",
        config_path=None,
        overrides={"motion.allow_approx_motion": True},
        backend="cpu",
    )
    kwargs.update(overrides)
    return MirrorConfigRequest.for_config(config, **kwargs)


def test_mirror_config_request_reproduces_parent_config_across_pickle():
    parent = load_runtime_config(
        "xarm6",
        task="packaging_showcase",
        gripper="g2",
        overrides={"motion.allow_approx_motion": True},
    )
    assert effective_config_sha256(parent) == parent.sha256
    parent = override_simulation_backend(parent, "cpu")

    request = pickle.loads(pickle.dumps(_packaging_request(parent)))
    child = request.resolve()

    assert effective_config_sha256(child) == effective_config_sha256(parent)
    assert child.simulation.backend == "cpu"
    assert child.motion.allow_approx_motion is True


def test_mirror_refuses_a_config_that_differs_from_the_executing_process():
    parent = override_simulation_backend(
        load_runtime_config("xarm6", task="packaging_showcase", gripper="g2"),
        "cpu",
    )
    # The pre-fix mirror dropped --backend and CLI overrides; that must now be detected.
    dropped = _packaging_request(parent, overrides={}, backend=None)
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
    monkeypatch.setattr(module, "_connect", lambda _ip: fake_arm)
    monkeypatch.setattr(module, "get_robot_sn", lambda _arm: "WRONG_SN")
    monkeypatch.setattr(
        module,
        "_validate_robot_identity",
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

"""Mode gates, flange offset, and dry-run trajectory checks for Bio Gripper G2 in pick_place."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from ufactory.config import load_robot_config
from ufactory.grippers.bio_g2 import (
    BIO_G2_CONTROLLER_VALIDATED,
    BIO_GRIPPER_G2_TCP_IN_FLANGE_M,
    bio_g2_controller_mode_error,
)
from ufactory.manipulation.commands import build_arm_controller
from ufactory.robots.assembly import compose_robot_urdf


def _pick_place_module():
    return importlib.import_module("ufactory.cli.pick_place")


def test_bio_g2_controller_validation_matrix() -> None:
    assert BIO_G2_CONTROLLER_VALIDATED == frozenset({("pick_place", "xarm6")})
    assert bio_g2_controller_mode_error("pick_place", "xarm5", "bio_gripper_g2", "dry-run") is None
    sim_err = bio_g2_controller_mode_error("pick_place", "xarm6", "bio_gripper_g2", "sim")
    assert sim_err is not None and "ufactory_genesis_examples" in sim_err
    assert bio_g2_controller_mode_error("pick_place", "xarm6", "bio_gripper_g2", "sdk-sim") is None
    assert bio_g2_controller_mode_error("pick_place", "xarm6", "bio_gripper_g2", "real") is None
    assert bio_g2_controller_mode_error("pick_place", "xarm6", "g2", "real") is None
    for robot in ("xarm5", "xarm7", "uf850"):
        for mode in ("sdk-sim", "real"):
            err = bio_g2_controller_mode_error("pick_place", robot, "bio_gripper_g2", mode)
            assert err is not None and "pick_place on xarm6" in err
            assert "--mode dry-run" in err and "--mode sim or dry-run" not in err


@pytest.mark.parametrize(
    ("argv", "expected_err"),
    [
        (
            [
                "--robot",
                "xarm6",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sdk-sim",
                "--executor",
                "servo_j",
                "--visual",
            ],
            "--visual",
        ),
        (
            [
                "--robot",
                "xarm5",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sdk-sim",
                "--executor",
                "servo_cartesian",
            ],
            "pick_place on xarm6",
        ),
        (
            [
                "--robot",
                "xarm7",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "real",
                "--executor",
                "servo_cartesian",
                "--confirm-real",
            ],
            "pick_place on xarm6",
        ),
    ],
)
def test_bio_g2_non_sim_gates_reject_unsupported_combinations(
    argv: list[str],
    expected_err: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _pick_place_module()
    with pytest.raises(SystemExit) as exc:
        module.main(argv)
    assert exc.value.code == 2
    assert expected_err in capsys.readouterr().err


def test_pick_place_defaults_mode_sim_and_executor_servo_j(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _pick_place_module()
    monkeypatch.setenv("XARM_IP", "")
    args_bio = module.build_parser().parse_args(["--gripper", "bio_gripper_g2"])
    assert args_bio.robot == "xarm6"
    assert args_bio.mode == "sim"
    assert args_bio.executor == "servo_j"

    with pytest.raises(SystemExit) as sim_exc:
        module.main(["--gripper", "bio_gripper_g2"])
    assert sim_exc.value.code == 2
    assert "ufactory_genesis_examples" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        module.main(["--robot", "xarm6_1305", "--gripper", "bio_gripper_g2", "--mode", "real", "--confirm-real"])
    assert exc.value.code == 2
    assert "--ip or XARM_IP" in capsys.readouterr().err


@pytest.mark.parametrize("executor", ["servo_j", "servo_cartesian"])
def test_bio_g2_real_visual_passes_gate_and_reaches_ip_check(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    executor: str,
) -> None:
    module = _pick_place_module()
    monkeypatch.setattr(module, "require_genesis_capabilities", lambda **_kw: None)
    monkeypatch.delenv("XARM_IP", raising=False)
    with pytest.raises(SystemExit) as exc:
        module.main(
            [
                "--robot",
                "xarm6",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "real",
                "--executor",
                executor,
                "--visual",
                "--confirm-real",
            ]
        )
    assert exc.value.code == 2
    err = capsys.readouterr().err
    error_line = err.splitlines()[-1]
    assert "--ip or XARM_IP" in error_line
    assert "servo_cartesian" not in error_line
    assert "requires --executor servo_cartesian" not in err


@pytest.mark.gpu
def test_bio_g2_servo_j_compile_and_dry_run_pass(tmp_path: Path) -> None:
    import numpy as np

    from ufactory.simulation import GenesisRuntimeManager
    from ufactory.trajectory.ik import compile_cartesian_program_to_joint_stream

    module = _pick_place_module()
    cfg = load_robot_config("xarm6", gripper="bio_gripper_g2")
    with GenesisRuntimeManager(cfg.simulation):
        ctx = module._build_ik_scene(cfg, calibration=None)
        q_home = module._arm_q_from_scene(ctx)
        program = compile_cartesian_program_to_joint_stream(module._build_program(cfg, q_home=q_home), ctx)
        home_pregrasp = next(seg for seg in program.segments if seg.label == "home->pregrasp")
        assert home_pregrasp.q_start is not None
        assert float(np.max(np.abs(np.asarray(home_pregrasp.q_start, dtype=np.float64) - q_home))) < 2e-3
        assert ctx.gripper_dof_multipliers == (1.0, -1.0)

    report = tmp_path / "bio_dry_run_servo_j.json"
    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--gripper",
            "bio_gripper_g2",
            "--mode",
            "dry-run",
            "--executor",
            "servo_j",
            "--report",
            str(report),
        ]
    )
    assert rc == 0
    assert report.is_file()
    import json

    assert json.loads(report.read_text(encoding="utf-8"))["passed"] is True


def test_bio_g2_build_program_applies_flange_xy_offset_and_closed_gap() -> None:
    module = _pick_place_module()
    cfg = load_robot_config("xarm6", gripper="bio_gripper_g2")
    urdf = Path(compose_robot_urdf("xarm6_1305", "bio_gripper_g2"))
    kinematics = build_arm_controller(cfg, urdf)
    program = module._build_program(cfg, kinematics)

    expected_obj_x = 0.38 - BIO_GRIPPER_G2_TCP_IN_FLANGE_M[0]
    descend = next(seg for seg in program.segments if seg.label == "descend")
    samples, _ = descend.samples(program.rate)
    assert samples[-1, 0] == pytest.approx(expected_obj_x, abs=1e-6)
    assert samples[-1, 1] == pytest.approx(-0.12, abs=1e-6)
    assert samples[-1, 2] == pytest.approx(0.1595, abs=1e-6)

    grip = next(seg for seg in program.segments if seg.label == "grip")
    grip_samples, _ = grip.samples(program.rate)
    assert grip.gap_start == pytest.approx(0.150, abs=1e-6)
    assert 0.149 < float(grip_samples[0, 0]) <= 0.150
    assert grip_samples[-1, 0] == pytest.approx(0.071, abs=1e-6)


def test_bio_g2_xarm6_dry_run_servo_cartesian_passes(tmp_path: Path) -> None:
    module = _pick_place_module()
    report = tmp_path / "bio_dry_run.json"
    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--gripper",
            "bio_gripper_g2",
            "--mode",
            "dry-run",
            "--executor",
            "servo_cartesian",
            "--report",
            str(report),
        ]
    )
    assert rc == 0
    assert report.is_file()
    import json

    assert json.loads(report.read_text(encoding="utf-8"))["passed"] is True

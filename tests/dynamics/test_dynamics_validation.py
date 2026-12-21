"""Unit tests for enterprise dynamics validation helpers."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, call

import numpy as np
import pytest

from ufactory.cli.dynamics import print_compare_table, run_sim_collision_chain
from ufactory.dynamics.analysis import (
    build_dynamics_sample,
    classify_torque_result,
    validate_urdf_dynamics,
)
from ufactory.dynamics.plot import torque_plot_layout, write_torque_plot
from ufactory.dynamics.poses import dynamics_default_configs, xarm6_default_dynamics_configs
from ufactory.dynamics.report import (
    ABS_ERR_LIMITS,
    REPORT_SCHEMA_VERSION,
    DynamicsRunConfig,
    GenesisDynamicsSample,
    SafePose,
    ValidationStatus,
    compare_report_records,
    dynamics_report_paths,
    joint_torque_rows,
    read_report_records,
    sanitize_report_identity,
    torque_summary,
    write_csv_report,
    write_jsonl_report,
)
from ufactory.hardware.session import RealRobotSession
from ufactory.kinematics.calibration import build_calibrated_urdf
from ufactory.robots.paths import robot_urdf, xarm6_1305_urdf
from ufactory.robots.runtime import DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S, get_robot_runtime_profile


def test_xarm6_urdf_dynamics_static_checks_have_no_errors():
    issues = validate_urdf_dynamics(xarm6_1305_urdf())
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


def test_uf850_urdf_dynamics_static_checks_have_no_errors():
    issues = validate_urdf_dynamics(robot_urdf("uf850"))
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


def test_sim_only_robot_urdf_dynamics_static_checks_have_no_errors():
    for robot_key in ("lite6", "xarm5", "xarm7"):
        issues = validate_urdf_dynamics(robot_urdf(robot_key))
        assert [issue for issue in issues if issue.severity == "ERROR"] == []


@pytest.mark.parametrize(
    ("robot_key", "expected_dof"),
    [
        ("xarm7", 7),
        ("uf850", 6),
        ("lite6", 6),
        ("xarm5", 5),
    ],
)
def test_non_xarm6_default_pose_set_is_balanced_hardware_profile(robot_key: str, expected_dof: int):
    runtime = get_robot_runtime_profile(robot_key)
    configs = dynamics_default_configs(robot_key, include_stress=True)
    names = {name for name, _ in configs}

    assert runtime.dynamics.supports_hardware_validation
    assert len(configs) == 20
    assert names == {str(i) for i in range(20)}
    assert {len(q) for _, q in configs} == {expected_dof}
    assert len(runtime.dynamics.abs_err_limits) == runtime.model.dof
    assert len(runtime.arm.effort_limits) == runtime.model.dof
    assert len(runtime.arm.kp) == runtime.model.dof
    assert len(runtime.arm.kv) == runtime.model.dof


def test_default_pose_set_is_enterprise_scale_and_excludes_stress_pose():
    configs = xarm6_default_dynamics_configs()
    names = {name for name, _ in configs}
    assert len(configs) == 20
    assert names == {str(i) for i in range(20)}
    stress_names = {name for name, _ in xarm6_default_dynamics_configs(include_stress=True)}
    assert stress_names == {str(i) for i in range(20)}


def test_torque_classification_distinguishes_bias_like_single_joint_failure():
    abs_err = np.array([0.1, 0.2, 0.1, 0.1, 0.1, ABS_ERR_LIMITS[5] + 0.05])
    rel_err = abs_err / (ABS_ERR_LIMITS / 0.10)
    status = classify_torque_result(
        settled=True,
        saturated=False,
        tau_real=np.zeros(6),
        abs_err=abs_err,
        rel_err=rel_err,
        l2_err=float(np.linalg.norm(abs_err)),
    )
    assert status == ValidationStatus.FAIL_BIAS


def test_report_jsonl_and_csv_roundtrip(tmp_path: Path):
    pose = SafePose("0", np.zeros(6), 108.0)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(6),
        qvel=np.zeros(6),
        pd_hold_tau=np.ones(6),
        actual_dof_force=np.zeros(6),
        mass_matrix=np.eye(6),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample = build_dynamics_sample(pose, genesis, tau_real=np.ones(6), n_real_samples=3)
    run_config = DynamicsRunConfig(robot_key="xarm6_1305", urdf_path=xarm6_1305_urdf(), mode="unit")

    jsonl = tmp_path / "report.jsonl"
    csv = tmp_path / "report.csv"
    write_jsonl_report([sample], jsonl, run_config=run_config)
    write_csv_report([sample], csv)

    assert read_report_records(jsonl)[0]["pose"] == "0"
    assert read_report_records(csv)[0]["pose"] == "0"
    csv_text = csv.read_text(encoding="utf-8")
    assert "schema_version,pose" in csv_text
    assert "torque_l2_err_nm" in csv_text
    assert "genesis_tau_J1_nm" in csv_text
    assert "sdk_tau_mean_J1_nm" in csv_text
    assert "l2a_l2_err_nm" in csv_text
    assert "l3a_mass_rel_fro" in csv_text
    assert read_report_records(csv)[0]["schema_version"] == REPORT_SCHEMA_VERSION


def test_default_dynamics_report_paths_use_identity_and_run_stamps(tmp_path: Path):
    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity="XI1305/ABC 123",
        report_root=tmp_path,
        stamp="20260702_103201",
    )

    assert sanitize_report_identity("XI1305/ABC 123") == "XI1305_ABC_123"
    assert (
        csv_path == tmp_path / "dyn_ver_XI1305_ABC_123" / "20260702_1032" / "dyn_ver_XI1305_ABC_123_20260702_103201.csv"
    )
    assert jsonl_path == csv_path.with_suffix(".jsonl")
    assert plot_path == csv_path.with_name("dyn_ver_XI1305_ABC_123_20260702_103201_torque.png")


def test_explicit_report_paths_take_precedence(tmp_path: Path):
    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity="XI1305",
        report=tmp_path / "manual.csv",
        jsonl_report=tmp_path / "manual-report.jsonl",
        stamp="20260702_103201",
    )

    assert csv_path == tmp_path / "manual.csv"
    assert jsonl_path == tmp_path / "manual-report.jsonl"
    assert plot_path == tmp_path / "manual_torque.png"


def test_v3_report_rows_expose_human_readable_torque_fields(tmp_path: Path):
    runtime = get_robot_runtime_profile("xarm7")
    pose = SafePose("5", np.zeros(7), 500.0)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(7),
        qvel=np.zeros(7),
        pd_hold_tau=np.array([0.0, 20.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        actual_dof_force=np.zeros(7),
        mass_matrix=np.eye(7),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=np.array([0.0, 34.159194, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tau_real_std=np.array([0.0, 0.298257, 0.0, 0.0, 0.0, 0.0, 0.0]),
        n_real_samples=31,
    )

    csv = tmp_path / "report.csv"
    write_csv_report([sample], csv, runtime_profile=runtime)
    text = csv.read_text(encoding="utf-8")

    assert "genesis_tau_J2_nm" in text
    assert "sdk_tau_mean_J2_nm" in text
    assert "abs_limit_J2_nm" in text
    assert "20.824854" in text
    assert "34.159194" in text
    summary = torque_summary(sample, runtime_profile=runtime)
    assert summary["worst_joint"] == "J2"
    assert summary["torque_l2_limit_nm"] == runtime.dynamics.l2_err_limit
    rows = joint_torque_rows(sample, runtime_profile=runtime)
    assert rows[1]["genesis_tau_nm"] == 20.824854
    assert rows[1]["sdk_tau_mean_nm"] == 34.159194


def test_read_report_records_supports_legacy_v2_csv(tmp_path: Path):
    csv = tmp_path / "legacy.csv"
    csv.write_text(
        "schema_version,pose,status,l2_err,q1,pd_hold_tau1,tau_real1,abs_err1\n2,home,PASS,1.0,0.0,3.0,1.0,2.0\n",
        encoding="utf-8",
    )

    record = read_report_records(csv)[0]
    assert record["schema_version"] == "2"
    assert record["signed_err"] == [2.0]
    assert record["abs_err"] == [2.0]


def test_failure_detail_prints_theory_sdk_and_thresholds(capsys):
    runtime = get_robot_runtime_profile("xarm7")
    pose = SafePose("5", np.zeros(7), 500.0)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(7),
        qvel=np.zeros(7),
        pd_hold_tau=np.array([0.0, 20.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        actual_dof_force=np.zeros(7),
        mass_matrix=np.eye(7),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=np.array([0.0, 40.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tau_real_std=np.array([0.0, 0.298257, 0.0, 0.0, 0.0, 0.0, 0.0]),
        n_real_samples=31,
    )

    print_compare_table([sample], runtime_profile=runtime)
    out = capsys.readouterr().out

    assert "genesis_tau_nm" in out
    assert "sdk_tau_mean_nm" in out
    assert "abs_limit_nm" in out
    assert "20.824854" in out
    assert "40.824854" in out


def test_torque_plot_layouts_and_generation(tmp_path: Path):
    pytest.importorskip("matplotlib")
    runtime6 = get_robot_runtime_profile("xarm6")
    runtime7 = get_robot_runtime_profile("xarm7")
    assert torque_plot_layout(6) == (2, 3)
    assert torque_plot_layout(7) == (3, 3)

    pose6 = SafePose("0", np.zeros(6), 100.0)
    genesis6 = GenesisDynamicsSample(
        q_actual=np.zeros(6),
        qvel=np.zeros(6),
        pd_hold_tau=np.ones(6),
        actual_dof_force=np.zeros(6),
        mass_matrix=np.eye(6),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample6 = build_dynamics_sample(pose6, genesis6, runtime_profile=runtime6, tau_real=np.ones(6), n_real_samples=3)
    out6 = tmp_path / "xarm6_torque.png"
    assert write_torque_plot([sample6], out6, runtime_profile=runtime6)
    assert out6.exists() and out6.stat().st_size > 0

    pose7 = SafePose("0", np.zeros(7), 100.0)
    genesis7 = GenesisDynamicsSample(
        q_actual=np.zeros(7),
        qvel=np.zeros(7),
        pd_hold_tau=np.ones(7),
        actual_dof_force=np.zeros(7),
        mass_matrix=np.eye(7),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample7 = build_dynamics_sample(pose7, genesis7, runtime_profile=runtime7, tau_real=np.ones(7), n_real_samples=3)
    out7 = tmp_path / "xarm7_torque.png"
    assert write_torque_plot([sample7], out7, runtime_profile=runtime7)
    assert out7.exists() and out7.stat().st_size > 0

    dry_run_sample = build_dynamics_sample(pose6, genesis6, runtime_profile=runtime6, skip_reason="dry-run")
    assert not write_torque_plot([dry_run_sample], tmp_path / "dry_run.png", runtime_profile=runtime6)


def test_compare_report_records_uses_signed_residuals():
    old = [{"signed_err": [1, 2, 3, 4, 5, 6]}]
    new = [{"signed_err": [2, 2, 3, 4, 5, 9]}]
    stats = compare_report_records(old, new)
    assert stats[0]["bias_delta"] == 1
    assert stats[5]["new_bias"] == 9


def test_report_compare_supports_seven_dof():
    old = [{"signed_err": [1, 2, 3, 4, 5, 6, 7]}]
    new = [{"signed_err": [1, 2, 3, 4, 5, 6, 9]}]
    stats = compare_report_records(old, new)
    assert len(stats) == 7
    assert stats[6]["bias_delta"] == 2


def test_calibrated_urdf_defaults_to_cache(tmp_path: Path):
    kinematics = {
        f"joint{i}": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0} for i in range(1, 7)
    }
    out = Path(build_calibrated_urdf(xarm6_1305_urdf(), kinematics, suffix="unit", output_dir=str(tmp_path)))
    assert out.parent == tmp_path
    assert out.name.endswith("_calib.urdf")
    assert out.exists()


def test_real_robot_collect_hold_samples_uses_statistics():
    session = object.__new__(RealRobotSession)
    arm = MagicMock()
    arm.get_joint_states.side_effect = [
        (0, [np.zeros(7).tolist(), np.zeros(7).tolist(), np.ones(7).tolist()]),
        (0, [np.zeros(7).tolist(), np.zeros(7).tolist(), (np.ones(7) * 3).tolist()]),
    ]
    arm.get_joints_torque.side_effect = [
        (0, np.ones(7).tolist()),
        (0, (np.ones(7) * 3).tolist()),
    ]
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)

    sample = session.collect_hold_samples(duration_s=0.0)
    assert sample.n_samples == 1
    assert np.allclose(sample.tau, np.ones(6))
    assert np.allclose(sample.tau_direct, np.ones(6))


def test_run_sim_collision_chain_moves_through_poses_in_order(monkeypatch):
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _: None)
    arm = MagicMock()
    arm.error_code = 0
    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)

    calls: list[tuple[str, np.ndarray]] = []

    def move_to(q, *, speed_rad_s, wait, move_strategy):
        del speed_rad_s, wait, move_strategy
        calls.append(("move", np.asarray(q, dtype=np.float64)))
        return 0

    session.move_to = move_to

    poses = [
        ("0", np.zeros(6)),
        ("pose_a", np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("pose_b", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
    ]
    results = run_sim_collision_chain(
        session,
        poses,
        speed_rad_s=DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy="direct",
    )

    assert len(results) == 3
    assert all(r.passed for r in results)
    assert [name for name, _ in poses] == [r.pose_name for r in results]
    assert len(calls) == 3
    assert np.allclose(calls[0][1], np.zeros(6))
    assert np.allclose(calls[1][1], poses[1][1])
    assert np.allclose(calls[2][1], poses[2][1])


def test_run_sim_collision_chain_records_failure_and_recovers(monkeypatch):
    from ufactory.hardware.session import RobotMotionError

    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _: None)
    arm = MagicMock()
    arm.error_code = 0
    session = object.__new__(RealRobotSession)
    session.arm = arm
    session.dof = 6
    session.home_qpos = np.zeros(6)

    def move_to(q, *, speed_rad_s, wait, move_strategy):
        del speed_rad_s, wait, move_strategy
        if float(np.asarray(q)[0]) == 0.2:
            raise RobotMotionError(
                "collision",
                code=22,
                waypoint_index=1,
                waypoint_count=1,
                target_q=q,
                waypoint_q=q,
            )
        return 0

    session.move_to = move_to

    poses = [
        ("0", np.zeros(6)),
        ("bad", np.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0])),
        ("next", np.array([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])),
    ]
    results = run_sim_collision_chain(
        session,
        poses,
        speed_rad_s=DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy="direct",
    )

    assert results[0].passed
    assert not results[1].passed
    assert results[1].error_code == 22
    assert results[2].passed


def test_check_controller_tcp_offset_z_blocks_nonzero_offset_below_table(monkeypatch):
    from ufactory.cli.dynamics import _check_controller_tcp_offset_z

    clock = {"t": 0.0}
    monkeypatch.setattr("ufactory.kinematics.tcp_offset.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr(
        "ufactory.kinematics.tcp_offset.time.sleep",
        lambda dt: clock.__setitem__("t", clock["t"] + dt),
    )

    session = object.__new__(RealRobotSession)
    arm = MagicMock()
    arm.error_code = 0
    arm.tcp_offset = [0.0, 0.0, 173.5, 0.0, 0.0, 0.0]

    def fk(angles, input_is_radian=True, return_is_radian=True):
        del input_is_radian, return_is_radian
        if np.allclose(angles, np.zeros(6)):
            return 0, [207.0, 0.0, -58.5, 3.14, 0.0, 0.0]
        return 0, [300.0, 0.0, 200.0, 3.14, 0.0, 0.0]

    arm.get_forward_kinematics.side_effect = fk
    session.arm = arm

    poses = [
        SafePose("0", np.array([0.5, -0.5, 0.0, 0.0, 0.0, 0.0]), 200.0),
        SafePose("9", np.zeros(6), 113.5),
    ]
    reasons = _check_controller_tcp_offset_z(session, poses, np.zeros(6))
    assert reasons == ["home: EE z -58.50 mm <= 0.00 mm"]

    arm.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert _check_controller_tcp_offset_z(session, poses, np.zeros(6)) == []


def test_cli_hardware_check_aborts_before_motion_when_tcp_offset_fails_z_precheck(monkeypatch, capsys):
    from ufactory.cli import dynamics as dyn_cli

    monkeypatch.setattr(
        "ufactory.kinematics.calibration.resolve_kinematics_suffix_from_ip",
        lambda *args, **kwargs: (None, "XI130505L56A01"),
    )
    monkeypatch.setattr(
        "ufactory.kinematics.calibration.prepare_robot_model_for_verification",
        lambda *args, **kwargs: (xarm6_1305_urdf(), None),
    )
    monkeypatch.setattr(dyn_cli, "validate_urdf_dynamics", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        dyn_cli,
        "genesis_dynamics_scene",
        lambda *args, **kwargs: nullcontext(("scene", "robot", "ee", [0, 1, 2, 3, 4, 5])),
    )
    monkeypatch.setattr(dyn_cli, "compute_ee_z_table_from_sim", lambda *args, **kwargs: {"0": 200.0, "9": 113.5})
    monkeypatch.setattr(dyn_cli, "load_reference_backend", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        dyn_cli,
        "_run_genesis_samples",
        lambda *args, **kwargs: {
            "0": MagicMock(q_actual=np.zeros(6)),
            "9": MagicMock(q_actual=np.zeros(6)),
        },
    )

    fake_session = MagicMock()
    fake_session.arm.error_code = 0
    fake_session.arm.tcp_offset = [0.0, 0.0, 173.5, 0.0, 0.0, 0.0]
    fake_session.arm.get_forward_kinematics.return_value = (0, [207.0, 0.0, -58.5, 3.14, 0.0, 0.0])
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *args, **kwargs: fake_session)

    rc = dyn_cli.main_hardware_check(["--robot", "xarm6", "--ip", "192.168.1.60", "--confirm-real", "--poses", "0,9"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "Controller has non-zero tcp_offset and failed EE z > 0 precheck" in out
    assert "home: EE z -58.50 mm <= 0.00 mm" in out
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.sample_at_hold.assert_not_called()
    fake_session.return_home.assert_not_called()
    fake_session.disconnect.assert_called_once()


@pytest.mark.parametrize("problems", [[], ["tcp_load: [0.82, 0.0, 0.0, 48.0] -> [0.0, 0.0, 0.0, 0.0]"]])
def test_sim_collision_check_keeps_tool_settings_and_verifies_restore(monkeypatch, capsys, tmp_path, problems):
    from ufactory.cli import dynamics as dyn_cli
    from ufactory.hardware.session import ControllerSettings

    fake_session = MagicMock()
    fake_session.finish_simulation_collision_check.return_value = list(problems)
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *args, **kwargs: fake_session)
    monkeypatch.setattr(
        "ufactory.hardware.session.read_controller_settings",
        lambda _arm: ControllerSettings((0.82, 0.0, 0.0, 48.0), (0.0, 0.0, -1.0), 0, True),
    )
    monkeypatch.setattr(
        dyn_cli,
        "run_sim_collision_chain",
        lambda *args, **kwargs: [dyn_cli.SimCollisionResult(pose_name="0", passed=True)],
    )
    report = tmp_path / "sim.csv"

    rc = dyn_cli.main_sim_collision_check(
        ["--robot", "xarm6", "--ip", "192.0.2.1", "--poses", "0", "--report", str(report)]
    )
    out = capsys.readouterr().out

    fake_session.configure_for_simulation_collision_check.assert_called_once()
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.finish_simulation_collision_check.assert_called_once()
    fake_session.disconnect.assert_called_once()
    assert report.is_file()
    if problems:
        assert rc == 1
        assert "[WARN] controller not restored: tcp_load" in out
    else:
        assert rc == 0
        assert "read back unchanged" in out


def _make_collision_session_for_cli(
    *,
    error_code: int = 0,
    state: int = 2,
    self_collision: int = 0,
    is_simulation_robot: bool = False,
) -> tuple[RealRobotSession, MagicMock]:
    arm = MagicMock()
    arm.error_code = error_code
    arm.warn_code = 0
    arm.state = state
    arm.mode = 0
    arm.get_state.return_value = (0, state)
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.motor_enable_states = [1] * 6
    arm.motor_brake_states = [1] * 6
    arm.tcp_load = [0.82, [0.0, 0.0, 48.0]]
    arm.gravity_direction = [0.0, 0.0, -1.0]
    arm.get_report_tau_or_i.return_value = (0, 0)
    arm.self_collision_params = [self_collision, 9, [0.0] * 6]
    arm.is_simulation_robot = is_simulation_robot
    arm.set_simulation_robot.return_value = 0
    arm.set_self_collision_detection.return_value = 0
    session = object.__new__(RealRobotSession)
    session.ip = "192.0.2.1"
    session.robot_key = "xarm6_1305"
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    session.arm = arm
    return session, arm


def test_sim_collision_check_does_not_write_when_ensure_ready_rejects_faulted_controller(monkeypatch, capsys):
    from ufactory.cli import dynamics as dyn_cli

    session, arm = _make_collision_session_for_cli(error_code=2, state=4, self_collision=0)
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *a, **kw: session)

    with pytest.raises(RuntimeError, match="error_code=2"):
        dyn_cli.main_sim_collision_check(["--robot", "xarm6", "--ip", "192.0.2.1", "--poses", "0"])

    arm.set_simulation_robot.assert_not_called()
    arm.set_self_collision_detection.assert_not_called()
    arm.disconnect.assert_called_once()
    assert "simulation mode was not entered" in capsys.readouterr().out


def test_sim_collision_check_leaves_sim_without_touching_self_collision_on_switch_timeout(monkeypatch):
    from ufactory.cli import dynamics as dyn_cli

    clock = {"t": 0.0}
    monkeypatch.setattr("ufactory.hardware.session.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr(
        "ufactory.hardware.session.time.sleep",
        lambda dt: clock.__setitem__("t", clock["t"] + dt),
    )

    session, arm = _make_collision_session_for_cli(error_code=0, state=2, self_collision=0, is_simulation_robot=False)
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *a, **kw: session)

    with pytest.raises(RuntimeError, match="simulation robot did not switch"):
        dyn_cli.main_sim_collision_check(["--robot", "xarm6", "--ip", "192.0.2.1", "--poses", "0"])

    assert arm.set_simulation_robot.call_args_list == [call(on_off=True), call(on_off=False)]
    arm.set_self_collision_detection.assert_not_called()
    arm.disconnect.assert_called_once()


def test_capture_self_contacts_handles_none_contacts_and_forces():
    from ufactory.dynamics.probe import capture_self_contacts

    assert capture_self_contacts(MagicMock(get_contacts=MagicMock(return_value=None))) == []
    stale_robot = MagicMock(
        get_contacts=MagicMock(
            return_value={
                "link_a": np.array([1]),
                "link_b": np.array([2]),
                "force_a": None,
            }
        )
    )
    assert capture_self_contacts(stale_robot) == []


def test_report_roundtrip_and_compare_table_include_physical_current_fields(tmp_path: Path, capsys):
    runtime = get_robot_runtime_profile("xarm6")
    pose = SafePose("0", np.zeros(6), 150.0)
    g_ref = np.array([0.0, -7.33, -9.85, -0.22, -0.91, 0.0], dtype=np.float64)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(6),
        qvel=np.zeros(6),
        pd_hold_tau=g_ref,
        actual_dof_force=np.zeros(6),
        mass_matrix=np.eye(6),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    kt = np.asarray(runtime.arm.dynamics.kt_output_nm_per_a, dtype=np.float64)
    current = (g_ref + np.array([1.0, 2.0, -1.5, 0.5, -0.4, 0.2])) / kt
    sample = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=g_ref,
        current_real=current,
        current_real_std=np.full(6, 0.02),
        reference_gravity_tau=g_ref,
        n_real_samples=10,
    )

    csv_path = tmp_path / "with_current.csv"
    jsonl_path = tmp_path / "with_current.jsonl"
    run_config = DynamicsRunConfig(robot_key="xarm6_1305", urdf_path=xarm6_1305_urdf(), mode="unit")
    write_csv_report([sample], csv_path, runtime_profile=runtime)
    write_jsonl_report([sample], jsonl_path, run_config=run_config, runtime_profile=runtime)

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "tau_current_excess_l2_nm" in csv_text
    assert "tau_current_band_status" in csv_text
    assert "real_current_mean_J1_a" in csv_text
    assert "real_tau_current_J2_nm" in csv_text
    assert "tau_current_excess_J2_nm" in csv_text

    jsonl_rec = read_report_records(jsonl_path)[0]
    assert jsonl_rec["has_current_torque"] is True
    assert jsonl_rec["tau_current_band_status"] == "pass"
    assert jsonl_rec["torque_compare"]["source_sdk_semantics"] == "controller_gravity_model_at_static_hold"
    assert jsonl_rec["torque_compare"]["source_physical_current"] == "kt_output_times_actual_current_mean"

    print_compare_table([sample], runtime_profile=runtime)
    out = capsys.readouterr().out
    assert "Physical motor current check" in out
    assert "PASS" in out


def test_dynamics_sim_and_hardware_forward_backend_visual_speed_and_xarm_ip(monkeypatch, tmp_path: Path):
    from ufactory.cli import dynamics as dyn_cli

    ip_lookups: list[str] = []
    scene_calls: list[dict] = []
    monkeypatch.setenv("XARM_IP", "192.0.2.55")
    monkeypatch.setattr(
        "ufactory.kinematics.calibration.resolve_kinematics_suffix_from_ip",
        lambda ip, *_a, **_kw: ip_lookups.append(ip) or (None, None),
    )
    monkeypatch.setattr(
        "ufactory.kinematics.calibration.prepare_robot_model_for_verification",
        lambda *_a, **_kw: (xarm6_1305_urdf(), None),
    )
    monkeypatch.setattr(dyn_cli, "validate_urdf_dynamics", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        dyn_cli,
        "genesis_dynamics_scene",
        lambda *_a, **kw: scene_calls.append(kw) or nullcontext(("scene", "robot", "ee", [0, 1, 2, 3, 4, 5])),
    )
    monkeypatch.setattr(dyn_cli, "compute_ee_z_table_from_sim", lambda *_a, **_kw: {"0": 200.0})
    monkeypatch.setattr(dyn_cli, "load_reference_backend", lambda *_a, **_kw: None)
    fake_sample = GenesisDynamicsSample(
        q_actual=np.zeros(6, dtype=np.float64),
        qvel=np.zeros(6, dtype=np.float64),
        pd_hold_tau=np.zeros(6, dtype=np.float64),
        actual_dof_force=np.zeros(6, dtype=np.float64),
        mass_matrix=np.eye(6, dtype=np.float64),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
        armature=np.zeros(6, dtype=np.float64),
    )
    monkeypatch.setattr(dyn_cli, "_run_genesis_samples", lambda *_a, **_kw: {"0": fake_sample})
    monkeypatch.setattr(dyn_cli, "genesis_pd_hold_torque_at_q", lambda *_a, **_kw: fake_sample)
    monkeypatch.setattr(dyn_cli, "read_joint_armature", lambda *_a: np.zeros(6))
    monkeypatch.setattr(dyn_cli, "read_joint_damping", lambda *_a: np.zeros(6))
    monkeypatch.setattr(dyn_cli, "read_joint_frictionloss", lambda *_a: np.zeros(6))

    sim_csv = tmp_path / "sim.csv"
    rc_sim = dyn_cli.main_sim_check(
        [
            "--backend",
            "cpu",
            "--random-count",
            "0",
            "--report",
            str(sim_csv),
            "--jsonl-report",
            str(tmp_path / "sim.jsonl"),
        ]
    )
    assert rc_sim == 0
    assert ip_lookups == []  # sim check ignores ambient XARM_IP
    assert scene_calls[-1]["backend"] == "cpu"

    hw_dry_csv = tmp_path / "hw_dry.csv"
    rc_dry = dyn_cli.main_hardware_check(
        [
            "--dry-run",
            "--backend",
            "cpu",
            "--visual",
            "--joint-speed-rad-s",
            "0.42",
            "--poses",
            "0",
            "--report",
            str(hw_dry_csv),
            "--jsonl-report",
            str(tmp_path / "hw_dry.jsonl"),
        ]
    )
    assert rc_dry == 0
    assert ip_lookups == []  # --dry-run ignores ambient XARM_IP
    assert scene_calls[-1]["backend"] == "cpu"
    assert scene_calls[-1]["show_viewer"] is True

    fake_session = MagicMock()
    fake_session.arm.error_code = 0
    fake_session.arm.tcp_offset = [0.0, 0.0, 173.5, 0.0, 0.0, 0.0]
    fake_session.arm.get_forward_kinematics.return_value = (0, [207.0, 0.0, -58.5, 3.14, 0.0, 0.0])
    session_ips: list[str] = []
    monkeypatch.setattr(
        "ufactory.hardware.session.RealRobotSession",
        lambda ip, *_a, **_kw: session_ips.append(ip) or fake_session,
    )
    rc_hw = dyn_cli.main_hardware_check(
        [
            "--confirm-real",
            "--poses",
            "0",
            "--backend",
            "cpu",
            "--report",
            str(tmp_path / "hw.csv"),
            "--jsonl-report",
            str(tmp_path / "hw.jsonl"),
        ]
    )
    assert rc_hw == 1
    assert ip_lookups == ["192.0.2.55"]
    assert session_ips == ["192.0.2.55"]


def _patch_dynamics_offline_env(monkeypatch, tmp_path):
    from ufactory.cli import dynamics as dyn_cli

    monkeypatch.setattr(
        "ufactory.kinematics.calibration.resolve_kinematics_suffix_from_ip",
        lambda *_a, **_kw: (None, "XI130505L56A01"),
    )
    monkeypatch.setattr(
        "ufactory.kinematics.calibration.prepare_robot_model_for_verification",
        lambda *_a, **_kw: (xarm6_1305_urdf(), None),
    )
    monkeypatch.setattr(dyn_cli, "validate_urdf_dynamics", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        dyn_cli,
        "genesis_dynamics_scene",
        lambda *_a, **_kw: nullcontext(("scene", "robot", "ee", [0, 1, 2, 3, 4, 5])),
    )
    monkeypatch.setattr(dyn_cli, "compute_ee_z_table_from_sim", lambda *_a, **_kw: {"0": 200.0})
    monkeypatch.setattr(dyn_cli, "load_reference_backend", lambda *_a, **_kw: None)
    fake_sample = GenesisDynamicsSample(
        q_actual=np.zeros(6, dtype=np.float64),
        qvel=np.zeros(6, dtype=np.float64),
        pd_hold_tau=np.ones(6, dtype=np.float64),
        actual_dof_force=np.ones(6, dtype=np.float64),
        mass_matrix=np.eye(6, dtype=np.float64),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
        armature=np.zeros(6, dtype=np.float64),
    )
    monkeypatch.setattr(dyn_cli, "_run_genesis_samples", lambda *_a, **_kw: {"0": fake_sample})
    monkeypatch.setattr(dyn_cli, "read_joint_armature", lambda *_a: np.zeros(6))
    monkeypatch.setattr(dyn_cli, "read_joint_damping", lambda *_a: np.zeros(6))
    monkeypatch.setattr(dyn_cli, "read_joint_frictionloss", lambda *_a: np.zeros(6))
    monkeypatch.setattr(
        dyn_cli,
        "evaluate_pd_hold_gate",
        lambda *_a, **_kw: MagicMock(block_hardware=False, reason="ok"),
    )
    monkeypatch.setattr(dyn_cli, "genesis_sample_for_torque_compare", lambda s, _g: s)
    monkeypatch.setattr(dyn_cli, "write_torque_plot", lambda *_a, **_kw: False)
    return dyn_cli


def test_dynamics_hardware_check_mode_conflict_and_dry_run_zero_sessions(monkeypatch, capsys):
    from ufactory.cli import dynamics as dyn_cli

    sessions: list[object] = []
    ip_lookups: list[str] = []
    monkeypatch.setattr(
        "ufactory.hardware.session.RealRobotSession",
        lambda *a, **kw: sessions.append((a, kw)) or MagicMock(),
    )
    monkeypatch.setattr(
        "ufactory.kinematics.calibration.resolve_kinematics_suffix_from_ip",
        lambda ip, *_a, **_kw: ip_lookups.append(ip) or (None, None),
    )

    with pytest.raises(SystemExit) as exc:
        dyn_cli.main_hardware_check(["--dry-run", "--hold-current-only", "--ip", "192.0.2.1"])
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    assert sessions == []
    assert ip_lookups == []

    # Even with explicit --ip and XARM_IP, --dry-run creates zero controller sessions.
    monkeypatch.setenv("XARM_IP", "192.0.2.99")
    monkeypatch.setattr(
        "ufactory.kinematics.calibration.prepare_robot_model_for_verification",
        lambda *_a, **_kw: (xarm6_1305_urdf(), None),
    )
    monkeypatch.setattr(dyn_cli, "validate_urdf_dynamics", lambda *_a, **_kw: [])
    monkeypatch.setattr(
        dyn_cli,
        "genesis_dynamics_scene",
        lambda *_a, **_kw: nullcontext(("scene", "robot", "ee", [0, 1, 2, 3, 4, 5])),
    )
    monkeypatch.setattr(dyn_cli, "compute_ee_z_table_from_sim", lambda *_a, **_kw: {"0": 200.0})
    monkeypatch.setattr(dyn_cli, "load_reference_backend", lambda *_a, **_kw: None)
    fake_sample = GenesisDynamicsSample(
        q_actual=np.zeros(6, dtype=np.float64),
        qvel=np.zeros(6, dtype=np.float64),
        pd_hold_tau=np.zeros(6, dtype=np.float64),
        actual_dof_force=np.zeros(6, dtype=np.float64),
        mass_matrix=np.eye(6, dtype=np.float64),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
        armature=np.zeros(6, dtype=np.float64),
    )
    monkeypatch.setattr(dyn_cli, "_run_genesis_samples", lambda *_a, **_kw: {"0": fake_sample})
    monkeypatch.setattr(dyn_cli, "read_joint_armature", lambda *_a: np.zeros(6))
    monkeypatch.setattr(dyn_cli, "read_joint_damping", lambda *_a: np.zeros(6))
    monkeypatch.setattr(dyn_cli, "read_joint_frictionloss", lambda *_a: np.zeros(6))
    rc = dyn_cli.main_hardware_check(["--dry-run", "--ip", "192.0.2.1", "--poses", "0", "--backend", "cpu"])
    assert rc == 0
    assert sessions == []
    assert ip_lookups == []


def test_dynamics_hold_current_only_is_strictly_read_only(monkeypatch, capsys):
    import sys
    from types import ModuleType

    from ufactory.cli import dynamics as dyn_cli
    from ufactory.hardware.session import read_controller_settings

    monkeypatch.setattr("ufactory.hardware.session.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)

    write_calls: list[str] = []

    class _ReadOnlyArm:
        def __init__(self, _ip: str, is_radian: bool = True) -> None:
            del is_radian
            self.connected = True
            self.axis = 6
            self.device_type = 6
            self.error_code = 0
            self.warn_code = 0
            self.state = 2
            self.mode = 0
            self.version = "2.5.0"
            self.sn = "XI130505L56A01"
            self.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.tcp_load = [1.0, [0.0, 0.0, 13.0]]
            self.gravity_direction = [0.0, 1.0, 0.0]
            self.currents = [0.5, -1.2, 0.8, 0.1, -0.2, 0.05]
            self.self_collision_params = [1, 9, [0.0] * 6]
            self.disconnected = False

        def get_state(self):
            return 0, self.state

        def get_report_tau_or_i(self):
            return 0, 1

        def get_joint_states(self, is_radian=True, num=3):
            del is_radian, num
            return 0, ([0.1, -0.2, 0.3, 0.0, 0.4, 0.0], [0.0] * 6, [0.2, -3.1, 1.5, 0.1, -0.4, 0.02])

        def get_joints_torque(self):
            return 0, [0.2, -3.1, 1.5, 0.1, -0.4, 0.02]

        def motion_enable(self, *_a, **_kw):
            write_calls.append("motion_enable")
            return 0

        def set_mode(self, *_a, **_kw):
            write_calls.append("set_mode")
            return 0

        def set_state(self, *_a, **_kw):
            write_calls.append("set_state")
            return 0

        def set_gravity_direction(self, *_a, **_kw):
            write_calls.append("set_gravity_direction")
            return 0

        def set_tcp_load(self, *_a, **_kw):
            write_calls.append("set_tcp_load")
            return 0

        def set_report_tau_or_i(self, *_a, **_kw):
            write_calls.append("set_report_tau_or_i")
            return 0

        def disconnect(self):
            self.disconnected = True

    created_arms: list[_ReadOnlyArm] = []

    def _make_arm(ip: str, is_radian: bool = True) -> _ReadOnlyArm:
        arm = _ReadOnlyArm(ip, is_radian=is_radian)
        created_arms.append(arm)
        return arm

    xarm_mod = ModuleType("xarm")
    xarm_wrapper = ModuleType("xarm.wrapper")
    xarm_wrapper.XArmAPI = _make_arm  # type: ignore[attr-defined]
    xarm_mod.wrapper = xarm_wrapper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "xarm", xarm_mod)
    monkeypatch.setitem(sys.modules, "xarm.wrapper", xarm_wrapper)

    monkeypatch.setattr(
        dyn_cli,
        "genesis_dynamics_scene",
        lambda *_a, **_kw: pytest.fail("--hold-current-only must not build Genesis scene"),
    )

    rc = dyn_cli.main_hardware_check(
        ["--robot", "xarm6", "--ip", "192.0.2.10", "--confirm-real", "--hold-current-only"]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert len(created_arms) == 1
    arm = created_arms[0]
    assert arm.disconnected is True
    assert write_calls == []
    settings_after = read_controller_settings(arm)
    assert settings_after.tcp_load == (1.0, 0.0, 0.0, 13.0)
    assert settings_after.gravity_direction == (0.0, 1.0, 0.0)
    assert settings_after.report_tau_or_i == 1
    assert "Current q" in out
    assert "joint_states effort" in out


def test_dynamics_hardware_check_ingress_fail_and_abort_zero_return_home(monkeypatch, tmp_path: Path):
    import json

    from ufactory.hardware.session import RealRobotSample, RobotMotionError

    dyn_cli = _patch_dynamics_offline_env(monkeypatch, tmp_path)

    def _make_fake_session():
        fake = MagicMock()
        fake.arm.error_code = 0
        fake.arm.tcp_offset = [0.0] * 6
        fake.arm.version = "2.5.0"
        fake.arm.sn = "XI130505L56A01"
        fake.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
        fake.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
        fake.arm.gravity_direction = [0.0, 0.0, -1.0]
        fake.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
        return fake

    # 1. Ingress path failure -> 0 displacement calls, 0 return_home calls.
    ingress_session = _make_fake_session()
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *_a, **_kw: ingress_session)
    monkeypatch.setattr(dyn_cli, "_check_controller_tcp_offset_z", lambda *_a: [])
    monkeypatch.setattr(
        dyn_cli,
        "_hardware_path_reasons_by_waypoint",
        lambda **_kw: ["waypoint 1/1 [direct]: EE z -10.00 mm < z_min 50.00 mm"],
    )
    rc_ingress_fail = dyn_cli.main_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--poses",
            "0",
            "--report",
            str(tmp_path / "ing_fail.csv"),
            "--jsonl-report",
            str(tmp_path / "ing_fail.jsonl"),
        ]
    )
    assert rc_ingress_fail == 1
    ingress_session.sample_at_hold.assert_not_called()
    ingress_session.return_home.assert_not_called()
    ingress_session.disconnect.assert_called_once()

    # 2. RobotMotionError & KeyboardInterrupt mid-sampling -> 0 return_home calls.
    monkeypatch.setattr(dyn_cli, "_hardware_path_reasons_by_waypoint", lambda **_kw: [])
    for exc in (
        RobotMotionError(
            "motion fail",
            code=9,
            waypoint_index=1,
            waypoint_count=1,
            target_q=np.zeros(6),
            waypoint_q=np.zeros(6),
        ),
        KeyboardInterrupt(),
    ):
        abort_session = _make_fake_session()
        abort_session.sample_at_hold.side_effect = exc
        monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *_a, _s=abort_session, **_kw: _s)
        if isinstance(exc, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                dyn_cli.main_hardware_check(["--robot", "xarm6", "--ip", "192.0.2.1", "--confirm-real", "--poses", "0"])
        else:
            rc_err = dyn_cli.main_hardware_check(
                [
                    "--robot",
                    "xarm6",
                    "--ip",
                    "192.0.2.1",
                    "--confirm-real",
                    "--poses",
                    "0",
                    "--report",
                    str(tmp_path / "abort.csv"),
                    "--jsonl-report",
                    str(tmp_path / "abort.jsonl"),
                ]
            )
            assert rc_err == 1
        abort_session.return_home.assert_not_called()
        abort_session.disconnect.assert_called_once()

    # 3. Normal completion -> checked return_home recorded in JSONL run_config.path_checks.
    ok_session = _make_fake_session()
    ok_session.sample_at_hold.return_value = RealRobotSample(
        q=np.zeros(6),
        qvel=np.zeros(6),
        tau=np.ones(6),
        settled=True,
        n_samples=5,
    )
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *_a, **_kw: ok_session)
    ok_jsonl = tmp_path / "ok.jsonl"
    rc_ok = dyn_cli.main_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--poses",
            "0",
            "--report",
            str(tmp_path / "ok.csv"),
            "--jsonl-report",
            str(ok_jsonl),
        ]
    )
    assert rc_ok == 0
    ok_session.return_home.assert_called_once()
    first_record = json.loads(ok_jsonl.read_text(encoding="utf-8").splitlines()[0])
    phases = [entry["phase"] for entry in first_record["data"]["path_checks"]]
    assert phases == ["ingress", "return_home"]


def _make_stub_dynamics_session(monkeypatch, joint_states_side_effect) -> tuple[RealRobotSession, MagicMock]:
    clock = [0.0]
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.hardware.session.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.kinematics.tcp_offset.time.monotonic", lambda: clock[0])
    monkeypatch.setattr(
        "ufactory.kinematics.tcp_offset.time.sleep",
        lambda s: clock.__setitem__(0, clock[0] + float(s)),
    )
    arm = MagicMock()
    arm.connected = True
    arm.axis = 6
    arm.device_type = 6
    arm.error_code = 0
    arm.warn_code = 0
    arm.state = 2
    arm.mode = 0
    arm.version = "2.5.0"
    arm.sn = "XI130505L56A01"
    arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    arm.get_state.return_value = (0, 2)
    arm.get_err_warn_code.return_value = (0, [0, 0])
    arm.motion_enable.return_value = 0
    arm.set_mode.return_value = 0
    arm.set_state.return_value = 0
    arm.motor_enable_states = [1] * 6
    arm.motor_brake_states = [1] * 6
    arm.tcp_offset = [0.0] * 6
    arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    arm.gravity_direction = [0.0, 0.0, -1.0]
    arm.get_report_tau_or_i.return_value = (0, 0)
    arm.set_gravity_direction.return_value = 0
    arm.set_tcp_load.return_value = 0
    arm.set_report_tau_or_i.return_value = 0
    arm.set_servo_angle.return_value = 0
    arm.currents = [0.0] * 7
    arm.get_joints_torque.return_value = (0, np.ones(7).tolist())
    arm.get_forward_kinematics.return_value = (0, [300.0, 0.0, 200.0, 3.14, 0.0, 0.0])
    arm.get_joint_states.side_effect = joint_states_side_effect

    session = object.__new__(RealRobotSession)
    session.ip = "192.0.2.1"
    session.robot_key = "xarm6_1305"
    session.dof = 6
    session.home_qpos = np.zeros(6)
    session._motion_mode = 0
    session.arm = arm
    return session, arm


def test_dynamics_hardware_check_aborts_immediately_on_ingress_failure(monkeypatch, tmp_path: Path):
    import json

    from ufactory.dynamics.report import GenesisDynamicsSample

    dyn_cli = _patch_dynamics_offline_env(monkeypatch, tmp_path)
    fake_sample = GenesisDynamicsSample(
        q_actual=np.zeros(6, dtype=np.float64),
        qvel=np.zeros(6, dtype=np.float64),
        pd_hold_tau=np.ones(6, dtype=np.float64),
        actual_dof_force=np.ones(6, dtype=np.float64),
        mass_matrix=np.eye(6, dtype=np.float64),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
        armature=np.zeros(6, dtype=np.float64),
    )
    monkeypatch.setattr(dyn_cli, "compute_ee_z_table_from_sim", lambda *_a, **_kw: {"0": 200.0, "1": 300.0})
    monkeypatch.setattr(dyn_cli, "_run_genesis_samples", lambda *_a, **_kw: {"0": fake_sample, "1": fake_sample})

    session = MagicMock()
    session.arm.error_code = 0
    session.arm.tcp_offset = [0.0] * 6
    session.arm.version = "2.5.0"
    session.arm.sn = "XI130505L56A01"
    session.arm.get_robot_sn.return_value = (0, "XI130505L56A01")
    session.arm.tcp_load = [0.0, [0.0, 0.0, 0.0]]
    session.arm.gravity_direction = [0.0, 0.0, -1.0]
    session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *_a, **_kw: session)
    monkeypatch.setattr(dyn_cli, "_check_controller_tcp_offset_z", lambda *_a: [])
    checked_poses: list[np.ndarray] = []

    def _fail_ingress(**kw):
        checked_poses.append(np.asarray(kw["target_q"], dtype=np.float64))
        return ["waypoint 1/1 [direct]: EE z -10.00 mm < z_min 50.00 mm"]

    monkeypatch.setattr(dyn_cli, "_hardware_path_reasons_by_waypoint", _fail_ingress)
    jsonl_path = tmp_path / "ingress_abort.jsonl"

    rc = dyn_cli.main_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--poses",
            "0,1",
            "--report",
            str(tmp_path / "ingress_abort.csv"),
            "--jsonl-report",
            str(jsonl_path),
        ]
    )

    assert rc == 1
    assert len(checked_poses) == 1  # aborts on pose 0 without trying pose 1
    session.sample_at_hold.assert_not_called()
    session.return_home.assert_not_called()
    session.disconnect.assert_called_once()
    header = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])["data"]
    assert [(entry["phase"], entry["to_pose"], entry["passed"]) for entry in header["path_checks"]] == [
        ("ingress", "0", False)
    ]


@pytest.mark.parametrize("strategy", ["direct", "axis-sequential"])
@pytest.mark.parametrize("bad_kind", ["drift", "nan"])
def test_dynamics_hardware_check_blocks_secondary_read_faults_before_motion(
    monkeypatch, tmp_path: Path, strategy: str, bad_kind: str
):
    import json
    import math

    dyn_cli = _patch_dynamics_offline_env(monkeypatch, tmp_path)
    monkeypatch.setattr(dyn_cli, "check_genesis_path_z", lambda *_a, **_kw: [])
    secondary_q = [math.radians(1.5), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0] if bad_kind == "drift" else [float("nan")] * 7
    session, arm = _make_stub_dynamics_session(
        monkeypatch,
        [
            (0, ([0.0] * 7, [0.0] * 7, [1.0] * 7)),
            (0, (secondary_q, [0.0] * 7, [1.0] * 7)),
        ],
    )
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *_a, **_kw: session)
    jsonl_path = tmp_path / f"sec_{strategy}_{bad_kind}.jsonl"

    rc = dyn_cli.main_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--poses",
            "0",
            "--move-strategy",
            strategy,
            "--report",
            str(tmp_path / f"sec_{strategy}_{bad_kind}.csv"),
            "--jsonl-report",
            str(jsonl_path),
        ]
    )

    assert rc == 1
    arm.set_servo_angle.assert_not_called()
    arm.disconnect.assert_called_once()
    header = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])["data"]
    assert len(header["path_checks"]) == 1
    assert header["path_checks"][0]["phase"] == "ingress"
    assert header["path_checks"][0]["passed"] is False


def test_dynamics_hardware_check_blocks_return_home_secondary_drift_and_fails(monkeypatch, tmp_path: Path):
    import json
    import math

    dyn_cli = _patch_dynamics_offline_env(monkeypatch, tmp_path)
    monkeypatch.setattr(dyn_cli, "check_genesis_path_z", lambda *_a, **_kw: [])
    session, arm = _make_stub_dynamics_session(
        monkeypatch,
        [
            (0, ([0.0] * 7, [0.0] * 7, [1.0] * 7)),  # preflight q1 for pose 0
            (0, ([0.0] * 7, [0.0] * 7, [1.0] * 7)),  # move_to q2 for pose 0
            (0, ([0.0] * 7, [0.0] * 7, [1.0] * 7)),  # wait_until_settled
            (0, ([0.0] * 7, [0.0] * 7, [1.0] * 7)),  # collect_hold_samples
            (0, ([0.0] * 7, [0.0] * 7, [1.0] * 7)),  # return_home preflight q1
            (0, ([math.radians(1.5), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0] * 7, [1.0] * 7)),  # return_home q2 drift
        ],
    )
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *_a, **_kw: session)
    csv_path = tmp_path / "rh_drift.csv"
    jsonl_path = tmp_path / "rh_drift.jsonl"

    rc = dyn_cli.main_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--poses",
            "0",
            "--sample-duration",
            "0.0",
            "--report",
            str(csv_path),
            "--jsonl-report",
            str(jsonl_path),
        ]
    )

    assert rc == 1
    assert arm.set_servo_angle.call_count == 1  # pose 0 moved; return_home blocked
    assert csv_path.is_file() and len(read_report_records(csv_path)) == 1
    header = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])["data"]
    assert [(entry["phase"], entry["passed"]) for entry in header["path_checks"]] == [
        ("ingress", True),
        ("return_home", False),
    ]


def test_dynamics_hardware_check_blocks_nonfinite_first_read_at_ingress(monkeypatch, tmp_path: Path):
    import json

    dyn_cli = _patch_dynamics_offline_env(monkeypatch, tmp_path)
    session, arm = _make_stub_dynamics_session(
        monkeypatch,
        [(0, ([float("nan")] * 7, [0.0] * 7, [1.0] * 7))],
    )
    monkeypatch.setattr("ufactory.hardware.session.RealRobotSession", lambda *_a, **_kw: session)
    jsonl_path = tmp_path / "first_nan.jsonl"

    rc = dyn_cli.main_hardware_check(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--poses",
            "0",
            "--report",
            str(tmp_path / "first_nan.csv"),
            "--jsonl-report",
            str(jsonl_path),
        ]
    )

    assert rc == 1
    arm.set_servo_angle.assert_not_called()
    arm.disconnect.assert_called_once()
    header = json.loads(jsonl_path.read_text(encoding="utf-8").splitlines()[0])["data"]
    assert header["path_checks"][0]["phase"] == "ingress"
    assert header["path_checks"][0]["passed"] is False
    assert header["path_checks"][0]["start_q"] is None


def test_dynamics_path_helpers_fail_closed_on_nan_and_malformed_fk():
    from ufactory.cli.dynamics import _sdk_path_z_reasons
    from ufactory.dynamics.poses import check_joint_limit_path
    from ufactory.dynamics.probe import check_genesis_path_z

    fake_robot = MagicMock()
    nan_reasons = check_genesis_path_z(
        fake_robot,
        MagicMock(),
        MagicMock(),
        [0, 1, 2, 3, 4, 5],
        np.full(6, np.nan),
        np.zeros(6),
        z_min_mm=50.0,
    )
    assert nan_reasons
    fake_robot.set_dofs_position.assert_not_called()

    nan_z_reasons = check_genesis_path_z(
        fake_robot,
        MagicMock(),
        MagicMock(
            get_pos=MagicMock(
                return_value=MagicMock(
                    dim=lambda: 1, __getitem__=lambda _s, i: MagicMock(item=lambda i=i: float("nan") if i == 2 else 0.0)
                )
            )
        ),
        [0, 1, 2, 3, 4, 5],
        np.zeros(6),
        np.zeros(6),
        z_min_mm=50.0,
    )
    assert nan_z_reasons and "non-finite EE z" in nan_z_reasons[0]

    bad_sdk_session = MagicMock()
    bad_sdk_session.arm.get_forward_kinematics.return_value = ("bad",)
    assert _sdk_path_z_reasons(bad_sdk_session, np.zeros(6), np.zeros(6), 50.0)
    bad_sdk_session.arm.get_forward_kinematics.return_value = (0, [200.0, 0.0, float("nan"), 3.14, 0.0, 0.0])
    assert _sdk_path_z_reasons(bad_sdk_session, np.zeros(6), np.zeros(6), 50.0)
    assert check_joint_limit_path(np.full(6, np.nan), np.zeros(6), np.full(6, -3.0), np.full(6, 3.0))

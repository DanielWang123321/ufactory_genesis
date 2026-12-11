"""Unit tests for hold time-series analysis (synthetic samples, robot-agnostic)."""

from __future__ import annotations

import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from ufactory.cli import observe as observe_cli
from ufactory.hardware.observe import analyze_hold_timeseries
from ufactory.hardware.session import HoldTimeSeriesSample

# Synthetic J2 reference values, deliberately not taken from any robot profile.
PIN_G_J2_NM = -10.0
ABS_ERR_LIMIT_J2_NM = 8.0


def test_analyze_hold_timeseries_detects_decay():
    # Segment A mean is about 2.5 Nm above the t=0 torque. Start far enough
    # below pin_G that the mean still exceeds the absolute error limit.
    tau_start = PIN_G_J2_NM - (ABS_ERR_LIMIT_J2_NM + 4.0) - 2.5
    samples = []
    for i in range(601):
        t_s = i * 0.1
        decay = math.exp(-0.4 * t_s)
        tau_j2 = tau_start + 6.0 * (1.0 - decay)
        current_j2 = 2.0 * decay + 0.2
        tau = np.full(6, tau_j2, dtype=np.float64)
        current = np.full(6, current_j2, dtype=np.float64)
        samples.append(
            HoldTimeSeriesSample(
                t_s=t_s,
                q=np.zeros(6),
                qvel=np.zeros(6),
                tau=tau,
                current=current,
            )
        )

    summary = analyze_hold_timeseries(
        samples,
        joint=2,
        context="direct",
        pose="0",
        duration_s=60.0,
        poll_s=0.1,
        pin_g_j=PIN_G_J2_NM,
        abs_err_limit_j=ABS_ERR_LIMIT_J2_NM,
    )

    assert summary.segment_a.n > 0
    assert summary.segment_c.n > 0
    assert summary.segment_a.tau_mean < summary.segment_c.tau_mean
    assert summary.l1_fail_segment_a is True
    assert summary.tau_current_corr_all is not None
    assert summary.interpretation


def test_observe_hold_current_requires_confirm_real_before_connecting(monkeypatch, capsys):
    def _forbid(*_args, **_kwargs):
        pytest.fail("the controller must not be contacted")

    monkeypatch.setattr(observe_cli, "RealRobotSession", _forbid)
    with pytest.raises(SystemExit) as exc:
        observe_cli.main(["--robot", "xarm6", "--ip", "192.0.2.1"])
    assert exc.value.code == 2
    assert "pass --confirm-real" in capsys.readouterr().err


def test_observe_hold_current_tool_precheck_blocks_before_configuring(monkeypatch, capsys):
    monkeypatch.setattr(observe_cli, "prepare_robot_model_for_verification", lambda *_a, **_kw: ("robot.urdf", None))
    monkeypatch.setattr(observe_cli, "load_reference_backend", lambda *_a, **_kw: None)
    monkeypatch.setattr("ufactory.kinematics.tcp_offset.time.sleep", lambda _s: None)
    fake_session = MagicMock()
    fake_session.arm.error_code = 0
    fake_session.arm.tcp_offset = [0.0, 0.0, 172.0, 0.0, 0.0, 0.0]
    fake_session.arm.get_forward_kinematics.return_value = (0, [206.4, 3.9, -60.9, 3.14, 0.0, 0.0])
    monkeypatch.setattr(observe_cli, "RealRobotSession", lambda *_a, **_kw: fake_session)

    rc = observe_cli.main(["--robot", "xarm6", "--ip", "192.0.2.1", "--pose", "0", "--confirm-real"])
    out = capsys.readouterr().out

    assert rc == 1
    assert "failed EE z > 0 precheck" in out
    assert "-60.90 mm" in out
    fake_session.arm.get_forward_kinematics.assert_called()
    fake_session.configure_for_dynamics.assert_not_called()
    fake_session.return_home.assert_not_called()
    fake_session.disconnect.assert_called_once()


def test_observe_hold_current_disconnects_without_return_home_when_precheck_raises(monkeypatch):
    monkeypatch.setattr(observe_cli, "prepare_robot_model_for_verification", lambda *_a, **_kw: ("robot.urdf", None))
    monkeypatch.setattr(observe_cli, "load_reference_backend", lambda *_a, **_kw: None)
    fake_session = MagicMock()
    monkeypatch.setattr(observe_cli, "RealRobotSession", lambda *_a, **_kw: fake_session)
    monkeypatch.setattr(
        observe_cli,
        "controller_tool_z_issues",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    with pytest.raises(RuntimeError, match="boom"):
        observe_cli.main(["--robot", "xarm6", "--ip", "192.0.2.1", "--pose", "0", "--confirm-real"])

    fake_session.return_home.assert_not_called()
    fake_session.disconnect.assert_called_once()


def test_observe_hold_current_defaults_to_xarm6_uses_xarm_ip_and_joint_speed(monkeypatch, tmp_path):
    monkeypatch.setenv("XARM_IP", "192.0.2.88")
    monkeypatch.setattr(observe_cli, "prepare_robot_model_for_verification", lambda *_a, **_kw: ("robot.urdf", None))
    monkeypatch.setattr(observe_cli, "load_reference_backend", lambda *_a, **_kw: None)
    monkeypatch.setattr(observe_cli, "controller_tool_z_issues", lambda *_a, **_kw: [])
    monkeypatch.setattr(observe_cli, "get_robot_sn", lambda _arm: "XI130505L56A01")
    monkeypatch.setattr(observe_cli, "validate_kinematics_calibration_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(observe_cli, "log_kinematics_sn_status", lambda *_a, **_kw: None)

    recorded_sessions = []
    recorded_speeds = []
    sample = HoldTimeSeriesSample(t_s=0.1, q=np.zeros(6), qvel=np.zeros(6), tau=np.zeros(6), current=np.zeros(6))

    fake_session = MagicMock()
    monkeypatch.setattr(
        observe_cli,
        "RealRobotSession",
        lambda ip, **kw: recorded_sessions.append((ip, kw["robot_key"])) or fake_session,
    )
    monkeypatch.setattr(
        observe_cli,
        "run_hold_context",
        lambda *_a, **kw: recorded_speeds.append(kw["speed_rad_s"]) or [sample],
    )

    csv_out = tmp_path / "obs.csv"
    rc = observe_cli.main(
        [
            "--confirm-real",
            "--context",
            "direct",
            "--pose",
            "0",
            "--joint-speed-rad-s",
            "0.25",
            "--output",
            str(csv_out),
        ]
    )
    assert rc == 0
    assert recorded_sessions == [("192.0.2.88", "xarm6_1305")]
    assert recorded_speeds == [0.25, 0.25] or recorded_speeds == [0.25]
    assert csv_out.is_file()


def test_observe_hold_current_blocks_unsafe_ingress_and_skips_return_home_on_interrupt(monkeypatch, tmp_path):
    import json

    monkeypatch.setattr(observe_cli, "prepare_robot_model_for_verification", lambda *_a, **_kw: ("robot.urdf", None))
    monkeypatch.setattr(observe_cli, "load_reference_backend", lambda *_a, **_kw: None)
    monkeypatch.setattr(observe_cli, "controller_tool_z_issues", lambda *_a, **_kw: [])
    monkeypatch.setattr(observe_cli, "get_robot_sn", lambda _arm: "XI130505L56A01")
    monkeypatch.setattr(observe_cli, "validate_kinematics_calibration_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(observe_cli, "log_kinematics_sn_status", lambda *_a, **_kw: None)

    # 1. Unsafe ingress path -> 0 moves, 0 return_home calls, path_checks written to summary JSON.
    unsafe_session = MagicMock()
    unsafe_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    unsafe_session.arm.get_forward_kinematics.return_value = (0, [200.0, 0.0, 10.0, 3.14, 0.0, 0.0])
    monkeypatch.setattr(observe_cli, "RealRobotSession", lambda *_a, **_kw: unsafe_session)
    move_calls: list[object] = []
    monkeypatch.setattr(observe_cli, "run_hold_context", lambda *_a, **_kw: move_calls.append(_kw) or [])
    summary_json = tmp_path / "unsafe.summary.json"
    rc = observe_cli.main(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--context",
            "direct",
            "--pose",
            "0",
            "--output",
            str(tmp_path / "unsafe.csv"),
            "--summary-json",
            str(summary_json),
        ]
    )
    assert rc == 1
    assert move_calls == []
    unsafe_session.return_home.assert_not_called()
    unsafe_session.disconnect.assert_called_once()
    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["path_checks"][0]["phase"] == "ingress"
    assert payload["path_checks"][0]["passed"] is False

    # 2. KeyboardInterrupt during observation -> 0 return_home calls, 1 disconnect.
    interrupt_session = MagicMock()
    interrupt_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    interrupt_session.arm.get_forward_kinematics.return_value = (0, [200.0, 0.0, 200.0, 3.14, 0.0, 0.0])
    monkeypatch.setattr(observe_cli, "RealRobotSession", lambda *_a, **_kw: interrupt_session)
    monkeypatch.setattr(
        observe_cli,
        "run_hold_context",
        lambda *_a, **_kw: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    with pytest.raises(KeyboardInterrupt):
        observe_cli.main(
            [
                "--robot",
                "xarm6",
                "--ip",
                "192.0.2.1",
                "--confirm-real",
                "--context",
                "direct",
                "--pose",
                "0",
            ]
        )
    interrupt_session.return_home.assert_not_called()
    interrupt_session.disconnect.assert_called_once()

    # 3. Normal completion -> checked ingress and return_home recorded in summary JSON.
    ok_session = MagicMock()
    ok_session.get_joint_states.return_value = (np.zeros(6), np.zeros(6), np.zeros(6))
    ok_session.arm.get_forward_kinematics.return_value = (0, [200.0, 0.0, 200.0, 3.14, 0.0, 0.0])
    sample = HoldTimeSeriesSample(t_s=0.1, q=np.zeros(6), qvel=np.zeros(6), tau=np.ones(6), current=np.ones(6))
    monkeypatch.setattr(observe_cli, "RealRobotSession", lambda *_a, **_kw: ok_session)
    monkeypatch.setattr(observe_cli, "run_hold_context", lambda *_a, **_kw: [sample])
    ok_summary = tmp_path / "ok.summary.json"
    rc_ok = observe_cli.main(
        [
            "--robot",
            "xarm6",
            "--ip",
            "192.0.2.1",
            "--confirm-real",
            "--context",
            "direct",
            "--pose",
            "0",
            "--output",
            str(tmp_path / "ok.csv"),
            "--summary-json",
            str(ok_summary),
        ]
    )
    assert rc_ok == 0
    ok_session.return_home.assert_called_once()
    ok_payload = json.loads(ok_summary.read_text(encoding="utf-8"))
    assert ok_payload["passed"] is True
    assert [entry["phase"] for entry in ok_payload["path_checks"]] == ["ingress", "return_home"]

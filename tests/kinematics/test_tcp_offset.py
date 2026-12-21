"""Unit tests for flange ↔ TCP pose conversion via firmware tcp_offset."""

from __future__ import annotations

import math
import time
from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.kinematics.tcp_offset import (
    ensure_tcp_offset_reported,
    matrix_to_rpy,
    pose_flange_to_tcp,
    pose_tcp_to_flange,
    read_tcp_offset,
    rpy_matrix,
    tcp_offset_unreported_error,
)
from ufactory.kinematics.validation import angle_diff_deg


def test_tcp_z_200mm_shifts_down_when_flange_points_down():
    # roll=pi → tool +Z aligns with world -Z (Lite6 home flange orientation).
    flange = np.array([87.0, 0.0, 153.6, math.pi, 0.0, 0.0], dtype=np.float64)
    offset = np.array([0.0, 0.0, 200.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tcp = pose_flange_to_tcp(flange, offset)
    assert tcp[:3] == pytest.approx([87.0, 0.0, -46.4], abs=1e-6)
    assert max(angle_diff_deg(a, b) for a, b in zip(tcp[3:], flange[3:], strict=True)) < 1e-6


def test_pose_tcp_round_trip_restores_flange():
    flange = np.array([100.0, -20.0, 150.0, 0.3, -0.2, 0.4], dtype=np.float64)
    offset = np.array([10.0, -5.0, 200.0, 0.1, -0.05, 0.02], dtype=np.float64)
    tcp = pose_flange_to_tcp(flange, offset)
    restored = pose_tcp_to_flange(tcp, offset)
    assert restored[:3] == pytest.approx(flange[:3], abs=1e-9)
    assert max(angle_diff_deg(a, b) for a, b in zip(restored[3:], flange[3:], strict=True)) < 1e-9


def test_zero_tcp_offset_is_identity():
    flange = np.array([50.0, 25.0, 80.0, -0.5, 0.25, 1.0], dtype=np.float64)
    offset = np.zeros(6, dtype=np.float64)
    assert pose_flange_to_tcp(flange, offset) == pytest.approx(flange)
    assert pose_tcp_to_flange(flange, offset) == pytest.approx(flange)


def test_read_tcp_offset_returns_nonzero_once_report_arrives(monkeypatch):
    values = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 200.0, 0.0, 0.0, 0.0]]
    calls = {"i": 0}

    class _Arm:
        @property
        def tcp_offset(self):
            idx = min(calls["i"], len(values) - 1)
            calls["i"] += 1
            return list(values[idx])

    monkeypatch.setattr(time, "sleep", lambda _s: None)
    offset = read_tcp_offset(_Arm(), timeout_s=1.0, poll_s=0.01)
    assert offset == pytest.approx([0.0, 0.0, 200.0, 0.0, 0.0, 0.0])


def test_read_tcp_offset_accepts_persistent_zero(monkeypatch):
    arm = SimpleNamespace(tcp_offset=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", lambda s: clock.__setitem__(0, clock[0] + float(s)))
    offset = read_tcp_offset(arm, timeout_s=0.05, poll_s=0.01)
    assert offset == pytest.approx(np.zeros(6))


@pytest.mark.parametrize(("error_code", "unreported"), [(0, None), (1, 1), (2, 2), (17, 17), (18, None)])
def test_tcp_offset_unreported_error_matches_sdk_frozen_range_before_1_18_15(error_code: int, unreported: int | None):
    arm = SimpleNamespace(error_code=error_code)
    assert tcp_offset_unreported_error(arm, sdk_version="1.18.4") == unreported
    assert tcp_offset_unreported_error(arm, sdk_version="1.18.14") == unreported
    assert tcp_offset_unreported_error(arm, sdk_version="1.18.15") is None
    assert tcp_offset_unreported_error(arm, sdk_version="1.19.0") is None


def test_tcp_offset_unreported_error_parses_prerelease_sdk_versions():
    arm = SimpleNamespace(error_code=2)
    assert tcp_offset_unreported_error(arm, sdk_version="1.18.14rc1") == 2
    assert tcp_offset_unreported_error(arm, sdk_version="1.18.15rc1") is None


def test_read_tcp_offset_refuses_while_controller_error_freezes_report_on_old_sdk():
    # SDK < 1.18.15 keeps the initial integer zeros while error 1-17 is active (seen on .54/.55, error 2).
    arm = SimpleNamespace(error_code=2, tcp_offset=[0, 0, 0, 0, 0, 0])
    with pytest.raises(RuntimeError, match="error code 2"):
        read_tcp_offset(arm, timeout_s=0.05, poll_s=0.01, sdk_version="1.18.4")


def test_read_tcp_offset_catches_first_report_error_race_during_polling(monkeypatch):
    # Right after connect(), _error_code starts at 0 before _report_thread parses the first packet.
    arm = SimpleNamespace(error_code=0, tcp_offset=[0, 0, 0, 0, 0, 0])

    def _deliver_first_report(_dt: float) -> None:
        arm.error_code = 2

    monkeypatch.setattr(time, "sleep", _deliver_first_report)
    with pytest.raises(RuntimeError, match="error code 2"):
        read_tcp_offset(arm, timeout_s=0.05, poll_s=0.01, sdk_version="1.18.4")


def test_read_tcp_offset_catches_error_before_first_report_via_sync_rpc():
    arm = SimpleNamespace(
        error_code=0,
        tcp_offset=[0, 0, 0, 0, 0, 0],
        get_err_warn_code=lambda: (0, [2, 0]),
    )
    with pytest.raises(RuntimeError, match="error code 2"):
        read_tcp_offset(arm, timeout_s=0.05, poll_s=0.01, sdk_version="1.18.4")


def test_read_tcp_offset_allows_error_1_17_on_sdk_1_18_15_and_newer(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    arm = SimpleNamespace(error_code=2, tcp_offset=[0.0, 0.0, 139.0, 0.0, 0.0, 0.0])
    offset = read_tcp_offset(arm, timeout_s=0.05, poll_s=0.01, sdk_version="1.18.15")
    assert offset == pytest.approx([0.0, 0.0, 139.0, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("pitch", [math.pi / 2.0, -math.pi / 2.0])
def test_matrix_to_rpy_reconstructs_rotation_at_both_gimbal_lock_poles(pitch: float):
    r_in = rpy_matrix(0.7, pitch, 0.9)
    roll, pitch_out, yaw = matrix_to_rpy(r_in)
    assert yaw == pytest.approx(0.0, abs=1e-12)
    assert pitch_out == pytest.approx(pitch, abs=1e-12)
    r_out = rpy_matrix(roll, pitch_out, yaw)
    assert float(np.linalg.norm(r_out - r_in)) < 1e-12


@pytest.mark.parametrize("pitch", [math.pi / 2.0, -math.pi / 2.0])
def test_pose_tcp_round_trip_at_gimbal_lock(pitch: float):
    flange = np.array([120.0, -35.0, 210.0, 0.7, pitch, 0.0], dtype=np.float64)
    offset = np.array([0.0, 0.0, 150.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tcp = pose_flange_to_tcp(flange, offset)
    restored = pose_tcp_to_flange(tcp, offset)
    assert restored[:3] == pytest.approx(flange[:3], abs=1e-9)
    assert float(np.linalg.norm(rpy_matrix(*restored[3:]) - rpy_matrix(*flange[3:]))) < 1e-12


def test_ensure_tcp_offset_reported_is_nonblocking_and_guards_old_sdk(monkeypatch):
    def _forbid_sleep(_dt: float) -> None:
        raise AssertionError("ensure_tcp_offset_reported must not sleep")

    monkeypatch.setattr(time, "sleep", _forbid_sleep)

    ensure_tcp_offset_reported(SimpleNamespace(error_code=0), sdk_version="1.18.4")
    ensure_tcp_offset_reported(SimpleNamespace(error_code=18), sdk_version="1.18.4")
    ensure_tcp_offset_reported(SimpleNamespace(error_code=2), sdk_version="1.18.15")

    with pytest.raises(RuntimeError, match="error code 2"):
        ensure_tcp_offset_reported(SimpleNamespace(error_code=2), sdk_version="1.18.4")

    arm_rpc_error = SimpleNamespace(error_code=0, get_err_warn_code=lambda: (0, [2, 0]))
    with pytest.raises(RuntimeError, match="error code 2"):
        ensure_tcp_offset_reported(arm_rpc_error, sdk_version="1.18.4", sync_rpc=True)

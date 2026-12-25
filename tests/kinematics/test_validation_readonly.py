"""FK/IK hardware validation stays read-only, always disconnects, and never passes vacuously."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from ufactory.cli import kinematics as kinematics_cli
from ufactory.kinematics import validation

FLANGE_POSE = [300.0, 0.0, 200.0, 0.0, 0.0, 0.0]  # matches the stubbed Genesis FK below


class _FakeTensor:
    def __init__(self, data: np.ndarray) -> None:
        self._data = data

    def cpu(self) -> _FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._data


@pytest.fixture
def arm(monkeypatch):
    """Fake controller plus stubbed calibration lookup and Genesis model (xArm6, bare flange)."""
    fake = MagicMock()
    fake.get_forward_kinematics.return_value = (0, list(FLANGE_POSE))
    monkeypatch.setattr(validation, "_connect_sdk", lambda ip, key: fake)
    monkeypatch.setattr(validation, "get_robot_sn", lambda _arm: "XI130505L56A01")
    monkeypatch.setattr(validation, "resolve_kinematics_suffix", lambda **_kw: None)
    monkeypatch.setattr(validation, "validate_kinematics_calibration_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(validation, "log_kinematics_sn_status", lambda *_a, **_kw: None)
    monkeypatch.setattr(validation, "read_tcp_offset", lambda _arm: np.zeros(6))
    monkeypatch.setattr(validation, "prepare_robot_model_for_verification", lambda *_a, **_kw: ("robot.urdf", None))
    robot = SimpleNamespace(
        links=[SimpleNamespace(name="link6", idx_local=6)],
        joints=(),
        get_dofs_limit=lambda dofs_idx_local: (_FakeTensor(np.full((6,), -3.0)), _FakeTensor(np.full((6,), 3.0))),
    )
    monkeypatch.setattr(validation, "genesis_robot_session", lambda *_a, **_kw: nullcontext((None, robot)))
    monkeypatch.setattr(
        validation,
        "genesis_fk",
        lambda *_a, **_kw: (np.array([0.3, 0.0, 0.2]), np.array([1.0, 0.0, 0.0, 0.0])),
    )
    monkeypatch.setitem(sys.modules, "genesis", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    return fake


ARGV = ["--robot", "xarm6", "--ip", "192.0.2.1"]


def _assert_read_only_and_disconnected(arm: MagicMock) -> None:
    arm.motion_enable.assert_not_called()
    arm.set_mode.assert_not_called()
    arm.set_state.assert_not_called()
    arm.disconnect.assert_called_once()


def test_fk_validation_only_queries_the_controller(arm):
    assert kinematics_cli.main_fk(ARGV) == 0
    _assert_read_only_and_disconnected(arm)


def test_fk_validation_disconnects_when_controller_fk_fails(arm):
    arm.get_forward_kinematics.return_value = (1, [0.0] * 6)
    with pytest.raises(RuntimeError, match="SDK FK failed"):
        kinematics_cli.main_fk(ARGV)
    _assert_read_only_and_disconnected(arm)


def test_preparation_failure_disconnects(arm, monkeypatch):
    def reject(*_args, **_kwargs):
        raise ValueError("calibration belongs to another serial number")

    monkeypatch.setattr(validation, "validate_kinematics_calibration_request", reject)
    with pytest.raises(ValueError, match="another serial number"):
        kinematics_cli.main_fk(ARGV)
    _assert_read_only_and_disconnected(arm)


def test_ik_validation_fails_when_no_sample_is_evaluated(arm, capsys):
    arm.get_forward_kinematics.return_value = (1, [0.0] * 6)
    assert kinematics_cli.main_ik([*ARGV, "--samples", "3"]) == 1
    out = capsys.readouterr().out
    assert "evaluated=0 skipped=3 failed=0" in out
    assert "IK checks passed" not in out
    _assert_read_only_and_disconnected(arm)


def test_ik_validation_rejects_zero_samples(capsys):
    with pytest.raises(SystemExit) as exc:
        kinematics_cli.main_ik([*ARGV, "--samples", "0"])
    assert exc.value.code == 2
    assert "must be at least 1" in capsys.readouterr().err


def test_fk_uses_xarm_ip_env_and_forwards_visual(monkeypatch):
    captured = []
    monkeypatch.setenv("XARM_IP", "192.0.2.77")
    monkeypatch.setattr(validation, "run_fk_validation", lambda args: captured.append((args.ip, args.visual)) or 0)
    assert kinematics_cli.main_fk(["--visual"]) == 0
    assert captured == [("192.0.2.77", True)]

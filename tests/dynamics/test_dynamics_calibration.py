"""Unit tests for per-unit serial-bound dynamics calibration and Genesis injection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from ufactory.dynamics import (
    apply_arm_joint_dynamics,
    apply_dynamics_calibration,
    load_dynamics_calibration,
    resolve_arm_joint_dynamics,
)
from ufactory.robots.runtime import get_robot_runtime_profile


class _FakeRobot:
    def __init__(self) -> None:
        self.calls: dict[str, tuple[list[float], list[int]]] = {}

    def set_dofs_armature(self, values, dof_idx) -> None:
        self.calls["armature"] = (np.asarray(values, dtype=float).tolist(), list(dof_idx))

    def set_dofs_damping(self, values, dof_idx) -> None:
        self.calls["damping"] = (np.asarray(values, dtype=float).tolist(), list(dof_idx))

    def set_dofs_frictionloss(self, values, dof_idx) -> None:
        self.calls["frictionloss"] = (np.asarray(values, dtype=float).tolist(), list(dof_idx))


def _write_xarm7_calib(path: Path, *, sn: str = "XS130510D43A04", include_armature: bool = False) -> Path:
    joints = {}
    for idx in range(1, 8):
        entry = {"damping": float(idx) * 1.5, "frictionloss": float(idx) * 0.5}
        if include_armature:
            entry["armature"] = float(idx) * 0.1
        joints[f"joint{idx}"] = entry
    payload = {
        "schema_version": 1,
        "robot_key": "xarm7_1305",
        "serial_number": sn,
        "source": "unit_test",
        "temperatures_c_ref": [30.0, 31.0, 32.0, 33.0, 34.0, 35.0, 36.0],
        "joints": joints,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_load_and_apply_dynamics_calibration_orthogonal_to_profiles(tmp_path: Path) -> None:
    calib_path = _write_xarm7_calib(tmp_path / "xarm7_calib.yaml")
    calib = load_dynamics_calibration(calib_path, robot_key="xarm7", serial_number="XS130510D43A04")
    assert calib.robot_key == "xarm7_1305"
    assert calib.serial_number == "XS130510D43A04"
    assert len(calib.sha256) == 64

    runtime = get_robot_runtime_profile("xarm7")
    base_comp = runtime.arm.resolve_joint_dynamics("compensated")
    base_raw = runtime.arm.resolve_joint_dynamics("raw")
    assert base_comp is not None and base_raw is not None

    # Under compensated: damping overridden, armature stays nominal, frictionloss stays 0.0
    comp_applied = apply_dynamics_calibration(base_comp, calib, profile_name="compensated")
    assert comp_applied.armature == base_comp.armature
    assert comp_applied.damping == pytest.approx((1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5))
    assert comp_applied.frictionloss == (0.0,) * 7

    # Under raw: both damping and frictionloss are overridden
    raw_applied = apply_dynamics_calibration(base_raw, calib, profile_name="raw")
    assert raw_applied.armature == base_raw.armature
    assert raw_applied.damping == pytest.approx((1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5))
    assert raw_applied.frictionloss == pytest.approx((0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5))


def test_dynamics_calibration_rejects_mismatched_serial_and_robot(tmp_path: Path) -> None:
    calib_path = _write_xarm7_calib(tmp_path / "xarm7_calib.yaml", sn="XS130510D43A04")
    with pytest.raises(ValueError, match="serial_number mismatch"):
        load_dynamics_calibration(calib_path, robot_key="xarm7", serial_number="XS130502F56A0C")

    with pytest.raises(ValueError, match="robot_key mismatch"):
        load_dynamics_calibration(calib_path, robot_key="xarm6")

    loaded = load_dynamics_calibration(calib_path, robot_key="xarm7")
    loaded.validate_serial("XS130510D43A04")
    with pytest.raises(ValueError, match="serial_number mismatch"):
        loaded.validate_serial("XS130502F56A0C")


def test_dynamics_calibration_rejects_short_serial_and_bad_values(tmp_path: Path) -> None:
    short_sn = _write_xarm7_calib(tmp_path / "short.yaml", sn="D43A04")
    with pytest.raises(ValueError, match="complete hardware serial number"):
        load_dynamics_calibration(short_sn, robot_key="xarm7")

    bad_neg = tmp_path / "neg.yaml"
    data = yaml.safe_load(_write_xarm7_calib(tmp_path / "ok.yaml").read_text(encoding="utf-8"))
    data["joints"]["joint1"]["damping"] = -0.1
    bad_neg.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="non-negative"):
        load_dynamics_calibration(bad_neg, robot_key="xarm7")


def test_apply_arm_joint_dynamics_injects_all_three_arrays(tmp_path: Path) -> None:
    calib_path = _write_xarm7_calib(tmp_path / "xarm7_full.yaml", include_armature=True)
    calib = load_dynamics_calibration(calib_path, robot_key="xarm7")
    runtime = get_robot_runtime_profile("xarm7")
    fake = _FakeRobot()
    dof_idx = list(range(7))

    applied = apply_arm_joint_dynamics(fake, dof_idx, runtime, dynamics_profile="raw", dynamics_calibration=calib)
    assert applied is not None
    assert fake.calls["armature"][0] == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    assert fake.calls["damping"][0] == pytest.approx([1.5, 3.0, 4.5, 6.0, 7.5, 9.0, 10.5])
    assert fake.calls["frictionloss"][0] == pytest.approx([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])

    # zero_joint_frictionloss override forces frictionloss to zero even on raw
    name, vals = resolve_arm_joint_dynamics(
        runtime,
        dynamics_profile="raw",
        dynamics_calibration=calib,
        zero_joint_frictionloss=True,
    )
    assert name == "raw"
    assert vals is not None
    assert vals.frictionloss == (0.0,) * 7

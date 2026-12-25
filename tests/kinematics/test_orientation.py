"""Unit tests for SO(3) / quaternion / RPY orientation helpers, including gimbal lock."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ufactory.kinematics.orientation import (
    quat_wxyz_to_rpy,
    rpy_matrix,
    rpy_to_quat_wxyz,
    so3_log,
)


@pytest.mark.parametrize("roll_deg", [-135.0, -45.0, 0.0, 20.0, 75.0, 160.0])
@pytest.mark.parametrize("pitch_deg", [-90.0, -89.9999, -89.5, 0.0, 89.5, 89.9999, 90.0])
@pytest.mark.parametrize("yaw_deg", [-120.0, 0.0, 35.0, 90.0, 170.0])
def test_quat_wxyz_to_rpy_roundtrip_preserves_rotation_at_gimbal_lock(
    roll_deg: float, pitch_deg: float, yaw_deg: float
) -> None:
    r0, p0, y0 = map(math.radians, (roll_deg, pitch_deg, yaw_deg))
    q = rpy_to_quat_wxyz(r0, p0, y0)
    out = quat_wxyz_to_rpy(q)
    rot_in = rpy_matrix(r0, p0, y0)
    rot_out = rpy_matrix(*out)
    err_rad = float(np.linalg.norm(so3_log(rot_in.T @ rot_out)))
    assert err_rad < 1e-9, f"in=({roll_deg},{pitch_deg},{yaw_deg}), out={[math.degrees(v) for v in out]}"


def test_quat_wxyz_to_rpy_normalizes_unnormalized_quaternion() -> None:
    r0, p0, y0 = map(math.radians, (20.0, 90.0, 90.0))
    q = tuple(2.5 * c for c in rpy_to_quat_wxyz(r0, p0, y0))
    out = quat_wxyz_to_rpy(q)
    err_rad = float(np.linalg.norm(so3_log(rpy_matrix(r0, p0, y0).T @ rpy_matrix(*out))))
    assert err_rad < 1e-9

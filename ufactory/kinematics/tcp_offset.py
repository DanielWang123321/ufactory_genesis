"""SDK TCP offset helpers for flange ↔ tool-frame pose conversion.

xArm ``tcp_offset`` is ``[x, y, z, roll, pitch, yaw]`` with xyz in mm and rpy in
radians when the API is constructed with ``is_radian=True``. The offset is
expressed in the flange (tool) frame:

    T_tcp = T_flange @ T_offset
    T_flange = T_tcp @ inv(T_offset)
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from ufactory.kinematics.orientation import GRIPPER_DOWN_RPY_RAD
from ufactory.kinematics.orientation import matrix_to_rpy as matrix_to_rpy
from ufactory.kinematics.orientation import quat_xyzw_to_rotation as quat_xyzw_to_rotation
from ufactory.kinematics.orientation import rpy_matrix as rpy_matrix
from ufactory.types import FloatArray

_TCP_OFFSET_LEN = 6


def _as_pose6(values: Sequence[float] | FloatArray, *, name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size != _TCP_OFFSET_LEN:
        raise ValueError(f"{name} must have length {_TCP_OFFSET_LEN}, got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite")
    return arr.copy()


def pose_to_matrix(pose_mm_rpy: Sequence[float] | FloatArray) -> FloatArray:
    """Build a 4x4 transform from ``[x_mm, y_mm, z_mm, roll, pitch, yaw]``."""
    pose = _as_pose6(pose_mm_rpy, name="pose")
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rpy_matrix(float(pose[3]), float(pose[4]), float(pose[5]))
    matrix[:3, 3] = pose[:3]
    return matrix


def matrix_to_pose(matrix: FloatArray) -> FloatArray:
    """Convert a 4x4 transform to ``[x_mm, y_mm, z_mm, roll, pitch, yaw]``."""
    t = np.asarray(matrix, dtype=np.float64).reshape(4, 4)
    roll, pitch, yaw = matrix_to_rpy(t[:3, :3])
    return np.array([t[0, 3], t[1, 3], t[2, 3], roll, pitch, yaw], dtype=np.float64)


def pose_flange_to_tcp(
    pose_flange_mm_rpy: Sequence[float] | FloatArray,
    tcp_offset: Sequence[float] | FloatArray,
) -> FloatArray:
    """Apply firmware TCP offset: ``T_tcp = T_flange @ T_offset``."""
    offset = _as_pose6(tcp_offset, name="tcp_offset")
    return matrix_to_pose(pose_to_matrix(pose_flange_mm_rpy) @ pose_to_matrix(offset))


def flange_target_to_tcp_pose(
    target: Sequence[float] | FloatArray,
    tcp_offset: Sequence[float] | FloatArray,
    *,
    default_rpy_rad: Sequence[float] = GRIPPER_DOWN_RPY_RAD,
) -> list[float]:
    """Convert a flange target (``xyz``, ``xyz+rpy``, or ``xyz+quat_xyzw`` in meters) to controller TCP pose.

    Returns ``[x_mm, y_mm, z_mm, roll_rad, pitch_rad, yaw_rad]`` in the controller TCP frame.
    """
    arr = np.asarray(target, dtype=np.float64).reshape(-1)
    if arr.size not in (3, 6, 7):
        raise ValueError("Cartesian target must contain 3 (xyz), 6 (xyz+rpy), or 7 (xyz+quat_xyzw) values")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Cartesian target must contain only finite values")
    if arr.size == 3:
        rpy = tuple(float(v) for v in default_rpy_rad)
        if len(rpy) != 3 or not all(np.isfinite(rpy)):
            raise ValueError("default_rpy_rad must contain 3 finite values")
    elif arr.size == 6:
        rpy = (float(arr[3]), float(arr[4]), float(arr[5]))
    else:
        rpy = matrix_to_rpy(quat_xyzw_to_rotation(arr[3:7]))
    flange = [*(arr[:3] * 1000.0).tolist(), *rpy]
    return [float(v) for v in pose_flange_to_tcp(flange, tcp_offset)]


def pose_tcp_to_flange(
    pose_tcp_mm_rpy: Sequence[float] | FloatArray,
    tcp_offset: Sequence[float] | FloatArray,
) -> FloatArray:
    """Remove firmware TCP offset: ``T_flange = T_tcp @ inv(T_offset)``."""
    offset = _as_pose6(tcp_offset, name="tcp_offset")
    return matrix_to_pose(pose_to_matrix(pose_tcp_mm_rpy) @ np.linalg.inv(pose_to_matrix(offset)))


def read_tcp_offset(
    arm: Any,
    *,
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
) -> FloatArray:
    """Read ``arm.tcp_offset`` after waiting for the controller report to sync.

    Immediately after connect the SDK may report an all-zero offset before the
    real firmware value arrives. Non-zero values are returned as soon as they
    appear (with one confirmation poll). A persistent all-zero result after
    ``timeout_s`` is treated as a legitimate zero offset.
    """
    if timeout_s < 0.0:
        raise ValueError("timeout_s must be >= 0")
    if poll_s <= 0.0:
        raise ValueError("poll_s must be > 0")

    deadline = time.monotonic() + timeout_s
    last = np.zeros(_TCP_OFFSET_LEN, dtype=np.float64)
    while time.monotonic() < deadline:
        current = _as_pose6(arm.tcp_offset, name="arm.tcp_offset")
        last = current
        if float(np.linalg.norm(current[:3])) > 1e-6 or float(np.linalg.norm(current[3:])) > 1e-9:
            time.sleep(poll_s)
            return _as_pose6(arm.tcp_offset, name="arm.tcp_offset")
        time.sleep(poll_s)
    return last

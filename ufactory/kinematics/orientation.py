"""Shared end-effector orientation contracts and pure-NumPy SO(3) primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from ufactory.types import FloatArray

GRIPPER_DOWN_RPY_RAD: tuple[float, float, float] = (math.pi, 0.0, 0.0)
GRIPPER_DOWN_QUAT_XYZW: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


def wrap_angle_rad(angle: float) -> float:
    """Wrap an angle in radians into ``[-pi, pi)``."""
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def wrap_angle_deg(angle_deg: float) -> float:
    """Wrap an angle in degrees into ``[-180, 180)``."""
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def wrap_rpy_diff_rad(diff: Sequence[float] | np.ndarray) -> np.ndarray:
    """Wrap element-wise Euler angle differences (rad) into ``[-pi, pi)``."""
    arr = np.asarray(diff, dtype=np.float64)
    return (arr + math.pi) % (2.0 * math.pi) - math.pi


def rpy_matrix(roll: float, pitch: float, yaw: float) -> FloatArray:
    """Return ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`` (standard URDF fixed-axis XYZ RPY)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_rpy(rotation: npt.ArrayLike) -> tuple[float, float, float]:
    """Extract URDF ``(roll, pitch, yaw)`` radians from ``R = Rz @ Ry @ Rx``, exact at gimbal lock."""
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    cos_pitch = math.hypot(float(r[0, 0]), float(r[1, 0]))
    pitch = math.atan2(-float(r[2, 0]), cos_pitch)
    if cos_pitch > 1e-9:
        return math.atan2(float(r[2, 1]), float(r[2, 2])), pitch, math.atan2(float(r[1, 0]), float(r[0, 0]))
    return math.atan2(-float(r[1, 2]), float(r[1, 1])), pitch, 0.0


def axis_angle_matrix(axis: Sequence[float] | npt.NDArray[Any], angle: float) -> FloatArray:
    """Rotation matrix by ``angle`` (rad) about ``axis`` (Rodrigues)."""
    vec = np.asarray(axis, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-15:
        return np.eye(3, dtype=np.float64)
    x, y, z = (float(v) / norm for v in vec)
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.asarray(
        np.eye(3, dtype=np.float64) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew),
        dtype=np.float64,
    )


def rotation_to_quat_xyzw(rotation: npt.ArrayLike) -> FloatArray:
    """Convert a 3x3 proper rotation matrix to a unit quaternion ``[x, y, z, w]`` with ``w >= 0``."""
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(max(1e-16, 1.0 + trace)) * 2.0
        w = 0.25 * s
        x = float(r[2, 1] - r[1, 2]) / s
        y = float(r[0, 2] - r[2, 0]) / s
        z = float(r[1, 0] - r[0, 1]) / s
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = math.sqrt(max(1e-16, 1.0 + float(r[0, 0] - r[1, 1] - r[2, 2]))) * 2.0
        w = float(r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = float(r[0, 1] + r[1, 0]) / s
        z = float(r[0, 2] + r[2, 0]) / s
    elif r[1, 1] >= r[2, 2]:
        s = math.sqrt(max(1e-16, 1.0 + float(r[1, 1] - r[0, 0] - r[2, 2]))) * 2.0
        w = float(r[0, 2] - r[2, 0]) / s
        x = float(r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = float(r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(max(1e-16, 1.0 + float(r[2, 2] - r[0, 0] - r[1, 1]))) * 2.0
        w = float(r[1, 0] - r[0, 1]) / s
        x = float(r[0, 2] + r[2, 0]) / s
        y = float(r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-15:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    q /= norm
    if q[3] < 0.0:
        q = -q
    return q


def rotation_to_quat_wxyz(rotation: npt.ArrayLike) -> FloatArray:
    """Convert a 3x3 proper rotation matrix to a unit quaternion ``[w, x, y, z]`` with ``w >= 0``."""
    q = rotation_to_quat_xyzw(rotation)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _quat_components_to_rotation(w: float, x: float, y: float, z: float) -> FloatArray:
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _normalize_quat(quat: Sequence[float] | npt.NDArray[Any], label: str) -> FloatArray:
    q = np.asarray(quat, dtype=np.float64).reshape(-1)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"quaternion must contain 4 finite values {label}")
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("quaternion must have non-zero norm")
    return np.asarray(q / norm, dtype=np.float64)


def quat_xyzw_to_rotation(quat_xyzw: Sequence[float] | npt.NDArray[Any]) -> FloatArray:
    """Convert quaternion ``[x, y, z, w]`` to a 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in _normalize_quat(quat_xyzw, "[x, y, z, w]"))
    return _quat_components_to_rotation(w, x, y, z)


def quat_wxyz_to_rotation(quat_wxyz: Sequence[float] | npt.NDArray[Any]) -> FloatArray:
    """Convert quaternion ``[w, x, y, z]`` to a 3x3 rotation matrix."""
    w, x, y, z = (float(v) for v in _normalize_quat(quat_wxyz, "[w, x, y, z]"))
    return _quat_components_to_rotation(w, x, y, z)


def so3_log(rotation: npt.ArrayLike) -> FloatArray:
    """Robust SO(3) logarithm returning axis-angle rotation vector ``omega`` (rad), valid up to pi."""
    r = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(r)):
        raise ValueError("rotation matrix contains non-finite values")
    q = rotation_to_quat_xyzw(r)
    vec = q[:3]
    vec_norm = float(np.linalg.norm(vec))
    if vec_norm < 1e-12:
        return np.asarray(2.0 * vec, dtype=np.float64)
    angle = 2.0 * math.atan2(vec_norm, float(q[3]))
    return np.asarray((angle / vec_norm) * vec, dtype=np.float64)


def quat_wxyz_to_rpy(quat: Sequence[float] | npt.NDArray[Any]) -> tuple[float, float, float]:
    """Convert a WXYZ quaternion to URDF ``(roll, pitch, yaw)`` radians."""
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def rpy_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert URDF ``(roll, pitch, yaw)`` radians to a WXYZ quaternion tuple."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def quat_angle_rad(a: Sequence[float] | npt.NDArray[Any], b: Sequence[float] | npt.NDArray[Any]) -> float:
    """Geodesic rotation angle (rad) between two unit quaternions (order-invariant: xyzw or wxyz)."""
    qa_raw = np.asarray(a, dtype=np.float64).reshape(-1)
    qb_raw = np.asarray(b, dtype=np.float64).reshape(-1)
    if qa_raw.shape != (4,) or qb_raw.shape != (4,):
        raise ValueError("quaternions must be finite with nonzero norm")
    if not np.all(np.isfinite(qa_raw)) or not np.all(np.isfinite(qb_raw)):
        raise ValueError("quaternions must be finite with nonzero norm")
    norm_a = float(np.linalg.norm(qa_raw))
    norm_b = float(np.linalg.norm(qb_raw))
    if not (math.isfinite(norm_a) and norm_a >= 1e-12 and math.isfinite(norm_b) and norm_b >= 1e-12):
        raise ValueError("quaternions must be finite with nonzero norm")
    qa = qa_raw / norm_a
    qb = qb_raw / norm_b
    if float(qa @ qb) < 0.0:
        qb = -qb
    return 4.0 * math.atan2(float(np.linalg.norm(qa - qb)), float(np.linalg.norm(qa + qb)))


def quat_slerp(
    first: Sequence[float] | npt.NDArray[Any],
    second: Sequence[float] | npt.NDArray[Any],
    progress: float,
) -> FloatArray:
    """Interpolate the shortest quaternion arc (works for both xyzw and wxyz)."""
    a = _normalize_quat(first, "first")
    b = _normalize_quat(second, "second")
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b, dot = -b, -dot
    u = float(np.clip(progress, 0.0, 1.0))
    if dot > 0.9995:
        q = (1.0 - u) * a + u * b
    else:
        angle = math.acos(float(np.clip(dot, -1.0, 1.0)))
        q = (math.sin((1.0 - u) * angle) * a + math.sin(u * angle) * b) / math.sin(angle)
    return np.asarray(q / np.linalg.norm(q), dtype=np.float64)


__all__ = [
    "GRIPPER_DOWN_QUAT_XYZW",
    "GRIPPER_DOWN_RPY_RAD",
    "axis_angle_matrix",
    "matrix_to_rpy",
    "quat_angle_rad",
    "quat_slerp",
    "quat_wxyz_to_rotation",
    "quat_wxyz_to_rpy",
    "quat_xyzw_to_rotation",
    "rotation_to_quat_wxyz",
    "rotation_to_quat_xyzw",
    "rpy_matrix",
    "rpy_to_quat_wxyz",
    "so3_log",
    "wrap_angle_deg",
    "wrap_angle_rad",
    "wrap_rpy_diff_rad",
]

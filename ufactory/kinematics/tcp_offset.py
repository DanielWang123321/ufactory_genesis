"""SDK TCP offset helpers for flange ↔ tool-frame pose conversion.

xArm ``tcp_offset`` is ``[x, y, z, roll, pitch, yaw]`` with xyz in mm and rpy in
radians when the API is constructed with ``is_radian=True``. The offset is
expressed in the flange (tool) frame:

    T_tcp = T_flange @ T_offset
    T_flange = T_tcp @ inv(T_offset)
"""

from __future__ import annotations

import re
import sys
import time
from collections.abc import Sequence
from importlib import metadata
from typing import Any

import numpy as np

from ufactory.kinematics.orientation import GRIPPER_DOWN_RPY_RAD
from ufactory.kinematics.orientation import matrix_to_rpy as matrix_to_rpy
from ufactory.kinematics.orientation import quat_xyzw_to_rotation as quat_xyzw_to_rotation
from ufactory.kinematics.orientation import rpy_matrix as rpy_matrix
from ufactory.types import FloatArray

_TCP_OFFSET_LEN = 6

# xArm SDK < 1.18.15 report handlers (``xarm/x3/base.py``) stop updating ``tcp_offset`` while the
# controller error code is 1-17: ``arm.tcp_offset`` keeps its initial all-zero list when the error
# predates the connection. Fixed upstream in xarm-python-sdk 1.18.15 (commit 68279fb).
_SDK_UNREPORTED_ERROR_CODES = range(1, 18)
_SDK_FIXED_TCP_OFFSET_VERSION = (1, 18, 15)


def _parse_sdk_version(version_str: str | None) -> tuple[int, int, int] | None:
    if not version_str:
        return None
    parts: list[int] = []
    for token in str(version_str).strip().lstrip("vV").split(".")[:3]:
        match = re.match(r"(\d+)", token)
        if not match:
            return None
        parts.append(int(match.group(1)))
    while len(parts) < 3:
        parts.append(0)
    return (parts[0], parts[1], parts[2])


def _installed_xarm_sdk_version() -> str | None:
    mod = sys.modules.get("xarm")
    if mod is not None:
        ver = getattr(mod, "__version__", None)
        if isinstance(ver, str) and ver:
            return ver
    try:
        return metadata.version("xarm-python-sdk")
    except metadata.PackageNotFoundError:
        return None


def _sync_controller_error_once(arm: object) -> int | None:
    """Query ``get_err_warn_code()`` once when available so connect-time report races cannot hide error 1-17."""
    getter = getattr(arm, "get_err_warn_code", None)
    if not callable(getter):
        return None
    try:
        result = getter()
    except Exception:
        return None
    if (
        isinstance(result, (tuple, list))
        and len(result) == 2
        and isinstance(result[0], int)
        and not isinstance(result[0], bool)
        and result[0] == 0
        and isinstance(result[1], (tuple, list))
        and len(result[1]) >= 1
        and isinstance(result[1][0], int)
        and not isinstance(result[1][0], bool)
    ):
        return int(result[1][0])
    return None


def tcp_offset_unreported_error(arm: object, *, sdk_version: str | None = None) -> int | None:
    """Return the controller error code when ``xarm-python-sdk < 1.18.15`` freezes ``tcp_offset``, else ``None``."""
    resolved = sdk_version if sdk_version is not None else _installed_xarm_sdk_version()
    parsed = _parse_sdk_version(resolved)
    if parsed is not None and parsed >= _SDK_FIXED_TCP_OFFSET_VERSION:
        return None
    code = int(getattr(arm, "error_code", 0) or 0)
    return code if code in _SDK_UNREPORTED_ERROR_CODES else None


def _raise_if_tcp_offset_unreported(arm: object, *, sdk_version: str | None = None, sync_rpc: bool = False) -> None:
    resolved = sdk_version if sdk_version is not None else _installed_xarm_sdk_version()
    parsed = _parse_sdk_version(resolved)
    if parsed is not None and parsed >= _SDK_FIXED_TCP_OFFSET_VERSION:
        return
    code = tcp_offset_unreported_error(arm, sdk_version=resolved)
    if code is None and sync_rpc:
        rpc_code = _sync_controller_error_once(arm)
        if rpc_code in _SDK_UNREPORTED_ERROR_CODES:
            code = rpc_code
        else:
            code = tcp_offset_unreported_error(arm, sdk_version=resolved)
    if code is not None:
        raise RuntimeError(
            f"controller error code {code}: xarm-python-sdk < 1.18.15 does not report tcp_offset while error 1-17 "
            "is active; clear the error in UFACTORY Studio or upgrade xarm-python-sdk >= 1.18.15, then retry"
        )


def ensure_tcp_offset_reported(
    arm: object,
    *,
    sdk_version: str | None = None,
    sync_rpc: bool = True,
) -> None:
    """Non-blocking guard raising ``RuntimeError`` when ``xarm-python-sdk < 1.18.15`` freezes ``tcp_offset``."""
    _raise_if_tcp_offset_unreported(arm, sdk_version=sdk_version, sync_rpc=sync_rpc)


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
    sdk_version: str | None = None,
) -> FloatArray:
    """Read ``arm.tcp_offset`` after waiting for the controller report to sync.

    Immediately after connect the SDK may report an all-zero offset before the
    real firmware value arrives. Non-zero values are returned as soon as they
    appear (with one confirmation poll). A persistent all-zero result after
    ``timeout_s`` is treated as a legitimate zero offset. On ``xarm-python-sdk < 1.18.15``,
    raises ``RuntimeError`` while a controller error 1-17 freezes the SDK report
    (checked via synchronous RPC on entry and on every poll tick).
    """
    if timeout_s < 0.0:
        raise ValueError("timeout_s must be >= 0")
    if poll_s <= 0.0:
        raise ValueError("poll_s must be > 0")
    _raise_if_tcp_offset_unreported(arm, sdk_version=sdk_version, sync_rpc=True)

    deadline = time.monotonic() + timeout_s
    last = np.zeros(_TCP_OFFSET_LEN, dtype=np.float64)
    while time.monotonic() < deadline:
        _raise_if_tcp_offset_unreported(arm, sdk_version=sdk_version)
        current = _as_pose6(arm.tcp_offset, name="arm.tcp_offset")
        last = current
        if float(np.linalg.norm(current[:3])) > 1e-6 or float(np.linalg.norm(current[3:])) > 1e-9:
            time.sleep(poll_s)
            _raise_if_tcp_offset_unreported(arm, sdk_version=sdk_version)
            return _as_pose6(arm.tcp_offset, name="arm.tcp_offset")
        time.sleep(poll_s)
    _raise_if_tcp_offset_unreported(arm, sdk_version=sdk_version)
    return last

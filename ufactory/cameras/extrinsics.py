"""Camera frame conversions, pure-XML URDF optical chain traversal, and calibration YAML I/O.

Self-contained (no ``ufactory.kinematics``, Pinocchio, MuJoCo, or Genesis imports) so ``ufactory.cameras``
stays a clean rank-3 CPU module.
"""

from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from ufactory.cameras.intrinsics import CameraIntrinsics
from ufactory.cameras.specs import get_camera_optical_spec, get_stream_spec, resolve_camera_name, resolve_stream_name

FloatArray = NDArray[np.float64]

# OpenCV optical (+X right, +Y down, +Z forward) -> OpenGL / Genesis Camera (+X right, +Y up, -Z forward).
T_CV_TO_GL: FloatArray = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float64)

# OpenCV optical (+X right, +Y down, +Z forward) -> Robotics / Genesis DepthCameraPattern (+X fwd, +Y left, +Z up).
# Columns are robotics basis axes expressed in OpenCV coordinates: X_rob=+Z_cv, Y_rob=-X_cv, Z_rob=-Y_cv.
T_CV_TO_ROBOTICS: FloatArray = np.array(
    [
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> FloatArray:
    """Standard URDF fixed-axis XYZ (roll, pitch, yaw) rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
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


def matrix_to_rpy(rot: NDArray[Any]) -> tuple[float, float, float]:
    """Extract URDF fixed-axis XYZ ``(roll, pitch, yaw)`` radians from a 3x3 rotation matrix."""
    r = np.asarray(rot, dtype=np.float64)
    sy = -float(r[2, 0])
    sy = max(-1.0, min(1.0, sy))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(float(r[2, 1]), float(r[2, 2]))
        yaw = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        roll = math.atan2(-float(r[1, 2]), float(r[1, 1]))
        yaw = 0.0
    return (roll, pitch, yaw)


def validate_se3(mat: NDArray[Any], *, label: str = "transform", tol: float = 1e-3) -> FloatArray:
    """Validate and copy a finite 4x4 SE(3) homogeneous transform matrix."""
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"{label} must have shape (4, 4), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains non-finite values")
    if not np.allclose(arr[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{label} bottom row must be [0, 0, 0, 1], got {arr[3, :].tolist()}")
    rot = arr[:3, :3]
    ortho_err = float(np.max(np.abs(rot.T @ rot - np.eye(3))))
    det = float(np.linalg.det(rot))
    if ortho_err > tol or abs(det - 1.0) > tol:
        raise ValueError(f"{label} rotation is not orthonormal SO(3): ortho_err={ortho_err:.3e}, det={det:.6f}")
    return arr.copy()


def _parse_triplet(raw: str | None, default: tuple[float, float, float]) -> tuple[float, float, float]:
    if not raw:
        return default
    parts = raw.strip().split()
    if len(parts) != 3:
        raise ValueError(f"Expected 3 numbers in URDF origin attribute, got {raw!r}")
    return (float(parts[0]), float(parts[1]), float(parts[2]))


def _joint_origin_matrix(joint: ET.Element) -> FloatArray:
    origin = joint.find("origin")
    xyz = _parse_triplet(origin.get("xyz") if origin is not None else None, (0.0, 0.0, 0.0))
    rpy = _parse_triplet(origin.get("rpy") if origin is not None else None, (0.0, 0.0, 0.0))
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rpy_to_matrix(*rpy)
    t[:3, 3] = xyz
    return t


def compute_link_to_frame_transform(urdf_path: str | Path, parent_link: str, child_frame: str) -> FloatArray:
    """Compute exact 4x4 SE(3) ``T_parent_child`` along fixed joints in a URDF using stdlib XML only."""
    path = Path(urdf_path).resolve()
    root = ET.parse(path).getroot()
    links = {el.get("name") for el in root.findall("link") if el.get("name")}
    if parent_link not in links:
        raise KeyError(f"Link {parent_link!r} not found in {path}")
    if child_frame not in links:
        raise KeyError(f"Frame {child_frame!r} not found in {path}")
    if parent_link == child_frame:
        return np.eye(4, dtype=np.float64)

    # Build undirected adjacency so upward or downward fixed traversals both work.
    adj: dict[str, list[tuple[str, str, FloatArray]]] = {}
    for joint in root.findall("joint"):
        p_el = joint.find("parent")
        c_el = joint.find("child")
        if p_el is None or c_el is None:
            continue
        p_name = p_el.get("link") or ""
        c_name = c_el.get("link") or ""
        jtype = (joint.get("type") or "").strip().lower()
        t_pc = _joint_origin_matrix(joint)
        adj.setdefault(p_name, []).append((c_name, jtype, t_pc))
        adj.setdefault(c_name, []).append((p_name, jtype, np.linalg.inv(t_pc)))

    stack: list[tuple[str, FloatArray, frozenset[str]]] = [
        (parent_link, np.eye(4, dtype=np.float64), frozenset({parent_link}))
    ]
    while stack:
        cur, t_acc, visited = stack.pop()
        for nxt, jtype, t_step in adj.get(cur, ()):
            if nxt in visited:
                continue
            if nxt == child_frame:
                if jtype != "fixed":
                    raise ValueError(
                        f"Path from {parent_link!r} to {child_frame!r} crosses non-fixed joint ({jtype!r}) in {path}"
                    )
                return np.asarray(t_acc @ t_step, dtype=np.float64)
            if jtype == "fixed":
                stack.append((nxt, t_acc @ t_step, visited | {nxt}))
    raise ValueError(f"No fixed-joint path from {parent_link!r} to {child_frame!r} in {path}")


def compute_flange_to_optical_cv(
    urdf_path: str | Path,
    flange_link: str,
    camera: str,
    *,
    stream: str | None = None,
) -> FloatArray:
    """Return 4x4 SE(3) ``T_flange_optical_cv`` for ``camera``'s requested stream (default primary)."""
    stream_spec = get_stream_spec(camera, stream)
    return compute_link_to_frame_transform(urdf_path, flange_link, stream_spec.urdf_frame)


def cv_to_genesis_camera_offset(t_flange_optical_cv: NDArray[Any]) -> FloatArray:
    """Convert an OpenCV optical offset transform to Genesis ``Camera.attach`` OpenGL ``offset_T``."""
    return validate_se3(t_flange_optical_cv, label="t_flange_optical_cv") @ T_CV_TO_GL


def cv_to_genesis_depth_sensor_offset(t_flange_optical_cv: NDArray[Any]) -> FloatArray:
    """Convert an OpenCV optical offset transform to Genesis ``DepthCamera`` robotics-frame offset."""
    return validate_se3(t_flange_optical_cv, label="t_flange_optical_cv") @ T_CV_TO_ROBOTICS


def _infer_camera_model(raw_name: str) -> str:
    lower = raw_name.lower()
    if "d435" in lower:
        return "d435"
    if "d405" in lower:
        return "d405"
    if "305" in lower or "gemini" in lower:
        return "gemini_305"
    if "zed" in lower and "nano" in lower:
        return "zed_x_nano"
    return resolve_camera_name(raw_name)


@dataclass(frozen=True)
class CameraCalibration:
    """Validated per-unit camera intrinsics, inter-sensor extrinsics, and optional hand-eye transform."""

    schema_version: int
    camera_model: str
    camera_sn: str
    robot_key: str | None = None
    robot_sn: str | None = None
    mount: str = "camera_stand"
    reference_stream: str = "color"
    intrinsics_by_stream: dict[str, CameraIntrinsics] = field(default_factory=dict)
    sensor_extrinsics: dict[str, FloatArray] = field(default_factory=dict)
    t_flange_optical_cv: FloatArray | None = None
    depth_scale_m: float = 0.001
    source_path: Path | None = None
    sha256: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def stream_intrinsics(self, stream: str | None = None) -> CameraIntrinsics | None:
        key = resolve_stream_name(self.camera_model, stream or self.reference_stream)
        if key in self.intrinsics_by_stream:
            return self.intrinsics_by_stream[key]
        # Fall back to exact alias match if stored under raw key.
        if stream is not None and stream in self.intrinsics_by_stream:
            return self.intrinsics_by_stream[stream]
        return None


def _parse_camera_tool_calibration(data: dict[str, Any], path: Path, digest: str) -> CameraCalibration:
    cam_cfg = data.get("camera") or {}
    ext_cfg = data.get("extrinsics") or {}
    cam_model = _infer_camera_model(str(cam_cfg.get("name", "")))
    spec = get_camera_optical_spec(cam_model)
    serial = str(cam_cfg.get("serial", "")).strip()
    raw_frame = str(cam_cfg.get("camera_frame", "")).strip().lower()
    if "depth" in raw_frame and "color" not in raw_frame:
        ref_stream = resolve_stream_name(cam_model, "depth")
    elif "right" in raw_frame:
        ref_stream = resolve_stream_name(cam_model, "right")
    else:
        ref_stream = spec.default_rgb_stream

    intr = CameraIntrinsics.from_dict(cam_cfg)
    t_fc: FloatArray | None = None
    if "X_flange_cam" in ext_cfg and ext_cfg["X_flange_cam"] is not None:
        t_fc = validate_se3(ext_cfg["X_flange_cam"], label="extrinsics.X_flange_cam")

    robot_model = data.get("robot_model") or data.get("robot_profile")
    depth_scale = float(cam_cfg.get("sdk_depth_unit_m", 0.001)) * float(cam_cfg.get("depth_scale_correction", 1.0))
    return CameraCalibration(
        schema_version=1,
        camera_model=cam_model,
        camera_sn=serial,
        robot_key=str(robot_model) if robot_model else None,
        robot_sn=None,
        mount="camera_stand",
        reference_stream=ref_stream,
        intrinsics_by_stream={ref_stream: intr},
        sensor_extrinsics={},
        t_flange_optical_cv=t_fc,
        depth_scale_m=depth_scale,
        source_path=path,
        sha256=digest,
        metrics=dict(data.get("metrics") or {}),
    )


def _parse_schema_v1_calibration(data: dict[str, Any], path: Path, digest: str) -> CameraCalibration:
    if data.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported schema_version {data.get('schema_version')!r}")
    cam_model = resolve_camera_name(str(data["camera_model"]))
    cam_sn = str(data.get("camera_sn", "")).strip()
    if not cam_sn:
        raise ValueError(f"{path}: camera_sn must be non-empty")
    ref_stream = resolve_stream_name(cam_model, str(data.get("reference_stream", "")) or None)
    streams: dict[str, CameraIntrinsics] = {}
    for key, raw_intr in (data.get("streams") or {}).items():
        if isinstance(raw_intr, dict):
            streams[str(key)] = CameraIntrinsics.from_dict(raw_intr)
    sensor_ext: dict[str, FloatArray] = {}
    for key, raw_mat in (data.get("sensor_extrinsics") or {}).items():
        sensor_ext[str(key)] = validate_se3(raw_mat, label=f"sensor_extrinsics.{key}")
    t_fc: FloatArray | None = None
    hand_eye = data.get("hand_eye") or {}
    if isinstance(hand_eye, dict) and hand_eye.get("T_flange_optical_cv") is not None:
        t_fc = validate_se3(hand_eye["T_flange_optical_cv"], label="hand_eye.T_flange_optical_cv")
    return CameraCalibration(
        schema_version=1,
        camera_model=cam_model,
        camera_sn=cam_sn,
        robot_key=str(data["robot_key"]) if data.get("robot_key") else None,
        robot_sn=str(data["robot_sn"]) if data.get("robot_sn") else None,
        mount=str(data.get("mount", "camera_stand")),
        reference_stream=ref_stream,
        intrinsics_by_stream=streams,
        sensor_extrinsics=sensor_ext,
        t_flange_optical_cv=t_fc,
        depth_scale_m=float(data.get("depth_scale_m", 0.001)),
        source_path=path,
        sha256=digest,
        metrics=dict(data.get("metrics") or {}),
    )


def load_camera_calibration(
    path: str | Path,
    *,
    expected_camera: str | None = None,
    expected_serial: str | None = None,
    expected_robot_sn: str | None = None,
    require_robot_sn: bool = False,
) -> CameraCalibration:
    """Load a schema-v1 camera calibration YAML or a ``camera_tool`` ``eye_in_hand*.yaml``."""
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Camera calibration YAML not found: {resolved}")
    raw_bytes = resolved.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    data = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{resolved}: expected YAML mapping")

    if "schema_version" in data:
        calib = _parse_schema_v1_calibration(data, resolved, digest)
    elif data.get("calibration_mode") == "eye_in_hand" and "extrinsics" in data:
        calib = _parse_camera_tool_calibration(data, resolved, digest)
    else:
        raise ValueError(f"{resolved}: unrecognized camera calibration YAML format")

    if expected_camera is not None and calib.camera_model != resolve_camera_name(expected_camera):
        raise ValueError(f"{resolved}: camera_model {calib.camera_model!r} does not match expected {expected_camera!r}")
    if expected_serial is not None and calib.camera_sn != str(expected_serial).strip():
        raise ValueError(f"{resolved}: camera serial {calib.camera_sn!r} does not match expected {expected_serial!r}")
    if require_robot_sn and not calib.robot_sn:
        raise ValueError(f"{resolved}: missing required robot_sn")
    if expected_robot_sn is not None and calib.robot_sn and calib.robot_sn != str(expected_robot_sn).strip():
        raise ValueError(f"{resolved}: robot SN {calib.robot_sn!r} does not match expected {expected_robot_sn!r}")
    return calib


def save_camera_calibration(path: str | Path, calib: CameraCalibration) -> Path:
    """Save a :class:`CameraCalibration` in canonical schema-v1 YAML format."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "camera_model": calib.camera_model,
        "camera_sn": calib.camera_sn,
        "robot_key": calib.robot_key,
        "robot_sn": calib.robot_sn,
        "mount": calib.mount,
        "reference_stream": calib.reference_stream,
        "depth_scale_m": float(calib.depth_scale_m),
        "streams": {k: v.to_dict() for k, v in sorted(calib.intrinsics_by_stream.items())},
        "sensor_extrinsics": {k: v.tolist() for k, v in sorted(calib.sensor_extrinsics.items())},
        "hand_eye": (
            {"T_flange_optical_cv": calib.t_flange_optical_cv.tolist()}
            if calib.t_flange_optical_cv is not None
            else None
        ),
        "metrics": calib.metrics,
    }
    target.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def resolve_stream_extrinsic(
    calib: CameraCalibration,
    target_stream: str,
    nominal_t_flange_by_stream: dict[str, FloatArray],
) -> FloatArray:
    """Resolve calibrated ``T_flange_optical_cv`` for ``target_stream``.

    Uses ``calib.t_flange_optical_cv`` directly when ``target_stream`` matches ``reference_stream``.
    Otherwise chains factory inter-sensor extrinsics if available, falling back to nominal CAD deltas.

    Convention: ``sensor_extrinsics["{src}_to_{dst}"]`` encodes the point-transform matrix
    ``P_dst = T_{src_to_dst} @ P_src`` (matching ``librealsense`` ``src.get_extrinsics_to(dst)``
    and :attr:`RealCameraFrame.depth_to_color_T`).
    """
    ref_key = resolve_stream_name(calib.camera_model, calib.reference_stream)
    tgt_key = resolve_stream_name(calib.camera_model, target_stream)
    if calib.t_flange_optical_cv is None:
        return nominal_t_flange_by_stream[tgt_key].copy()
    if tgt_key == ref_key:
        return calib.t_flange_optical_cv.copy()
    tgt_to_ref_key = f"{tgt_key}_to_{ref_key}"
    ref_to_tgt_key = f"{ref_key}_to_{tgt_key}"
    if tgt_to_ref_key in calib.sensor_extrinsics:
        return np.asarray(calib.t_flange_optical_cv @ calib.sensor_extrinsics[tgt_to_ref_key], dtype=np.float64)
    if ref_to_tgt_key in calib.sensor_extrinsics:
        return np.asarray(
            calib.t_flange_optical_cv @ np.linalg.inv(calib.sensor_extrinsics[ref_to_tgt_key]),
            dtype=np.float64,
        )
    # Fall back to nominal CAD relative offset between reference and target sensors.
    t_ref_tgt = np.linalg.inv(nominal_t_flange_by_stream[ref_key]) @ nominal_t_flange_by_stream[tgt_key]
    return np.asarray(calib.t_flange_optical_cv @ t_ref_tgt, dtype=np.float64)

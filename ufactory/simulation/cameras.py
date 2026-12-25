"""Genesis simulation wrist-camera mounting helpers aligned with ``ufactory.cameras``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ufactory.cameras.extrinsics import (
    CameraCalibration,
    compute_flange_to_optical_cv,
    cv_to_genesis_camera_offset,
    cv_to_genesis_depth_sensor_offset,
    matrix_to_rpy,
    resolve_stream_extrinsic,
)
from ufactory.cameras.intrinsics import (
    CameraIntrinsics,
    canonical_genesis_intrinsics,
    genesis_vfov_from_intrinsics,
    nominal_intrinsics_for,
    stereo_valid_depth_mask,
)
from ufactory.cameras.specs import (
    CameraOpticalSpec,
    get_camera_optical_spec,
    get_stream_spec,
    resolve_stream_name,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class WristCameraMount:
    """Resolved wrist-camera optical parameters and attach transforms relative to ``attached_link``."""

    camera: str
    stream: str
    frame_name: str
    attached_link: str
    res: tuple[int, int]
    fov_v_deg: float
    intrinsics: CameraIntrinsics
    offset_T_cv: FloatArray
    offset_T_gl: FloatArray
    offset_T_robotics: FloatArray
    near: float
    far: float


def resolve_wrist_camera_mount(
    urdf_path: str | Path,
    camera: str,
    *,
    flange_link: str = "link6",
    stream: str | None = None,
    res: tuple[int, int] | None = None,
    calibration: CameraCalibration | None = None,
    use_canonical_intrinsics: bool = True,
    near: float = 0.01,
    far: float | None = None,
) -> WristCameraMount:
    """Resolve nominal or calibrated wrist-camera intrinsics and Genesis attach transforms.

    The nominal chain is parsed directly from ``urdf_path`` so stacked accessories such as
    ``ft_sensor_ai1500 + camera_stand`` are handled automatically even when Genesis merges fixed
    links into ``flange_link``.
    """
    spec = get_camera_optical_spec(camera)
    resolved_stream = resolve_stream_name(spec.key, stream)
    stream_spec = get_stream_spec(spec.key, resolved_stream)
    nominal_by_stream = {
        key: compute_flange_to_optical_cv(urdf_path, flange_link, spec.key, stream=key) for key in spec.streams
    }
    if calibration is not None:
        t_cv = resolve_stream_extrinsic(calibration, resolved_stream, nominal_by_stream)
        calib_intr = calibration.stream_intrinsics(resolved_stream)
    else:
        t_cv = nominal_by_stream[resolved_stream]
        calib_intr = None

    target_res = (
        (int(res[0]), int(res[1]))
        if res is not None
        else (calib_intr.res if calib_intr is not None else stream_spec.default_resolution)
    )
    if calib_intr is not None:
        intr_base = calib_intr if calib_intr.res == target_res else calib_intr.scaled(*target_res)
    else:
        intr_base = nominal_intrinsics_for(spec.key, stream=resolved_stream, res=target_res, square_pixels=True)

    fov_v_deg = genesis_vfov_from_intrinsics(intr_base)
    intrinsics = (
        canonical_genesis_intrinsics(target_res[0], target_res[1], fov_v_deg) if use_canonical_intrinsics else intr_base
    )
    resolved_far = float(spec.max_z_m if far is None else far)
    return WristCameraMount(
        camera=spec.key,
        stream=resolved_stream,
        frame_name=stream_spec.urdf_frame,
        attached_link=flange_link,
        res=target_res,
        fov_v_deg=fov_v_deg,
        intrinsics=intrinsics,
        offset_T_cv=t_cv,
        offset_T_gl=cv_to_genesis_camera_offset(t_cv),
        offset_T_robotics=cv_to_genesis_depth_sensor_offset(t_cv),
        near=float(near),
        far=resolved_far,
    )


def attach_wrist_camera(
    scene: Any,
    robot: Any | None,
    urdf_path: str | Path,
    camera: str,
    *,
    flange_link: str = "link6",
    stream: str | None = None,
    res: tuple[int, int] | None = None,
    calibration: CameraCalibration | None = None,
    near: float = 0.01,
    far: float | None = None,
    gui: bool = False,
    env_idx: int | None = None,
) -> tuple[Any, WristCameraMount]:
    """Add a Genesis camera matching ``camera``/``stream`` and optionally attach it to ``robot``."""
    mount = resolve_wrist_camera_mount(
        urdf_path,
        camera,
        flange_link=flange_link,
        stream=stream,
        res=res,
        calibration=calibration,
        use_canonical_intrinsics=True,
        near=near,
        far=far,
    )
    cam = scene.add_camera(
        res=mount.res,
        fov=mount.fov_v_deg,
        near=mount.near,
        far=mount.far,
        GUI=gui,
        env_idx=env_idx,
    )
    if robot is not None:
        bind_wrist_camera(cam, robot, mount)
    return cam, mount


def bind_wrist_camera(cam: Any, robot: Any, mount: WristCameraMount) -> None:
    """Attach a Genesis ``Camera`` to ``mount.attached_link`` using the OpenGL offset transform."""
    cam.attach(robot.get_link(mount.attached_link), mount.offset_T_gl)


def sync_wrist_camera(cam: Any) -> None:
    """Refresh an attached Genesis ``Camera`` pose to match the current rigid-link transform."""
    cam.move_to_attach()


def create_wrist_rasterizer_sensor_options(
    robot: Any,
    mount: WristCameraMount,
    *,
    lights: tuple[dict[str, Any], ...] = (),
) -> Any:
    """Build ``gs.sensors.RasterizerCameraOptions`` aligned with ``mount``."""
    import genesis as gs

    link = robot.get_link(mount.attached_link)
    return gs.sensors.RasterizerCameraOptions(
        entity_idx=int(robot.idx),
        link_idx_local=int(link.idx_local),
        res=mount.res,
        fov=mount.fov_v_deg,
        near=mount.near,
        far=mount.far,
        offset_T=mount.offset_T_gl.tolist(),
        lights=list(lights),
    )


def create_wrist_depth_sensor_options(
    robot: Any,
    mount: WristCameraMount,
    *,
    intrinsics: CameraIntrinsics | None = None,
    min_range: float = 0.0,
    max_range: float | None = None,
    no_hit_value: float | None = 0.0,
    return_world_frame: bool = False,
    ray_start_offset_m: float = 0.01,
) -> Any:
    """Build ``gs.sensors.DepthCamera`` options aligned with ``mount`` in robotics frame (+X fwd, +Y left, +Z up).

    Real optical origins lie 3.8–5.8 mm behind each camera's front glass inside its collision box.
    ``ray_start_offset_m`` advances each ray's start along its own unit direction so rays clear the
    housing without changing projection geometry; add ``ray_start_offset_m`` back when reading
    distances (or call :func:`read_wrist_depth_m`).
    """
    import genesis as gs

    intr = mount.intrinsics if intrinsics is None else intrinsics
    cx_gl, cy_gl = intr.to_opengl_principal_point()
    pos = tuple(float(v) for v in mount.offset_T_robotics[:3, 3])
    rpy_rad = matrix_to_rpy(mount.offset_T_robotics[:3, :3])
    euler_deg = tuple(math.degrees(a) for a in rpy_rad)
    link = robot.get_link(mount.attached_link)
    offset_m = float(ray_start_offset_m)
    if offset_m < 0.0:
        raise ValueError(f"ray_start_offset_m must be non-negative, got {offset_m}")

    class _OffsetDepthCameraPattern(gs.sensors.DepthCameraPattern):  # type: ignore[misc]
        def compute_ray_starts(self) -> None:
            if offset_m > 0.0:
                self._ray_starts[:] = self._ray_dirs * offset_m
            else:
                self._ray_starts.fill_(0.0)

    pattern = _OffsetDepthCameraPattern(
        res=intr.res,
        fx=float(intr.fx),
        fy=float(intr.fy),
        cx=float(cx_gl),
        cy=float(cy_gl),
    )
    return gs.sensors.DepthCamera(
        entity_idx=int(robot.idx),
        link_idx_local=int(link.idx_local),
        pattern=pattern,
        pos_offset=pos,
        euler_offset=euler_deg,
        min_range=float(min_range),
        max_range=float(mount.far if max_range is None else max_range),
        no_hit_value=None if no_hit_value is None else float(no_hit_value),
        return_world_frame=bool(return_world_frame),
    )


def read_wrist_depth_m(
    sensor: Any,
    *,
    ray_start_offset_m: float = 0.01,
    to_optical_z: bool = False,
    intrinsics: CameraIntrinsics | None = None,
    no_hit_value: float | None = None,
    invalid_value: float = 0.0,
) -> NDArray[np.float32]:
    """Read a ``DepthCamera`` image as meters from the true optical origin (optionally optical Z).

    Missed rays (non-finite, ``<= 0``, or equal to ``no_hit_value`` / ``max_range``) are masked
    before applying ``ray_start_offset_m`` and optical-Z projection so missed pixels remain at
    ``invalid_value`` instead of shrinking into the valid stereo depth range.
    """
    raw_img = sensor.read_image()
    if hasattr(raw_img, "detach"):
        raw_img = raw_img.detach()
    if hasattr(raw_img, "cpu"):
        raw_img = raw_img.cpu()
    raw = np.asarray(raw_img.numpy() if hasattr(raw_img, "numpy") else raw_img, dtype=np.float32)

    opts = getattr(sensor, "options", None)
    if opts is None:
        opts = getattr(sensor, "_options", None)
    opt_no_hit = getattr(opts, "no_hit_value", None) if opts is not None else getattr(sensor, "no_hit_value", None)
    opt_max_range = getattr(opts, "max_range", None) if opts is not None else getattr(sensor, "max_range", None)
    sentinel = no_hit_value if no_hit_value is not None else (opt_no_hit if opt_no_hit is not None else opt_max_range)

    invalid = (~np.isfinite(raw)) | (raw <= np.float32(0.0))
    if sentinel is not None:
        sentinel_f = float(sentinel)
        if math.isfinite(sentinel_f):
            invalid |= np.isclose(raw, np.float32(sentinel_f), rtol=1e-5, atol=1e-6)
    if opt_max_range is not None:
        max_r = float(opt_max_range)
        if math.isfinite(max_r) and (
            sentinel is None
            or (math.isfinite(float(sentinel)) and math.isclose(float(sentinel), max_r, rel_tol=1e-5, abs_tol=1e-6))
        ):
            invalid |= raw >= np.float32(max_r) - np.float32(1e-6)

    dist = raw + np.float32(ray_start_offset_m)
    if to_optical_z:
        if intrinsics is None:
            raise ValueError("intrinsics is required when to_optical_z=True")
        u = np.arange(intrinsics.width, dtype=np.float32)[None, :]
        v = np.arange(intrinsics.height, dtype=np.float32)[:, None]
        x = (u - np.float32(intrinsics.cx)) / np.float32(intrinsics.fx)
        y = (v - np.float32(intrinsics.cy)) / np.float32(intrinsics.fy)
        cos_theta = 1.0 / np.sqrt(1.0 + x * x + y * y)
        dist = dist * cos_theta
    return np.asarray(np.where(invalid, np.float32(invalid_value), dist), dtype=np.float32)


def apply_stereo_depth_model(
    depth_m: NDArray[Any],
    spec_or_name: CameraOpticalSpec | str,
    intrinsics: CameraIntrinsics,
    *,
    min_z_m: float | None = None,
    max_z_m: float | None = None,
    invalid_value: float = 0.0,
) -> NDArray[np.float32]:
    """Apply nominal stereo MinZ/MaxZ clipping and left-edge disparity blind-zone masking."""
    spec = get_camera_optical_spec(spec_or_name) if isinstance(spec_or_name, str) else spec_or_name
    out = np.asarray(depth_m, dtype=np.float32).copy()
    valid = stereo_valid_depth_mask(
        out,
        intrinsics,
        baseline_m=spec.baseline_m,
        min_z_m=spec.min_z_m if min_z_m is None else min_z_m,
        max_z_m=spec.max_z_m if max_z_m is None else max_z_m,
        max_disparity_px=spec.max_disparity_px,
    )
    out[~valid] = float(invalid_value)
    return out

"""Camera intrinsics, distortion projection/deprojection, canonical rectification, and stereo masks.

All top-level imports stay Torch-free, Genesis-free, and OpenCV-free. ``cv2`` is loaded lazily
only inside remap helpers so pure math and specs work in minimal CPU environments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ufactory.cameras.specs import get_stream_spec

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]
BoolArray = NDArray[np.bool_]

SUPPORTED_DISTORTION_MODELS = (
    "pinhole",
    "brown_conrady",
    "inverse_brown_conrady",
    "modified_brown_conrady",
    "kannala_brandt",
)


def normalize_distortion_model(raw: object) -> str:
    """Normalize SDK-specific distortion enum/string names to canonical lowercase identifiers."""
    text = str(raw if raw is not None else "pinhole").strip()
    if text.startswith("OBCameraDistortionModel."):
        text = text.split(".")[-1].lower()
    elif text.startswith("distortion."):
        text = text.split(".", 1)[1].lower()
    else:
        text = text.lower()
    if text in ("none", "plumb_bob_none", "zero", ""):
        return "pinhole"
    if text in ("brown_conrady_k6", "plumb_bob", "rational_polynomial"):
        return "brown_conrady"
    if text in ("fisheye", "equidistant", "kannala_brandt_4", "kannala_brandt4"):
        return "kannala_brandt"
    if text not in SUPPORTED_DISTORTION_MODELS:
        raise ValueError(f"Unsupported distortion model: {raw!r} (normalized={text!r})")
    return text


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole + distortion camera intrinsics in OpenCV pixel-index coordinates."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion_model: str = "pinhole"
    coeffs: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        w = int(self.width)
        h = int(self.height)
        fx = float(self.fx)
        fy = float(self.fy)
        cx = float(self.cx)
        cy = float(self.cy)
        if w <= 0 or h <= 0:
            raise ValueError(f"Image dimensions must be positive, got ({w}, {h})")
        if not all(math.isfinite(v) for v in (fx, fy, cx, cy)) or fx <= 0.0 or fy <= 0.0:
            raise ValueError(f"Invalid intrinsics parameters: fx={fx}, fy={fy}, cx={cx}, cy={cy}")
        model = normalize_distortion_model(self.distortion_model)
        coeffs = tuple(float(c) for c in self.coeffs)
        if not all(math.isfinite(c) for c in coeffs):
            raise ValueError(f"Distortion coefficients must be finite, got {coeffs}")
        if model == "kannala_brandt":
            if len(coeffs) not in (0, 4):
                raise ValueError(f"kannala_brandt expects 0 or 4 distortion coeffs, got {len(coeffs)}")
            if len(coeffs) == 0:
                coeffs = (0.0, 0.0, 0.0, 0.0)
        elif model in ("inverse_brown_conrady", "modified_brown_conrady"):
            if len(coeffs) not in (0, 5):
                raise ValueError(f"{model} expects 0 or 5 distortion coeffs, got {len(coeffs)}")
        elif model == "brown_conrady" and len(coeffs) not in (0, 4, 5, 8, 12, 14):
            raise ValueError(f"{model} expects 0, 4, 5, 8, 12, or 14 distortion coeffs, got {len(coeffs)}")
        if model != "kannala_brandt" and (not coeffs or all(c == 0.0 for c in coeffs)):
            model = "pinhole"
            coeffs = ()
        object.__setattr__(self, "width", w)
        object.__setattr__(self, "height", h)
        object.__setattr__(self, "fx", fx)
        object.__setattr__(self, "fy", fy)
        object.__setattr__(self, "cx", cx)
        object.__setattr__(self, "cy", cy)
        object.__setattr__(self, "distortion_model", model)
        object.__setattr__(self, "coeffs", coeffs)

    @property
    def res(self) -> tuple[int, int]:
        return (self.width, self.height)

    @property
    def matrix(self) -> FloatArray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def hfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(0.5 * self.width / self.fx))

    @property
    def vfov_deg(self) -> float:
        return math.degrees(2.0 * math.atan(0.5 * self.height / self.fy))

    @property
    def is_distorted(self) -> bool:
        return self.distortion_model == "kannala_brandt" or (
            self.distortion_model != "pinhole" and any(c != 0.0 for c in self.coeffs)
        )

    def to_opengl_principal_point(self) -> tuple[float, float]:
        """Convert OpenCV pixel-index principal point ``(cx_cv, cy_cv)`` to Genesis OpenGL ``(cx_gl, cy_gl)``."""
        return (self.cx + 0.5, self.cy + 0.5)

    def scaled(self, width: int, height: int) -> CameraIntrinsics:
        """Scale intrinsics cleanly to a new image resolution preserving FOV."""
        sx = float(width) / float(self.width)
        sy = float(height) / float(self.height)
        return CameraIntrinsics(
            width=width,
            height=height,
            fx=self.fx * sx,
            fy=self.fy * sy,
            cx=(self.cx + 0.5) * sx - 0.5,
            cy=(self.cy + 0.5) * sy - 0.5,
            distortion_model=self.distortion_model,
            coeffs=self.coeffs,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "fx": self.fx,
            "fy": self.fy,
            "cx": self.cx,
            "cy": self.cy,
            "distortion_model": self.distortion_model,
            "coeffs": list(self.coeffs),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CameraIntrinsics:
        if "K" in data and ("fx" not in data or "fy" not in data):
            k = np.asarray(data["K"], dtype=np.float64)
            fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
        else:
            fx = float(data["fx"])
            fy = float(data["fy"])
            cx = float(data.get("cx", data.get("ppx", 0.5 * float(data["width"]) - 0.5)))
            cy = float(data.get("cy", data.get("ppy", 0.5 * float(data["height"]) - 0.5)))
        raw_model = data.get("distortion_model", data.get("model", "pinhole"))
        raw_coeffs = data.get("coeffs", data.get("distortion", ()))
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=fx,
            fy=fy,
            cx=cx,
            cy=cy,
            distortion_model=str(raw_model),
            coeffs=tuple(float(c) for c in raw_coeffs),
        )


def genesis_vfov_from_intrinsics(intrinsics: CameraIntrinsics) -> float:
    """Vertical FOV (degrees) matching Genesis's symmetric square-pixel pinhole model."""
    return intrinsics.vfov_deg


def canonical_genesis_intrinsics(width: int, height: int, vfov_deg: float) -> CameraIntrinsics:
    """Return OpenCV-convention intrinsics pixel-identical to Genesis ``Camera(res=(W, H), fov=vfov_deg)``.

    Genesis sets ``f = 0.5 * H / tan(vfov / 2)`` and maps pixel index ``u`` via ``(u + 0.5 - W/2) / f``,
    which equals OpenCV principal point ``cx = W/2 - 0.5, cy = H/2 - 0.5``.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"Resolution must be positive, got ({width}, {height})")
    if not math.isfinite(vfov_deg) or not (0.0 < vfov_deg < 180.0):
        raise ValueError(f"vfov_deg must lie in (0, 180), got {vfov_deg!r}")
    f = 0.5 * float(height) / math.tan(0.5 * math.radians(vfov_deg))
    return CameraIntrinsics(
        width=width,
        height=height,
        fx=f,
        fy=f,
        cx=0.5 * float(width) - 0.5,
        cy=0.5 * float(height) - 0.5,
        distortion_model="pinhole",
        coeffs=(),
    )


def from_opengl_intrinsics(
    width: int,
    height: int,
    fx: float,
    fy: float,
    cx_gl: float,
    cy_gl: float,
) -> CameraIntrinsics:
    """Convert Genesis/OpenGL pixel-edge principal point ``(cx_gl, cy_gl)`` to OpenCV pixel-index convention."""
    return CameraIntrinsics(
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx_gl - 0.5,
        cy=cy_gl - 0.5,
        distortion_model="pinhole",
        coeffs=(),
    )


def nominal_intrinsics_for(
    camera: str,
    *,
    stream: str | None = None,
    res: tuple[int, int] | None = None,
    square_pixels: bool = True,
) -> CameraIntrinsics:
    """Return nominal pinhole intrinsics for a camera stream/resolution from :mod:`ufactory.cameras.specs`."""
    stream_spec = get_stream_spec(camera, stream)
    res_spec = stream_spec.resolution_spec(res)
    if square_pixels:
        return canonical_genesis_intrinsics(res_spec.width, res_spec.height, res_spec.nominal_vfov_deg)
    fx = 0.5 * float(res_spec.width) / math.tan(0.5 * math.radians(res_spec.nominal_hfov_deg))
    fy = 0.5 * float(res_spec.height) / math.tan(0.5 * math.radians(res_spec.nominal_vfov_deg))
    return CameraIntrinsics(
        width=res_spec.width,
        height=res_spec.height,
        fx=fx,
        fy=fy,
        cx=0.5 * float(res_spec.width) - 0.5,
        cy=0.5 * float(res_spec.height) - 0.5,
        distortion_model="pinhole",
        coeffs=(),
    )


def _distort_normalized(xy: FloatArray, model: str, coeffs: tuple[float, ...]) -> FloatArray:
    """Map undistorted normalized image-plane coordinates ``(x, y)`` to distorted ``(xd, yd)``."""
    if model == "pinhole":
        return xy
    x = xy[:, 0]
    y = xy[:, 1]
    r2 = x * x + y * y
    if model == "kannala_brandt":
        k1, k2, k3, k4 = (coeffs + (0.0,) * 4)[:4]
        r = np.sqrt(r2)
        theta = np.arctan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
        scale = np.where(r > 1e-12, theta_d / np.where(r > 1e-12, r, 1.0), 1.0)
        return np.column_stack([x * scale, y * scale])

    if model in ("inverse_brown_conrady", "modified_brown_conrady"):
        k1, k2, p1, p2, k3 = (coeffs + (0.0,) * 5)[:5]
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        x_r = x * radial
        y_r = y * radial
        r2_t = r2
        dx = 2.0 * p1 * x_r * y_r + p2 * (r2_t + 2.0 * x_r * x_r)
        dy = 2.0 * p2 * x_r * y_r + p1 * (r2_t + 2.0 * y_r * y_r)
        return np.column_stack([x_r + dx, y_r + dy])

    # OpenCV Brown-Conrady / rational polynomial / thin-prism / tilted-sensor model (4, 5, 8, 12, or 14 coeffs).
    padded = coeffs + (0.0,) * max(0, 14 - len(coeffs))
    k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4, tau_x, tau_y = padded[:14]
    numer = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
    denom = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
    radial = np.where(np.abs(denom) > 1e-12, numer / np.where(np.abs(denom) > 1e-12, denom, 1.0), 1.0)
    dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    r4 = r2 * r2
    xd = x * radial + dx + s1 * r2 + s2 * r4
    yd = y * radial + dy + s3 * r2 + s4 * r4
    if tau_x != 0.0 or tau_y != 0.0:
        # Matches OpenCV computeTiltProjectionMatrix in calib3d/src/distortion_model.hpp.
        cx_t, sx_t = math.cos(tau_x), math.sin(tau_x)
        cy_t, sy_t = math.cos(tau_y), math.sin(tau_y)
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cx_t, sx_t], [0.0, -sx_t, cx_t]], dtype=np.float64)
        ry = np.array([[cy_t, 0.0, -sy_t], [0.0, 1.0, 0.0], [sy_t, 0.0, cy_t]], dtype=np.float64)
        r_xy = ry @ rx
        proj = np.array(
            [[r_xy[2, 2], 0.0, -r_xy[0, 2]], [0.0, r_xy[2, 2], -r_xy[1, 2]], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        tilt_mat = proj @ r_xy
        homog = np.column_stack([xd, yd, np.ones_like(xd)]) @ tilt_mat.T
        w = np.where(np.abs(homog[:, 2]) > 1e-12, homog[:, 2], 1.0)
        xd = homog[:, 0] / w
        yd = homog[:, 1] / w
    return np.column_stack([xd, yd])


def project_points(points_cam_m: NDArray[Any], intrinsics: CameraIntrinsics) -> FloatArray:
    """Project 3D points in OpenCV camera frame ``(N, 3)`` into OpenCV pixel coordinates ``(N, 2)``."""
    pts = np.asarray(points_cam_m, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    z = pts[:, 2]
    safe_z = np.where(np.abs(z) > 1e-12, z, 1.0)
    xy = np.column_stack([pts[:, 0] / safe_z, pts[:, 1] / safe_z])
    xy_d = _distort_normalized(xy, intrinsics.distortion_model, intrinsics.coeffs)
    uv = np.column_stack([xy_d[:, 0] * intrinsics.fx + intrinsics.cx, xy_d[:, 1] * intrinsics.fy + intrinsics.cy])
    uv[z <= 1e-12] = np.nan
    return uv


def deproject_pixels(
    pixels_uv: NDArray[Any],
    depth_m: NDArray[Any] | float,
    intrinsics: CameraIntrinsics,
    *,
    max_iters: int = 12,
) -> FloatArray:
    """Invert projection from OpenCV pixel coordinates ``(N, 2)`` and optical Z depth to 3D points ``(N, 3)``."""
    px = np.asarray(pixels_uv, dtype=np.float64).reshape(-1, 2)
    if len(px) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    target = np.column_stack([(px[:, 0] - intrinsics.cx) / intrinsics.fx, (px[:, 1] - intrinsics.cy) / intrinsics.fy])
    if not intrinsics.is_distorted:
        xy = target
    else:
        xy = target.copy()
        eps = 1e-6
        for _ in range(max_iters):
            err = _distort_normalized(xy, intrinsics.distortion_model, intrinsics.coeffs) - target
            if float(np.max(np.abs(err))) < 1e-10:
                break
            ex = np.zeros_like(xy)
            ex[:, 0] = eps
            ey = np.zeros_like(xy)
            ey[:, 1] = eps
            j_x = (_distort_normalized(xy + ex, intrinsics.distortion_model, intrinsics.coeffs) - target - err) / eps
            j_y = (_distort_normalized(xy + ey, intrinsics.distortion_model, intrinsics.coeffs) - target - err) / eps
            det = j_x[:, 0] * j_y[:, 1] - j_x[:, 1] * j_y[:, 0]
            good = np.abs(det) > 1e-12
            step = np.zeros_like(xy)
            inv_det = np.where(good, 1.0 / np.where(good, det, 1.0), 0.0)
            step[:, 0] = inv_det * (j_y[:, 1] * err[:, 0] - j_y[:, 0] * err[:, 1])
            step[:, 1] = inv_det * (-j_x[:, 1] * err[:, 0] + j_x[:, 0] * err[:, 1])
            step = np.clip(step, -0.5, 0.5)
            xy = xy - step
    z_arr = np.asarray(depth_m, dtype=np.float64)
    z_col = np.full((len(px), 1), float(z_arr)) if z_arr.ndim == 0 else z_arr.reshape(-1, 1)
    return np.column_stack([xy, np.ones(len(xy), dtype=np.float64)]) * z_col


@dataclass(frozen=True)
class RectifyMaps:
    """Precomputed float32 ``cv2.remap`` lookup tables mapping source pixels to destination intrinsics."""

    map_x: Float32Array
    map_y: Float32Array
    src_intrinsics: CameraIntrinsics
    dst_intrinsics: CameraIntrinsics
    valid_mask: BoolArray
    depth_z_scale: Float32Array | None = None


def compute_canonical_rectify_maps(
    src_intrinsics: CameraIntrinsics,
    dst_intrinsics: CameraIntrinsics,
    *,
    rotation_dst_from_src: NDArray[Any] | None = None,
) -> RectifyMaps:
    """Precompute exact ``cv2.remap`` LUTs from ``src_intrinsics`` into ``dst_intrinsics``.

    For each destination pixel ``(u_dst, v_dst)``, we deproject its ray in ``dst_intrinsics``,
    optionally rotate by ``rotation_dst_from_src.T``, and project into ``src_intrinsics``. This
    supports pinhole, 5/8-coeff rational Brown-Conrady, RealSense inverse Brown-Conrady, and
    Kannala-Brandt uniformly with zero model mismatch.
    """
    w, h = dst_intrinsics.width, dst_intrinsics.height
    uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    grid = np.column_stack([uu.ravel(), vv.ravel()])
    rays_dst = deproject_pixels(grid, 1.0, dst_intrinsics)
    depth_z_scale: Float32Array | None = None
    if rotation_dst_from_src is not None:
        rot = np.asarray(rotation_dst_from_src, dtype=np.float64)
        if rot.shape != (3, 3):
            raise ValueError(f"rotation_dst_from_src must have shape (3, 3), got {rot.shape}")
        rays_src = rays_dst @ rot
    else:
        rays_src = rays_dst
    src_ray_z = rays_src[:, 2].reshape(h, w)
    src_uv = project_points(rays_src, src_intrinsics)
    map_x = src_uv[:, 0].reshape(h, w)
    map_y = src_uv[:, 1].reshape(h, w)
    valid = (
        np.isfinite(src_ray_z)
        & (src_ray_z > 1e-12)
        & np.isfinite(map_x)
        & np.isfinite(map_y)
        & (map_x >= 0.0)
        & (map_x <= float(src_intrinsics.width - 1))
        & (map_y >= 0.0)
        & (map_y <= float(src_intrinsics.height - 1))
    )
    if rotation_dst_from_src is not None:
        safe_z = np.where(valid, src_ray_z, 1.0)
        depth_z_scale = np.where(valid, 1.0 / safe_z, 0.0).astype(np.float32)
    return RectifyMaps(
        map_x=np.where(valid, map_x, -1.0).astype(np.float32),
        map_y=np.where(valid, map_y, -1.0).astype(np.float32),
        src_intrinsics=src_intrinsics,
        dst_intrinsics=dst_intrinsics,
        valid_mask=valid,
        depth_z_scale=depth_z_scale,
    )


def rectify_rgb(image: NDArray[Any], maps: RectifyMaps) -> NDArray[Any]:
    """Remap an RGB/BGR image into ``maps.dst_intrinsics`` using bilinear interpolation."""
    import cv2

    return cv2.remap(
        image,
        maps.map_x,
        maps.map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def rectify_depth(depth_m: NDArray[Any], maps: RectifyMaps, *, invalid_value: float = 0.0) -> Float32Array:
    """Remap a metric depth map using ``INTER_NEAREST`` to prevent flying-pixel artifacts.

    When ``maps`` includes a camera rotation (``depth_z_scale``), valid source optical-Z depths
    are divided by the rotated source-ray Z component so output values represent optical Z in
    ``maps.dst_intrinsics``.
    """
    import cv2

    src = np.asarray(depth_m, dtype=np.float32)
    out = np.asarray(
        cv2.remap(
            src,
            maps.map_x,
            maps.map_y,
            interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float(invalid_value),
        ),
        dtype=np.float32,
    )
    if maps.depth_z_scale is not None:
        invalid_f = np.float32(invalid_value)
        if math.isnan(float(invalid_value)):
            is_valid = maps.valid_mask & np.isfinite(out) & (out > np.float32(0.0))
        else:
            is_valid = maps.valid_mask & np.isfinite(out) & (out > np.float32(0.0)) & (out != invalid_f)
        out = np.asarray(np.where(is_valid, out * maps.depth_z_scale, invalid_f), dtype=np.float32)
    return out


def reproject_sim_to_real(
    sim_image: NDArray[Any],
    sim_intrinsics: CameraIntrinsics,
    real_intrinsics: CameraIntrinsics,
    *,
    is_depth: bool = False,
) -> NDArray[Any]:
    """Warp a Genesis canonical render onto raw ``real_intrinsics`` pixel coordinates for visual alignment comparison."""
    maps = compute_canonical_rectify_maps(sim_intrinsics, real_intrinsics)
    if is_depth:
        return rectify_depth(sim_image, maps)
    return rectify_rgb(sim_image, maps)


def stereo_valid_depth_mask(
    depth_m: NDArray[Any],
    intrinsics: CameraIntrinsics,
    *,
    baseline_m: float,
    min_z_m: float,
    max_z_m: float,
    max_disparity_px: float | None = None,
) -> BoolArray:
    """Mask valid stereo depth pixels considering MinZ, MaxZ, and left-edge disparity blind zone."""
    d = np.asarray(depth_m, dtype=np.float64)
    if d.shape != (intrinsics.height, intrinsics.width):
        raise ValueError(f"depth_m shape {d.shape} does not match intrinsics {(intrinsics.height, intrinsics.width)}")
    eff_min_z = float(min_z_m)
    if max_disparity_px is not None and max_disparity_px > 0.0:
        eff_min_z = max(eff_min_z, (intrinsics.fx * float(baseline_m)) / float(max_disparity_px))
    valid = np.isfinite(d) & (d >= eff_min_z) & (d <= float(max_z_m))
    if baseline_m > 0.0:
        u = np.arange(intrinsics.width, dtype=np.float64)[None, :]
        safe_d = np.where(valid, d, np.inf)
        min_u = (intrinsics.fx * float(baseline_m)) / safe_d
        valid &= u >= min_u
    return valid

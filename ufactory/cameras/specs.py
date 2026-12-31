"""Authoritative nominal optical specifications for supported wrist depth cameras.

All linear quantities are in meters, angles in radians (except FOV fields ending in ``_deg``),
and optical frames follow the OpenCV convention (+X right, +Y down, +Z forward).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final


@dataclass(frozen=True)
class StreamResolutionSpec:
    """Nominal field-of-view metadata for one stream resolution."""

    width: int
    height: int
    nominal_hfov_deg: float
    nominal_vfov_deg: float
    fps_options: tuple[int, ...] = ()
    notes: str = ""

    @property
    def res(self) -> tuple[int, int]:
        return (self.width, self.height)


@dataclass(frozen=True)
class CameraStreamSpec:
    """Geometry and supported resolutions for one optical sensor stream on a camera."""

    name: str
    urdf_frame: str
    body_xyz_m: tuple[float, float, float]
    body_rpy_rad: tuple[float, float, float]
    resolutions: tuple[StreamResolutionSpec, ...]
    default_resolution: tuple[int, int]

    def resolution_spec(self, res: tuple[int, int] | None = None) -> StreamResolutionSpec:
        target = self.default_resolution if res is None else (int(res[0]), int(res[1]))
        for item in self.resolutions:
            if item.res == target:
                return item
        available = ", ".join(f"{r.width}x{r.height}" for r in self.resolutions)
        raise ValueError(
            f"Unsupported resolution {target[0]}x{target[1]} for stream {self.name!r}; available: {available}"
        )


@dataclass(frozen=True)
class CameraOpticalSpec:
    """Nominal optical model, stereo baseline, range limits, and stream map for one camera."""

    key: str
    display_name: str
    aliases: tuple[str, ...]
    body_link: str
    primary_optical_frame: str
    default_rgb_stream: str
    default_depth_stream: str
    aligned_depth_stream: str
    native_rgb_depth_aligned: bool
    baseline_m: float
    min_z_m: float
    ideal_min_z_m: float
    ideal_max_z_m: float
    max_z_m: float
    max_disparity_px: float | None
    mounting_orientation_note: str
    streams: Mapping[str, CameraStreamSpec]
    stream_aliases: Mapping[str, str] = MappingProxyType({})


_HALF_PI: Final[float] = math.pi / 2.0
_PI: Final[float] = math.pi

_D435_DEPTH_RESOLUTIONS: Final[tuple[StreamResolutionSpec, ...]] = (
    StreamResolutionSpec(1280, 720, 90.0, 58.8, (30, 15, 6), "16:9 stereo depth"),
    StreamResolutionSpec(848, 480, 90.0, 59.1, (90, 60, 30, 15, 6), "Intel optimal depth accuracy mode"),
    StreamResolutionSpec(640, 480, 79.7, 64.1, (90, 60, 30, 15, 6), "4:3 expands vertical FOV from 16:10 imager"),
    StreamResolutionSpec(424, 240, 90.0, 59.1, (90, 60, 30, 15, 6), "Lowest MinZ (~0.105 m)"),
)

_D435_COLOR_RESOLUTIONS: Final[tuple[StreamResolutionSpec, ...]] = (
    StreamResolutionSpec(1920, 1080, 70.1, 43.1, (30, 15, 6), "Full 16:9 RGB sensor"),
    StreamResolutionSpec(1280, 720, 70.1, 43.1, (30, 15, 6), "Calibration and high-res audit"),
    StreamResolutionSpec(848, 480, 69.8, 43.1, (60, 30, 15, 6), "Recommended wrist Sim2Real mode"),
    StreamResolutionSpec(640, 480, 55.5, 43.1, (60, 30, 15, 6), "4:3 horizontal crop of 16:9 sensor"),
    StreamResolutionSpec(424, 240, 69.8, 43.1, (60, 30, 15, 6), "Low-bandwidth 16:9 RGB"),
)

_D405_RESOLUTIONS: Final[tuple[StreamResolutionSpec, ...]] = (
    StreamResolutionSpec(1280, 720, 87.0, 58.0, (30, 15, 5), "High-res matched RGB+Depth"),
    StreamResolutionSpec(848, 480, 87.0, 58.0, (90, 60, 30, 15, 5), "Recommended wrist Sim2Real mode"),
    StreamResolutionSpec(640, 480, 75.0, 58.0, (90, 60, 30, 15, 5), "4:3 horizontal crop"),
    StreamResolutionSpec(424, 240, 87.0, 58.0, (90, 60, 30, 15, 5), "Low-bandwidth close-range mode"),
)

_GEMINI_305_RESOLUTIONS: Final[tuple[StreamResolutionSpec, ...]] = (
    StreamResolutionSpec(1280, 800, 94.1, 68.2, (30, 15), "Full 16:10 sensor; D2C FOV ~88x65 deg @ 20 cm"),
    StreamResolutionSpec(1280, 720, 94.1, 62.4, (30, 15), "16:9 vertical crop"),
    StreamResolutionSpec(848, 530, 94.1, 68.2, (60, 30, 15), "Close-range 16:10 stereo mode"),
    StreamResolutionSpec(848, 480, 94.1, 62.4, (60, 30, 15), "16:9 vertical crop"),
    StreamResolutionSpec(640, 480, 81.0, 66.3, (60, 30, 15), "4:3 horizontal crop"),
)

_ZED_X_NANO_RESOLUTIONS: Final[tuple[StreamResolutionSpec, ...]] = (
    StreamResolutionSpec(1920, 1200, 92.6, 65.8, (60, 30, 15), "Full native 16:10 sensor"),
    StreamResolutionSpec(1920, 1080, 92.6, 60.1, (60, 30, 15), "16:9 vertical crop"),
    StreamResolutionSpec(960, 600, 92.6, 65.8, (120, 60, 30, 15), "2x2 binning fast wrist mode"),
)

CAMERA_OPTICAL_SPECS: Final[Mapping[str, CameraOpticalSpec]] = MappingProxyType(
    {
        "d435": CameraOpticalSpec(
            key="d435",
            display_name="Intel RealSense D435 / D435i",
            aliases=("d435i", "realsense_d435", "realsense_d435i"),
            body_link="d435_body",
            primary_optical_frame="d435_color_optical_frame",
            default_rgb_stream="color",
            default_depth_stream="depth",
            aligned_depth_stream="color",
            native_rgb_depth_aligned=False,
            baseline_m=0.050,
            min_z_m=0.105,
            ideal_min_z_m=0.30,
            ideal_max_z_m=3.0,
            max_z_m=10.0,
            max_disparity_px=128.0,
            mounting_orientation_note=(
                "1/4-20 tripod thread faces gripper (-X_flange), top vents face outward (+X_flange), "
                "USB-C port faces +Y_flange (-Y_world in ready pose). Flipping 180 deg reverses the 32.5 mm "
                "Color offset into a 65 mm error."
            ),
            streams=MappingProxyType(
                {
                    "color": CameraStreamSpec(
                        name="color",
                        urdf_frame="d435_color_optical_frame",
                        body_xyz_m=(0.0325, 0.0, -0.0043),
                        body_rpy_rad=(0.0, 0.0, _PI),
                        resolutions=_D435_COLOR_RESOLUTIONS,
                        default_resolution=(848, 480),
                    ),
                    "depth": CameraStreamSpec(
                        name="depth",
                        urdf_frame="d435_depth_optical_frame",
                        body_xyz_m=(0.0175, 0.0, -0.0043),
                        body_rpy_rad=(0.0, 0.0, _PI),
                        resolutions=_D435_DEPTH_RESOLUTIONS,
                        default_resolution=(848, 480),
                    ),
                    "infra2": CameraStreamSpec(
                        name="infra2",
                        urdf_frame="d435_infra2_optical_frame",
                        body_xyz_m=(-0.0325, 0.0, -0.0043),
                        body_rpy_rad=(0.0, 0.0, _PI),
                        resolutions=_D435_DEPTH_RESOLUTIONS,
                        default_resolution=(848, 480),
                    ),
                }
            ),
            stream_aliases=MappingProxyType(
                {
                    "rgb": "color",
                    "left": "depth",
                    "infra1": "depth",
                    "right": "infra2",
                    "primary": "color",
                }
            ),
        ),
        "d405": CameraOpticalSpec(
            key="d405",
            display_name="Intel RealSense D405",
            aliases=("realsense_d405",),
            body_link="d405_body",
            primary_optical_frame="d405_left_optical_frame",
            default_rgb_stream="left",
            default_depth_stream="left",
            aligned_depth_stream="left",
            native_rgb_depth_aligned=True,
            baseline_m=0.018,
            min_z_m=0.07,
            ideal_min_z_m=0.07,
            ideal_max_z_m=0.50,
            max_z_m=1.0,
            max_disparity_px=128.0,
            mounting_orientation_note="1/4-20 bottom face points toward gripper (-X_flange).",
            streams=MappingProxyType(
                {
                    "left": CameraStreamSpec(
                        name="left",
                        urdf_frame="d405_left_optical_frame",
                        body_xyz_m=(0.009, 0.0, -0.0038),
                        body_rpy_rad=(0.0, 0.0, _PI),
                        resolutions=_D405_RESOLUTIONS,
                        default_resolution=(848, 480),
                    ),
                    "right": CameraStreamSpec(
                        name="right",
                        urdf_frame="d405_right_optical_frame",
                        body_xyz_m=(-0.009, 0.0, -0.0038),
                        body_rpy_rad=(0.0, 0.0, _PI),
                        resolutions=_D405_RESOLUTIONS,
                        default_resolution=(848, 480),
                    ),
                }
            ),
            stream_aliases=MappingProxyType(
                {
                    "color": "left",
                    "rgb": "left",
                    "depth": "left",
                    "infra1": "left",
                    "infra2": "right",
                    "primary": "left",
                }
            ),
        ),
        "gemini_305": CameraOpticalSpec(
            key="gemini_305",
            display_name="Orbbec Gemini 305",
            aliases=("gemini305", "orbbec_gemini_305"),
            body_link="gemini_305_body",
            primary_optical_frame="gemini_305_left_optical_frame",
            default_rgb_stream="left",
            default_depth_stream="left",
            aligned_depth_stream="left",
            native_rgb_depth_aligned=True,
            baseline_m=0.018,
            min_z_m=0.04,
            ideal_min_z_m=0.07,
            ideal_max_z_m=0.50,
            max_z_m=1.5,
            max_disparity_px=None,
            mounting_orientation_note=(
                "Mount upright with lens face forward (-Y_body -> +Z_flange) and top toward +X_flange. "
                "Real units exhibit strong 8-coeff rational Brown-Conrady distortion; rectify before sim-to-real."
            ),
            streams=MappingProxyType(
                {
                    "left": CameraStreamSpec(
                        name="left",
                        urdf_frame="gemini_305_left_optical_frame",
                        body_xyz_m=(0.027345856, 0.004056704, -0.017181074),
                        body_rpy_rad=(-_HALF_PI, 0.0, _PI),
                        resolutions=_GEMINI_305_RESOLUTIONS,
                        default_resolution=(1280, 800),
                    ),
                    "right": CameraStreamSpec(
                        name="right",
                        urdf_frame="gemini_305_right_optical_frame",
                        body_xyz_m=(0.009345856, 0.004056704, -0.017181074),
                        body_rpy_rad=(-_HALF_PI, 0.0, _PI),
                        resolutions=_GEMINI_305_RESOLUTIONS,
                        default_resolution=(1280, 800),
                    ),
                }
            ),
            stream_aliases=MappingProxyType(
                {
                    "color": "left",
                    "rgb": "left",
                    "depth": "left",
                    "left_ir": "left",
                    "right_ir": "right",
                    "primary": "left",
                }
            ),
        ),
        "zed_x_nano": CameraOpticalSpec(
            key="zed_x_nano",
            display_name="Stereolabs ZED X Nano",
            aliases=("zedxnano", "zed_nano_x"),
            body_link="zed_x_nano_body",
            primary_optical_frame="zed_x_nano_left_optical_frame",
            default_rgb_stream="left",
            default_depth_stream="left",
            aligned_depth_stream="left",
            native_rgb_depth_aligned=True,
            baseline_m=0.018,
            min_z_m=0.03,
            ideal_min_z_m=0.05,
            ideal_max_z_m=1.50,
            max_z_m=2.0,
            max_disparity_px=None,
            mounting_orientation_note=(
                "Rear 20x20 mm 4xM3 mount; GMSL2 FAKRA plug passes through camera_stand center opening. "
                "Lenses face +Z_flange with top toward +X_flange."
            ),
            streams=MappingProxyType(
                {
                    "left": CameraStreamSpec(
                        name="left",
                        urdf_frame="zed_x_nano_left_optical_frame",
                        body_xyz_m=(0.009, -0.007482, 0.01525),
                        body_rpy_rad=(-_HALF_PI, 0.0, _PI),
                        resolutions=_ZED_X_NANO_RESOLUTIONS,
                        default_resolution=(960, 600),
                    ),
                    "right": CameraStreamSpec(
                        name="right",
                        urdf_frame="zed_x_nano_right_optical_frame",
                        body_xyz_m=(-0.009, -0.007482, 0.01525),
                        body_rpy_rad=(-_HALF_PI, 0.0, _PI),
                        resolutions=_ZED_X_NANO_RESOLUTIONS,
                        default_resolution=(960, 600),
                    ),
                }
            ),
            stream_aliases=MappingProxyType(
                {
                    "color": "left",
                    "rgb": "left",
                    "depth": "left",
                    "primary": "left",
                }
            ),
        ),
    }
)


def _build_camera_alias_map() -> Mapping[str, str]:
    aliases: dict[str, str] = {}
    for key, spec in CAMERA_OPTICAL_SPECS.items():
        aliases[key.lower()] = key
        for alias in spec.aliases:
            aliases[alias.lower()] = key
    return MappingProxyType(aliases)


_CAMERA_ALIAS_MAP: Final[Mapping[str, str]] = _build_camera_alias_map()


def supported_cameras() -> tuple[str, ...]:
    """Return registered camera optical specification keys."""
    return tuple(CAMERA_OPTICAL_SPECS)


def resolve_camera_name(name: str) -> str:
    """Normalize a camera name or alias (e.g. ``'d435i'`` -> ``'d435'``)."""
    normalized = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in _CAMERA_ALIAS_MAP:
        return _CAMERA_ALIAS_MAP[normalized]
    raise KeyError(f"Unknown camera {name!r}; expected one of {sorted(CAMERA_OPTICAL_SPECS)}")


def get_camera_optical_spec(camera: str) -> CameraOpticalSpec:
    """Return the :class:`CameraOpticalSpec` for ``camera`` (accepts aliases such as ``'d435i'``)."""
    return CAMERA_OPTICAL_SPECS[resolve_camera_name(camera)]


def resolve_stream_name(camera: str, stream: str | None = None) -> str:
    """Resolve a stream name or alias to its registered stream key on ``camera``."""
    spec = get_camera_optical_spec(camera)
    if stream is None:
        return spec.default_rgb_stream
    key = str(stream).strip().lower()
    if key in spec.streams:
        return key
    if key in spec.stream_aliases:
        return spec.stream_aliases[key]
    valid = sorted(set(spec.streams) | set(spec.stream_aliases))
    raise KeyError(f"Unknown stream {stream!r} for camera {spec.key!r}; valid options: {valid}")


def get_stream_spec(camera: str, stream: str | None = None) -> CameraStreamSpec:
    """Return the :class:`CameraStreamSpec` for ``camera`` and ``stream``."""
    spec = get_camera_optical_spec(camera)
    return spec.streams[resolve_stream_name(spec.key, stream)]

"""Real hardware camera adapters with lazy vendor SDK imports.

Supports Intel RealSense (D435 / D435i / D405 via ``pyrealsense2``), Orbbec Gemini 305
(via ``pyorbbecsdk``), and Stereolabs ZED X Nano (via ``pyzed.sl``). No SDK is imported at module
import math
import time so CPU-only CI remains unaffected.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ufactory.cameras.extrinsics import CameraCalibration
from ufactory.cameras.intrinsics import CameraIntrinsics, normalize_distortion_model

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RealCameraFrame:
    """Synchronized metric frame captured from a physical RGB-D or stereo camera."""

    rgb: NDArray[np.uint8]
    depth_m: NDArray[np.float32] | None
    aligned_depth_m: NDArray[np.float32] | None
    color_intrinsics: CameraIntrinsics | None
    depth_intrinsics: CameraIntrinsics | None
    depth_to_color_T: FloatArray | None
    timestamp_s: float
    serial: str
    camera_model: str


def rs_extrinsics_to_matrix(extrinsics: Any) -> FloatArray:
    """Convert a ``pyrealsense2`` ``extrinsics`` object (column-major rotation) to 4x4 SE(3)."""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(extrinsics.rotation, dtype=np.float64).reshape((3, 3), order="F")
    mat[:3, 3] = np.asarray(extrinsics.translation, dtype=np.float64).reshape(3)
    return mat


def rs_intrinsics_to_model(intr: Any) -> CameraIntrinsics:
    """Convert a ``pyrealsense2`` ``intrinsics`` object to :class:`CameraIntrinsics`."""
    raw_model = getattr(intr.model, "name", str(intr.model))
    model = normalize_distortion_model(raw_model)
    raw_coeffs = tuple(float(c) for c in intr.coeffs)
    if model == "pinhole":
        coeffs: tuple[float, ...] = ()
    elif model == "kannala_brandt":
        if len(raw_coeffs) == 5:
            if raw_coeffs[4] != 0.0:
                raise ValueError(f"RealSense kannala_brandt expected trailing zero 5th coeff, got {raw_coeffs}")
            coeffs = raw_coeffs[:4]
        else:
            coeffs = raw_coeffs
    else:
        coeffs = raw_coeffs
    return CameraIntrinsics(
        width=int(intr.width),
        height=int(intr.height),
        fx=float(intr.fx),
        fy=float(intr.fy),
        cx=float(intr.ppx),
        cy=float(intr.ppy),
        distortion_model=model,
        coeffs=coeffs,
    )


def _infer_realsense_model(device_name: str) -> str:
    lower = device_name.lower()
    if "d405" in lower:
        return "d405"
    if "d435" in lower:
        return "d435"
    raise ValueError(f"Unsupported RealSense device name: {device_name!r}")


class RealSenseCamera:
    """Intel RealSense D435 / D435i / D405 adapter powered by ``pyrealsense2``."""

    def __init__(
        self,
        *,
        serial: str | None = None,
        color_res: tuple[int, int] = (848, 480),
        depth_res: tuple[int, int] = (848, 480),
        fps: int = 30,
        enable_depth: bool = True,
    ) -> None:
        self.serial = serial.strip() if serial else None
        self.color_res = (int(color_res[0]), int(color_res[1]))
        self.depth_res = (int(depth_res[0]), int(depth_res[1]))
        self.fps = int(fps)
        self.enable_depth = bool(enable_depth)
        self._rs: Any = None
        self._pipeline: Any = None
        self._profile: Any = None
        self._align: Any = None
        self._depth_scale = 0.001
        self._device_name = ""
        self._active_serial = ""
        self._camera_model = "d435"

    @staticmethod
    def list_devices() -> list[dict[str, str]]:
        import pyrealsense2 as rs

        ctx = rs.context()
        out: list[dict[str, str]] = []
        for dev in ctx.query_devices():
            out.append(
                {
                    "name": str(dev.get_info(rs.camera_info.name)),
                    "serial": str(dev.get_info(rs.camera_info.serial_number)),
                    "firmware": str(dev.get_info(rs.camera_info.firmware_version)),
                }
            )
        return out

    def open(self) -> None:
        import pyrealsense2 as rs

        self._rs = rs
        ctx = rs.context()
        devices = list(ctx.query_devices())
        if not devices:
            raise RuntimeError("No Intel RealSense device detected.")
        chosen = None
        for dev in devices:
            sn = str(dev.get_info(rs.camera_info.serial_number))
            if self.serial is None or sn == self.serial:
                chosen = dev
                break
        if chosen is None:
            raise RuntimeError(f"RealSense device with serial {self.serial!r} not found.")
        self._active_serial = str(chosen.get_info(rs.camera_info.serial_number))
        self._device_name = str(chosen.get_info(rs.camera_info.name))
        self._camera_model = _infer_realsense_model(self._device_name)

        config = rs.config()
        config.enable_device(self._active_serial)
        config.enable_stream(rs.stream.color, self.color_res[0], self.color_res[1], rs.format.rgb8, self.fps)
        if self.enable_depth:
            config.enable_stream(rs.stream.depth, self.depth_res[0], self.depth_res[1], rs.format.z16, self.fps)
        pipeline = rs.pipeline()
        profile = pipeline.start(config)
        self._pipeline = pipeline
        self._profile = profile
        if self.enable_depth:
            depth_sensor = profile.get_device().first_depth_sensor()
            self._depth_scale = float(depth_sensor.get_depth_scale())
            self._align = rs.align(rs.stream.color)
        else:
            self._align = None

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            finally:
                self._pipeline = None
                self._profile = None
                self._align = None

    def __enter__(self) -> RealSenseCamera:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_calibration(self) -> CameraCalibration:
        if self._profile is None or self._rs is None:
            raise RuntimeError("RealSenseCamera is not open.")
        rs = self._rs
        color_sp = self._profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intr = rs_intrinsics_to_model(color_sp.get_intrinsics())
        streams: dict[str, CameraIntrinsics] = {"color": color_intr}
        sensor_ext: dict[str, FloatArray] = {}
        if self.enable_depth:
            depth_sp = self._profile.get_stream(rs.stream.depth).as_video_stream_profile()
            depth_intr = rs_intrinsics_to_model(depth_sp.get_intrinsics())
            streams["depth"] = depth_intr
            # RealSense get_extrinsics_to follows point-transform semantics:
            # P_color = T_depth_to_color @ P_depth.
            sensor_ext["depth_to_color"] = rs_extrinsics_to_matrix(depth_sp.get_extrinsics_to(color_sp))
        ref_stream = "left" if self._camera_model == "d405" else "color"
        if self._camera_model == "d405":
            streams = {"left": color_intr}
            if self.enable_depth:
                streams["depth"] = depth_intr
        return CameraCalibration(
            format_version=1,
            camera_model=self._camera_model,
            camera_sn=self._active_serial,
            reference_stream=ref_stream,
            intrinsics_by_stream=streams,
            sensor_extrinsics=sensor_ext,
            depth_scale_m=self._depth_scale,
            metrics={"device_name": self._device_name, "fps": self.fps},
        )

    def flush_frames(self, *, max_frames: int = 32) -> int:
        """Drain already-queued framesets without blocking so the next read_frame() is live."""
        if self._pipeline is None:
            raise RuntimeError("RealSenseCamera is not open.")
        poll_fn = getattr(self._pipeline, "poll_for_frames", None)
        if not callable(poll_fn):
            return 0
        drained = 0
        for _ in range(max(0, int(max_frames))):
            if not poll_fn():
                break
            drained += 1
        return drained

    def read_frame(self, *, align_to_color: bool = True, timeout_ms: int = 5000) -> RealCameraFrame:
        if self._pipeline is None or self._profile is None or self._rs is None:
            raise RuntimeError("RealSenseCamera is not open.")
        rs = self._rs
        frames = self._pipeline.wait_for_frames(timeout_ms)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("Missing RealSense color frame.")
        rgb = np.asanyarray(color_frame.get_data()).astype(np.uint8, copy=True)
        color_sp = self._profile.get_stream(rs.stream.color).as_video_stream_profile()
        color_intr = rs_intrinsics_to_model(color_sp.get_intrinsics())

        depth_m: NDArray[np.float32] | None = None
        aligned_depth_m: NDArray[np.float32] | None = None
        depth_intr: CameraIntrinsics | None = None
        d2c_T: FloatArray | None = None
        if self.enable_depth:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                depth_m = np.asanyarray(depth_frame.get_data()).astype(np.float32) * np.float32(self._depth_scale)
            depth_sp = self._profile.get_stream(rs.stream.depth).as_video_stream_profile()
            depth_intr = rs_intrinsics_to_model(depth_sp.get_intrinsics())
            d2c_T = rs_extrinsics_to_matrix(depth_sp.get_extrinsics_to(color_sp))
            if align_to_color and self._align is not None:
                aligned = self._align.process(frames)
                af = aligned.get_depth_frame()
                if af:
                    aligned_depth_m = np.asanyarray(af.get_data()).astype(np.float32) * np.float32(self._depth_scale)
        return RealCameraFrame(
            rgb=rgb,
            depth_m=depth_m,
            aligned_depth_m=aligned_depth_m,
            color_intrinsics=color_intr,
            depth_intrinsics=depth_intr,
            depth_to_color_T=d2c_T,
            timestamp_s=float(color_frame.get_timestamp()) * 0.001,
            serial=self._active_serial,
            camera_model=self._camera_model,
        )


def _ob_intrinsics_to_model(intr: Any, dist: Any) -> CameraIntrinsics:
    model_raw = getattr(dist, "model", "brown_conrady")
    model = normalize_distortion_model(str(model_raw))
    k1 = float(getattr(dist, "k1", 0.0))
    k2 = float(getattr(dist, "k2", 0.0))
    p1 = float(getattr(dist, "p1", 0.0))
    p2 = float(getattr(dist, "p2", 0.0))
    k3 = float(getattr(dist, "k3", 0.0))
    k4 = float(getattr(dist, "k4", 0.0))
    k5 = float(getattr(dist, "k5", 0.0))
    k6 = float(getattr(dist, "k6", 0.0))
    if model == "pinhole":
        coeffs: tuple[float, ...] = ()
    elif model == "kannala_brandt":
        if any(c != 0.0 for c in (p1, p2, k5, k6)):
            raise ValueError(f"Orbbec kannala_brandt expected zero p1/p2/k5/k6, got p1={p1}, p2={p2}, k5={k5}, k6={k6}")
        coeffs = (k1, k2, k3, k4)
    elif model in ("inverse_brown_conrady", "modified_brown_conrady"):
        if any(c != 0.0 for c in (k4, k5, k6)):
            raise ValueError(f"Orbbec {model} expected zero k4/k5/k6, got k4={k4}, k5={k5}, k6={k6}")
        coeffs = (k1, k2, p1, p2, k3)
    else:
        coeffs = (k1, k2, p1, p2, k3, k4, k5, k6)
    return CameraIntrinsics(
        width=int(intr.width),
        height=int(intr.height),
        fx=float(intr.fx),
        fy=float(intr.fy),
        cx=float(intr.cx),
        cy=float(intr.cy),
        distortion_model=model,
        coeffs=coeffs,
    )


_ORBBEC_DEPTH_SCALE_MM_TO_M = 0.001


def _orbbec_depth_scale_m(depth_frame: Any) -> float:
    raw_scale_mm = float(depth_frame.get_depth_scale())
    if not math.isfinite(raw_scale_mm) or raw_scale_mm <= 0.0:
        raise RuntimeError(f"Invalid Orbbec depth scale (mm/unit): {raw_scale_mm!r}")
    return raw_scale_mm * _ORBBEC_DEPTH_SCALE_MM_TO_M


def _configure_orbbec_logger(ob: Any) -> None:
    """Suppress Orbbec SDK default ./Log/OrbbecSDK.log.txt creation in the working directory."""
    level_enum = getattr(ob, "OBLogLevel", None)
    none_level = getattr(level_enum, "NONE", None)
    if none_level is None:
        return
    ctx_cls = getattr(ob, "Context", None)
    if ctx_cls is None:
        return
    set_file = getattr(ctx_cls, "set_logger_to_file", None)
    if callable(set_file):
        from ufactory.robots.asset_root import default_user_cache_root

        log_dir = default_user_cache_root() / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        set_file(none_level, str(log_dir))
    set_console = getattr(ctx_cls, "set_logger_to_console", None)
    if callable(set_console):
        set_console(none_level)


class OrbbecCamera:
    """Orbbec Gemini 305 adapter powered by ``pyorbbecsdk`` v2."""

    def __init__(
        self,
        *,
        serial: str | None = None,
        color_res: tuple[int, int] = (1280, 800),
        depth_res: tuple[int, int] = (1280, 800),
        fps: int = 30,
        ae_reference: int | None = 1,
    ) -> None:
        self.serial = serial.strip() if serial else None
        self.color_res = (int(color_res[0]), int(color_res[1]))
        self.depth_res = (int(depth_res[0]), int(depth_res[1]))
        self.fps = int(fps)
        self.ae_reference = None if ae_reference is None else int(ae_reference)
        self._ob: Any = None
        self._pipeline: Any = None
        self._align_filter: Any = None
        self._active_serial = ""
        self._depth_scale: float | None = None

    @staticmethod
    def list_devices() -> list[dict[str, str]]:
        import pyorbbecsdk as ob

        _configure_orbbec_logger(ob)
        ctx = ob.Context()
        dev_list = ctx.query_devices()
        out: list[dict[str, str]] = []
        for idx in range(int(dev_list.get_count())):
            info = dev_list.get_device_by_index(idx).get_device_info()
            out.append({"name": str(info.get_name()), "serial": str(info.get_serial_number())})
        return out

    def open(self) -> None:
        import pyorbbecsdk as ob

        self._ob = ob
        _configure_orbbec_logger(ob)
        ctx = ob.Context()
        dev_list = ctx.query_devices()
        count = int(dev_list.get_count())
        if count == 0:
            raise RuntimeError("No Orbbec device detected.")
        chosen = None
        for idx in range(count):
            dev = dev_list.get_device_by_index(idx)
            sn = str(dev.get_device_info().get_serial_number())
            if self.serial is None or sn == self.serial:
                chosen = dev
                self._active_serial = sn
                break
        if chosen is None:
            raise RuntimeError(f"Orbbec device with serial {self.serial!r} not found.")
        pipeline = ob.Pipeline(chosen)
        config = ob.Config()
        c_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
        c_sp = c_profiles.get_video_stream_profile(self.color_res[0], self.color_res[1], ob.OBFormat.RGB, self.fps)
        config.enable_stream(c_sp)
        d_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
        d_sp = d_profiles.get_video_stream_profile(self.depth_res[0], self.depth_res[1], ob.OBFormat.Y16, self.fps)
        config.enable_stream(d_sp)
        agg_enum = getattr(ob, "OBFrameAggregateOutputMode", None)
        full_req = getattr(agg_enum, "FULL_FRAME_REQUIRE", None)
        set_agg = getattr(config, "set_frame_aggregate_output_mode", None)
        if full_req is not None and callable(set_agg):
            set_agg(full_req)
        enable_sync = getattr(pipeline, "enable_frame_sync", None)
        if callable(enable_sync):
            try:
                enable_sync()
            except Exception:
                pass
        pipeline.start(config)
        if self.ae_reference is not None:
            prop_enum = getattr(ob, "OBPropertyID", None)
            ae_prop = getattr(prop_enum, "OB_PROP_DEVICE_AE_REFERENCE_INT", None)
            get_dev = getattr(pipeline, "get_device", None)
            if ae_prop is not None and callable(get_dev):
                try:
                    get_dev().set_int_property(ae_prop, int(self.ae_reference))
                except Exception:
                    pass
        self._pipeline = pipeline
        self._align_filter = ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
        self._depth_scale = None
        self._probe_depth_scale()

    def _probe_depth_scale(self, *, timeout_ms: int = 5000, max_attempts: int = 3) -> float | None:
        if self._pipeline is None:
            return None
        wait_fn = getattr(self._pipeline, "wait_for_frames", None)
        if not callable(wait_fn):
            return None
        for _ in range(max_attempts):
            frameset = wait_fn(timeout_ms)
            if frameset is None:
                break
            depth_frame = frameset.get_depth_frame()
            if depth_frame is not None:
                scale = _orbbec_depth_scale_m(depth_frame)
                self._depth_scale = scale
                return scale
        return None

    def close(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            finally:
                self._pipeline = None
                self._align_filter = None
                self._depth_scale = None
                self._active_serial = ""
        else:
            self._depth_scale = None
            self._active_serial = ""

    def __enter__(self) -> OrbbecCamera:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_calibration(self) -> CameraCalibration:
        if self._pipeline is None:
            raise RuntimeError("OrbbecCamera is not open.")
        if self._depth_scale is None:
            self._probe_depth_scale()
        if self._depth_scale is None:
            raise RuntimeError(
                "OrbbecCamera depth scale is unknown until a valid depth frame is received; "
                "verify the depth stream before exporting calibration."
            )
        param = self._pipeline.get_camera_param()
        left_intr = _ob_intrinsics_to_model(param.rgb_intrinsic, param.rgb_distortion)
        streams: dict[str, CameraIntrinsics] = {"left": left_intr}
        if getattr(param, "depth_intrinsic", None) is not None and getattr(param, "depth_distortion", None) is not None:
            streams["depth"] = _ob_intrinsics_to_model(param.depth_intrinsic, param.depth_distortion)
        return CameraCalibration(
            format_version=1,
            camera_model="gemini_305",
            camera_sn=self._active_serial,
            reference_stream="left",
            intrinsics_by_stream=streams,
            depth_scale_m=self._depth_scale,
            metrics={"fps": self.fps},
        )

    def flush_frames(self, *, max_frames: int = 32) -> int:
        """Drain pyorbbecsdk's internal FIFO buffer non-blockingly so the next read_frame() is live."""
        if self._pipeline is None:
            raise RuntimeError("OrbbecCamera is not open.")
        drained = 0
        for _ in range(max(0, int(max_frames))):
            if self._pipeline.wait_for_frames(0) is None:
                break
            drained += 1
        return drained

    def read_frame(self, *, align_to_color: bool = True, timeout_ms: int = 5000) -> RealCameraFrame:
        if self._pipeline is None:
            raise RuntimeError("OrbbecCamera is not open.")
        deadline = time.monotonic() + max(0.05, float(timeout_ms) / 1000.0)
        frameset = None
        color_frame = None
        depth_frame = None
        for _ in range(5):
            remaining_ms = max(1, int(round((deadline - time.monotonic()) * 1000.0)))
            cand = self._pipeline.wait_for_frames(min(int(timeout_ms), remaining_ms))
            if cand is None:
                continue
            frameset = cand
            cf = cand.get_color_frame()
            df = cand.get_depth_frame()
            if cf is not None:
                color_frame = cf
                depth_frame = df
                if df is not None:
                    break
            if time.monotonic() >= deadline:
                break
        if frameset is None:
            raise RuntimeError("Timed out waiting for Orbbec frames.")
        if color_frame is None:
            raise RuntimeError("Missing Orbbec color frame.")
        w, h = int(color_frame.get_width()), int(color_frame.get_height())
        rgb = np.frombuffer(color_frame.get_data(), dtype=np.uint8).reshape(h, w, 3).copy()
        depth_m: NDArray[np.float32] | None = None
        if depth_frame is not None:
            self._depth_scale = _orbbec_depth_scale_m(depth_frame)
            dw, dh = int(depth_frame.get_width()), int(depth_frame.get_height())
            depth_m = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape(dh, dw).astype(
                np.float32
            ) * np.float32(self._depth_scale)
        aligned_depth_m: NDArray[np.float32] | None = None
        if align_to_color and self._align_filter is not None and depth_frame is not None:
            aligned_fs = self._align_filter.process(frameset)
            if aligned_fs is not None and not hasattr(aligned_fs, "get_depth_frame"):
                as_fs = getattr(aligned_fs, "as_frame_set", None)
                aligned_fs = as_fs() if callable(as_fs) else None
            af = aligned_fs.get_depth_frame() if aligned_fs is not None else None
            if af is not None:
                aw, ah = int(af.get_width()), int(af.get_height())
                af_scale_m = _orbbec_depth_scale_m(af)
                aligned_depth_m = np.frombuffer(af.get_data(), dtype=np.uint16).reshape(ah, aw).astype(
                    np.float32
                ) * np.float32(af_scale_m)
        param = self._pipeline.get_camera_param()
        color_intr = _ob_intrinsics_to_model(param.rgb_intrinsic, param.rgb_distortion)
        depth_intr = _ob_intrinsics_to_model(param.depth_intrinsic, param.depth_distortion)
        return RealCameraFrame(
            rgb=rgb,
            depth_m=depth_m,
            aligned_depth_m=aligned_depth_m,
            color_intrinsics=color_intr,
            depth_intrinsics=depth_intr,
            depth_to_color_T=None,
            timestamp_s=float(time.monotonic()),
            serial=self._active_serial,
            camera_model="gemini_305",
        )


class ZedCamera:
    """Stereolabs ZED X Nano adapter powered by ``pyzed.sl``."""

    def __init__(
        self,
        *,
        serial: int | None = None,
        fps: int = 30,
    ) -> None:
        self.serial = serial
        self.fps = int(fps)
        self._sl: Any = None
        self._cam: Any = None
        self._active_serial = ""

    @staticmethod
    def list_devices() -> list[dict[str, str]]:
        import pyzed.sl as sl

        out: list[dict[str, str]] = []
        for dev in sl.Camera.get_device_list():
            out.append({"name": str(dev.camera_model), "serial": str(dev.serial_number)})
        return out

    def open(self) -> None:
        import pyzed.sl as sl

        self._sl = sl
        init_params = sl.InitParameters()
        init_params.camera_fps = self.fps
        init_params.coordinate_units = sl.UNIT.METER
        init_params.depth_mode = sl.DEPTH_MODE.NEURAL
        if self.serial is not None:
            init_params.set_from_serial_number(int(self.serial))
        cam = sl.Camera()
        status = cam.open(init_params)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Failed to open ZED camera: {status}")
        self._cam = cam
        self._active_serial = str(cam.get_camera_information().serial_number)

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.close()
            finally:
                self._cam = None

    def __enter__(self) -> ZedCamera:
        self.open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def get_calibration(self) -> CameraCalibration:
        if self._cam is None:
            raise RuntimeError("ZedCamera is not open.")
        info = self._cam.get_camera_information()
        cfg = info.camera_configuration
        left = cfg.calibration_parameters.left_cam
        left_intr = CameraIntrinsics(
            width=int(cfg.resolution.width),
            height=int(cfg.resolution.height),
            fx=float(left.fx),
            fy=float(left.fy),
            cx=float(left.cx),
            cy=float(left.cy),
            distortion_model="pinhole",
            coeffs=(),
        )
        return CameraCalibration(
            format_version=1,
            camera_model="zed_x_nano",
            camera_sn=self._active_serial,
            reference_stream="left",
            intrinsics_by_stream={"left": left_intr},
            depth_scale_m=1.0,
            metrics={"fps": self.fps},
        )

    def read_frame(self) -> RealCameraFrame:
        if self._cam is None or self._sl is None:
            raise RuntimeError("ZedCamera is not open.")
        sl = self._sl
        if self._cam.grab() != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError("ZED grab() failed.")
        image = sl.Mat()
        depth = sl.Mat()
        self._cam.retrieve_image(image, sl.VIEW.LEFT)
        self._cam.retrieve_measure(depth, sl.MEASURE.DEPTH)
        rgba = np.asarray(image.get_data(), dtype=np.uint8)
        rgb = rgba[..., :3].copy()
        if rgba.shape[-1] == 4:
            # ZED returns BGRA in CPU Mat.
            rgb = rgba[..., 2::-1].copy()
        depth_m = np.asarray(depth.get_data(), dtype=np.float32).copy()
        intr = self.get_calibration().stream_intrinsics("left")
        return RealCameraFrame(
            rgb=rgb,
            depth_m=depth_m,
            aligned_depth_m=depth_m,
            color_intrinsics=intr,
            depth_intrinsics=intr,
            depth_to_color_T=np.eye(4, dtype=np.float64),
            timestamp_s=float(time.monotonic()),
            serial=self._active_serial,
            camera_model="zed_x_nano",
        )

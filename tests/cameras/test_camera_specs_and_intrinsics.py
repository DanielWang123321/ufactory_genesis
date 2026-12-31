"""CPU unit tests for ufactory.cameras and mocked ufactory.hardware.cameras adapters."""

from __future__ import annotations

import math
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from ufactory.cameras import (
    CAMERA_OPTICAL_SPECS,
    T_CV_TO_GL,
    T_CV_TO_ROBOTICS,
    CameraCalibration,
    CameraIntrinsics,
    compute_flange_to_optical_cv,
    compute_link_to_frame_transform,
    compute_rectify_maps,
    cv_to_genesis_camera_offset,
    cv_to_genesis_depth_sensor_offset,
    deproject_pixels,
    evaluate_corner_reprojection,
    evaluate_depth_plane_error,
    from_opengl_intrinsics,
    genesis_pinhole_intrinsics,
    genesis_vfov_from_intrinsics,
    get_camera_optical_spec,
    get_stream_spec,
    load_camera_calibration,
    matrix_to_rpy,
    nominal_intrinsics_for,
    normalize_distortion_model,
    project_points,
    rectify_depth,
    rectify_rgb,
    render_alignment_panel,
    reproject_sim_to_real,
    resolve_camera_name,
    resolve_stream_extrinsic,
    resolve_stream_name,
    rpy_to_matrix,
    save_camera_calibration,
    stereo_valid_depth_mask,
    supported_cameras,
    validate_se3,
)
from ufactory.hardware.cameras import (
    OrbbecCamera,
    RealSenseCamera,
    ZedCamera,
    rs_extrinsics_to_matrix,
    rs_intrinsics_to_model,
)
from ufactory.robots.assembly import compose_robot_urdf
from ufactory.simulation.cameras import apply_stereo_depth_model, resolve_wrist_camera_mount


def test_specs_aliases_and_resolutions() -> None:
    assert supported_cameras() == ("d435", "d405", "gemini_305", "zed_x_nano")
    assert resolve_camera_name("D435I") == "d435"
    assert resolve_camera_name("zed-nano-x") == "zed_x_nano"
    assert get_camera_optical_spec("d435i").primary_optical_frame == "d435_color_optical_frame"
    assert resolve_stream_name("d435", "rgb") == "color"
    assert resolve_stream_name("d435", "infra1") == "depth"
    assert resolve_stream_name("d405", "color") == "left"
    assert resolve_stream_name("gemini_305", "depth") == "left"
    assert get_stream_spec("gemini_305", "left").resolution_spec((1280, 720)).res == (1280, 720)
    assert resolve_stream_name("zed_x_nano", "rgb") == "left"
    with pytest.raises(KeyError):
        resolve_camera_name("unknown_cam")
    with pytest.raises(KeyError):
        resolve_stream_name("d435", "thermal")
    with pytest.raises(ValueError, match="Unsupported resolution"):
        get_stream_spec("d435", "color").resolution_spec((100, 100))

    intr_sq = nominal_intrinsics_for("d435", stream="color", res=(848, 480), square_pixels=True)
    intr_ns = nominal_intrinsics_for("d435", stream="color", res=(848, 480), square_pixels=False)
    assert intr_sq.fx == pytest.approx(intr_sq.fy)
    assert intr_ns.hfov_deg == pytest.approx(69.8, abs=0.05)
    assert intr_ns.vfov_deg == pytest.approx(43.1, abs=0.05)


def test_urdf_chain_matches_mujoco_fk_including_ft_sensor() -> None:
    mujoco = pytest.importorskip("mujoco")

    for cam, ft in (
        ("d435", None),
        ("d405", None),
        ("gemini_305", None),
        ("zed_x_nano", None),
        ("d435", "ft_sensor_ai1500"),
    ):
        urdf = compose_robot_urdf("xarm6", "gripper_g2", accessory=cam, ft_sensor=ft)
        spec = mujoco.MjSpec.from_file(urdf)
        spec.compiler.fusestatic = False
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)

        def _body_T(name: str, _m: Any = model, _d: Any = data) -> np.ndarray:
            bid = int(mujoco.mj_name2id(_m, mujoco.mjtObj.mjOBJ_BODY, name))
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = np.asarray(_d.xmat[bid], dtype=np.float64).reshape(3, 3)
            mat[:3, 3] = np.asarray(_d.xpos[bid], dtype=np.float64)
            return mat

        t_flange = _body_T("link6")
        for stream_key, stream_spec in CAMERA_OPTICAL_SPECS[cam].streams.items():
            t_mj = np.linalg.inv(t_flange) @ _body_T(stream_spec.urdf_frame)
            t_xml = compute_flange_to_optical_cv(urdf, "link6", cam, stream=stream_key)
            np.testing.assert_allclose(t_xml, t_mj, atol=1e-9)

        # Verify pure XML agrees with part URDF stream offsets.
        t_body_opt = compute_link_to_frame_transform(
            urdf, f"{cam}_body", CAMERA_OPTICAL_SPECS[cam].primary_optical_frame
        )
        primary = CAMERA_OPTICAL_SPECS[cam].streams[CAMERA_OPTICAL_SPECS[cam].default_rgb_stream]
        np.testing.assert_allclose(t_body_opt[:3, 3], primary.body_xyz_m, atol=1e-9)


def test_frame_conversions_and_se3_validation() -> None:
    rot = rpy_to_matrix(0.15, -0.35, 1.1)
    assert rpy_to_matrix(*matrix_to_rpy(rot)).shape == (3, 3)
    np.testing.assert_allclose(rpy_to_matrix(*matrix_to_rpy(rot)), rot, atol=1e-12)
    # Gimbal lock branch
    rot_g = rpy_to_matrix(0.2, math.pi / 2.0, 0.0)
    np.testing.assert_allclose(rpy_to_matrix(*matrix_to_rpy(rot_g)), rot_g, atol=1e-8)

    assert np.linalg.det(T_CV_TO_GL[:3, :3]) == pytest.approx(1.0)
    assert np.linalg.det(T_CV_TO_ROBOTICS[:3, :3]) == pytest.approx(1.0)
    t_fc = np.eye(4, dtype=np.float64)
    t_fc[:3, :3] = rot
    t_fc[:3, 3] = [0.0675, -0.0325, 0.023755]
    t_gl = cv_to_genesis_camera_offset(t_fc)
    t_rob = cv_to_genesis_depth_sensor_offset(t_fc)
    # Robotics +X forward must match OpenCV +Z forward; +Y left == -X_cv; +Z up == -Y_cv.
    np.testing.assert_allclose(t_rob[:3, 0], t_fc[:3, 2], atol=1e-12)
    np.testing.assert_allclose(t_rob[:3, 1], -t_fc[:3, 0], atol=1e-12)
    np.testing.assert_allclose(t_rob[:3, 2], -t_fc[:3, 1], atol=1e-12)
    # OpenGL -Z forward must match OpenCV +Z forward.
    np.testing.assert_allclose(-t_gl[:3, 2], t_fc[:3, 2], atol=1e-12)

    with pytest.raises(ValueError, match="shape"):
        validate_se3(np.eye(3))
    bad_rot = np.eye(4)
    bad_rot[0, 0] = 2.0
    with pytest.raises(ValueError, match="orthonormal"):
        validate_se3(bad_rot)


def test_urdf_non_fixed_joint_rejection(tmp_path: Path) -> None:
    urdf = tmp_path / "rev.urdf"
    root = ET.Element("robot", {"name": "r"})
    ET.SubElement(root, "link", {"name": "a"})
    ET.SubElement(root, "link", {"name": "b"})
    j = ET.SubElement(root, "joint", {"name": "j", "type": "revolute"})
    ET.SubElement(j, "parent", {"link": "a"})
    ET.SubElement(j, "child", {"link": "b"})
    urdf.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    with pytest.raises(ValueError, match="non-fixed"):
        compute_link_to_frame_transform(urdf, "a", "b")
    with pytest.raises(KeyError):
        compute_link_to_frame_transform(urdf, "missing", "b")


@pytest.mark.parametrize(
    ("model", "coeffs"),
    [
        ("pinhole", ()),
        ("brown_conrady", (-0.12, 0.04, 0.001, -0.002, 0.01)),
        # Real Orbbec Gemini 305 8-coeff rational polynomial coefficients.
        (
            "brown_conrady",
            (-1.096584, 0.573371, -0.000109, -0.000598, -0.086366, -1.077780, 0.547999, -0.076572),
        ),
        ("inverse_brown_conrady", (-0.08, 0.03, 0.0005, -0.0004, 0.005)),
        ("kannala_brandt", (0.04, -0.01, 0.002, -0.0005)),
    ],
)
def test_project_deproject_roundtrip_all_models(model: str, coeffs: tuple[float, ...]) -> None:
    intr = CameraIntrinsics(1280, 800, 612.5, 612.7, 633.2, 399.8, distortion_model=model, coeffs=coeffs)
    rng = np.random.default_rng(42)
    # Stay inside safe central/mid FOV so rational distortion stays invertible.
    pts = np.column_stack(
        [
            rng.uniform(-0.35, 0.35, size=64),
            rng.uniform(-0.22, 0.22, size=64),
            rng.uniform(0.4, 1.2, size=64),
        ]
    )
    uv = project_points(pts, intr)
    assert np.all(np.isfinite(uv))
    recovered = deproject_pixels(uv, pts[:, 2], intr)
    np.testing.assert_allclose(recovered, pts, atol=1e-6)


def test_intrinsics_opengl_half_pixel_and_rectify() -> None:
    assert normalize_distortion_model("OBCameraDistortionModel.BROWN_CONRADY_K6") == "brown_conrady"
    assert normalize_distortion_model("distortion.inverse_brown_conrady") == "inverse_brown_conrady"
    assert normalize_distortion_model("none") == "pinhole"

    canon = genesis_pinhole_intrinsics(848, 480, 43.1)
    assert canon.to_opengl_principal_point() == pytest.approx((424.0, 240.0))
    assert genesis_vfov_from_intrinsics(canon) == pytest.approx(43.1, abs=1e-9)
    roundtrip = from_opengl_intrinsics(848, 480, canon.fx, canon.fy, 424.0, 240.0)
    assert roundtrip == canon
    scaled = canon.scaled(424, 240)
    assert scaled.hfov_deg == pytest.approx(canon.hfov_deg, abs=1e-9)
    assert scaled.cx == pytest.approx(211.5, abs=1e-9)

    # Distorted source -> pinhole rectify preserves exact step edge in depth via INTER_NEAREST.
    cv2 = pytest.importorskip("cv2")  # noqa: F841
    src = CameraIntrinsics(
        160,
        120,
        110.0,
        110.5,
        84.0,
        56.0,
        distortion_model="inverse_brown_conrady",
        coeffs=(-0.05, 0.01, 0.0, 0.0, 0.0),
    )
    dst = genesis_pinhole_intrinsics(160, 120, src.vfov_deg)
    maps = compute_rectify_maps(src, dst)
    assert maps.valid_mask.mean() > 0.7

    rgb = np.full((120, 160, 3), 120, dtype=np.uint8)
    remapped_rgb = rectify_rgb(rgb, maps)
    assert remapped_rgb.shape == rgb.shape

    depth = np.where(np.arange(160)[None, :] < 80, 0.4, 1.2).astype(np.float32)
    depth = np.broadcast_to(depth, (120, 160)).copy()
    remapped_depth = rectify_depth(depth, maps, invalid_value=0.0)
    unique_vals = set(np.unique(remapped_depth).tolist())
    assert unique_vals <= {0.0, float(np.float32(0.4)), float(np.float32(1.2))}

    reproj = reproject_sim_to_real(rgb, dst, src, is_depth=False)
    assert reproj.shape == rgb.shape
    reproj_d = reproject_sim_to_real(depth, dst, src, is_depth=True)
    assert reproj_d.dtype == np.float32


def test_stereo_valid_depth_mask_and_model() -> None:
    intr = genesis_pinhole_intrinsics(848, 480, 43.1)
    # At Z = 0.30 m with fx ~ 609 and B = 0.05 m, left blind zone is u < 101.5 px.
    depth = np.full((480, 848), 0.30, dtype=np.float32)
    mask = stereo_valid_depth_mask(depth, intr, baseline_m=0.050, min_z_m=0.105, max_z_m=3.0, max_disparity_px=128.0)
    assert not bool(mask[240, 50])
    assert bool(mask[240, 200])

    # D435 fingers at Z = 0.15 m are completely below effective MinZ (~0.238 m @ 128 px disparity).
    close = np.full((480, 848), 0.15, dtype=np.float32)
    masked = apply_stereo_depth_model(close, "d435", intr)
    assert float(np.max(masked)) == 0.0


def test_calibration_yaml_roundtrip_and_camera_tool_import(tmp_path: Path) -> None:
    t_fc = np.eye(4, dtype=np.float64)
    t_fc[:3, :3] = rpy_to_matrix(0.004, 0.003, math.pi / 2.0)
    t_fc[:3, 3] = [0.0655, -0.0358, 0.0249]
    t_d2c = np.eye(4, dtype=np.float64)
    t_d2c[:3, 3] = [0.015, 0.0, 0.0]

    calib = CameraCalibration(
        format_version=1,
        camera_model="d435",
        camera_sn="147122076712",
        robot_key="xarm6_1305",
        robot_sn="XI130504L56A13",
        mount="camera_stand",
        reference_stream="color",
        intrinsics_by_stream={
            "color": genesis_pinhole_intrinsics(848, 480, 43.18),
            "depth": genesis_pinhole_intrinsics(848, 480, 59.38),
        },
        sensor_extrinsics={"depth_to_color": t_d2c},
        t_flange_optical_cv=t_fc,
        depth_scale_m=0.001,
        metrics={"test": True},
    )
    out = save_camera_calibration(tmp_path / "calib.yaml", calib)
    loaded = load_camera_calibration(
        out, expected_camera="d435i", expected_serial="147122076712", expected_robot_sn="XI130504L56A13"
    )
    assert loaded.camera_sn == "147122076712"
    np.testing.assert_allclose(loaded.t_flange_optical_cv, t_fc, atol=1e-12)  # type: ignore[arg-type]

    # Resolve depth from color-referenced calibration using RealSense point-transform semantics
    # (P_color = T_depth_to_color @ P_depth  =>  T_flange_depth = T_flange_color @ T_depth_to_color).
    nom_color = np.eye(4, dtype=np.float64)
    nom_depth = np.eye(4, dtype=np.float64)
    nom_depth[:3, 3] = [0.015, 0.0, 0.0]
    t_depth = resolve_stream_extrinsic(loaded, "depth", {"color": nom_color, "depth": nom_depth})
    np.testing.assert_allclose(t_depth, t_fc @ t_d2c, atol=1e-12)
    p_depth = np.array([0.05, -0.02, 0.40, 1.0], dtype=np.float64)
    p_color = t_d2c @ p_depth
    np.testing.assert_allclose(t_depth @ p_depth, t_fc @ p_color, atol=1e-12)

    # Reverse key (color_to_depth = inv(depth_to_color)) must yield the exact same transform.
    calib_rev = CameraCalibration(
        format_version=1,
        camera_model="d435",
        camera_sn="147122076712",
        reference_stream="color",
        sensor_extrinsics={"color_to_depth": np.linalg.inv(t_d2c)},
        t_flange_optical_cv=t_fc,
    )
    t_depth_rev = resolve_stream_extrinsic(calib_rev, "depth", {"color": nom_color, "depth": nom_depth})
    np.testing.assert_allclose(t_depth_rev, t_depth, atol=1e-12)

    # Missing robot_sn is rejected when require_robot_sn=True.
    calib_no_rsn = CameraCalibration(
        format_version=1,
        camera_model="d435",
        camera_sn="147122076712",
        robot_sn=None,
        reference_stream="color",
        t_flange_optical_cv=t_fc,
    )
    no_rsn_path = save_camera_calibration(tmp_path / "calib_no_rsn.yaml", calib_no_rsn)
    with pytest.raises(ValueError, match="missing required robot_sn"):
        load_camera_calibration(no_rsn_path, expected_robot_sn="XI130504L56A13", require_robot_sn=True)

    with pytest.raises(ValueError, match="camera serial"):
        load_camera_calibration(out, expected_serial="000000")

    # Synthetic camera_tool eye_in_hand YAML compatibility.
    ct_path = tmp_path / "eye_in_hand.yaml"
    ct_path.write_text(
        yaml.safe_dump(
            {
                "calibration_mode": "eye_in_hand",
                "robot_model": "xarm6",
                "camera": {
                    "name": "RealSense D435I",
                    "model": "pinhole",
                    "serial": "109622071268",
                    "width": 1280,
                    "height": 720,
                    "camera_frame": "color_optical_frame",
                    "sdk_depth_unit_m": 0.001,
                    "depth_scale_correction": 1.0,
                    "K": [[911.7, 0.0, 636.0], [0.0, 911.9, 356.5], [0.0, 0.0, 1.0]],
                    "distortion": [0.0, 0.0, 0.0, 0.0, 0.0],
                },
                "extrinsics": {"X_flange_cam": t_fc.tolist()},
                "metrics": {"reprojection_rms_px": 0.96},
            }
        ),
        encoding="utf-8",
    )
    ct = load_camera_calibration(ct_path, expected_camera="d435")
    assert ct.camera_sn == "109622071268"
    assert ct.reference_stream == "color"
    np.testing.assert_allclose(ct.t_flange_optical_cv, t_fc, atol=1e-12)  # type: ignore[arg-type]

    urdf = compose_robot_urdf("xarm6", "gripper_g2", accessory="d435")
    mount = resolve_wrist_camera_mount(urdf, "d435", stream="color", res=(848, 480), calibration=loaded)
    assert mount.res == (848, 480)
    np.testing.assert_allclose(mount.offset_T_cv, t_fc, atol=1e-12)

    # Cross-check factory D435 depth_to_color translation against composed URDF optical frames.
    nom_c_urdf = compute_flange_to_optical_cv(urdf, "link6", "d435", stream="color")
    nom_d_urdf = compute_flange_to_optical_cv(urdf, "link6", "d435", stream="depth")
    factory_d2c = np.eye(4, dtype=np.float64)
    factory_d2c[:3, 3] = [0.015118332579731941, -0.0001827167288865894, 2.604026667540893e-05]
    calib_factory = CameraCalibration(
        format_version=1,
        camera_model="d435",
        camera_sn="147122076712",
        reference_stream="color",
        sensor_extrinsics={"depth_to_color": factory_d2c},
        t_flange_optical_cv=nom_c_urdf,
    )
    resolved_d = resolve_stream_extrinsic(calib_factory, "depth", {"color": nom_c_urdf, "depth": nom_d_urdf})
    assert float(np.linalg.norm(resolved_d[:3, 3] - nom_d_urdf[:3, 3])) < 0.0005


def test_alignment_metrics_and_panel() -> None:
    intr = genesis_pinhole_intrinsics(320, 240, 50.0)
    t_bo = np.eye(4, dtype=np.float64)
    t_bo[:3, :3] = np.diag([1.0, -1.0, -1.0])
    t_bo[:3, 3] = [0.0, 0.0, 0.5]
    pts_base = np.array([[-0.05, -0.05, 0.0], [0.05, -0.05, 0.0], [0.05, 0.05, 0.0], [-0.05, 0.05, 0.0]])
    t_ob = np.linalg.inv(t_bo)
    pts_cam = pts_base @ t_ob[:3, :3].T + t_ob[:3, 3]
    corners = project_points(pts_cam, intr)
    rmse, max_e, _ = evaluate_corner_reprojection(corners, pts_base, t_bo, intr)
    assert rmse < 1e-9 and max_e < 1e-9

    depth = np.full((240, 320), 0.502, dtype=np.float32)
    stats = evaluate_depth_plane_error(depth, t_bo, intr, expected_z_m=0.0)
    assert stats["median_err_mm"] == pytest.approx(-2.0, abs=1e-3)

    pytest.importorskip("cv2")
    rgb = np.full((240, 320, 3), 100, dtype=np.uint8)
    panel4 = render_alignment_panel(rgb, rgb, real_corners=corners, sim_corners=corners)
    assert panel4.shape == (480, 640, 3)
    panel6 = render_alignment_panel(rgb, rgb, real_depth_m=depth, sim_depth_m=depth)
    assert panel6.shape == (720, 640, 3)


def test_hardware_camera_adapters_with_mocked_sdks(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Verify column-major rotation transpose matches librealsense specification.
    rot_true = rpy_to_matrix(0.01, -0.02, 0.03)
    fake_ext = types.SimpleNamespace(rotation=rot_true.T.ravel().tolist(), translation=[0.015, -0.0002, 0.0001])
    mat = rs_extrinsics_to_matrix(fake_ext)
    np.testing.assert_allclose(mat[:3, :3], rot_true, atol=1e-12)
    np.testing.assert_allclose(mat[:3, 3], [0.015, -0.0002, 0.0001], atol=1e-12)

    fake_intr = types.SimpleNamespace(
        width=848,
        height=480,
        fx=607.0,
        fy=607.5,
        ppx=421.0,
        ppy=238.0,
        model=types.SimpleNamespace(name="inverse_brown_conrady"),
        coeffs=[0.0, 0.0, 0.0, 0.0, 0.0],
    )
    intr_model = rs_intrinsics_to_model(fake_intr)
    assert intr_model.distortion_model == "pinhole"

    # 2. Mock pyrealsense2 pipeline end-to-end.
    fake_rs: Any = types.ModuleType("pyrealsense2")
    fake_rs.camera_info = types.SimpleNamespace(name="name", serial_number="sn", firmware_version="fw")
    fake_rs.stream = types.SimpleNamespace(color="color", depth="depth")
    fake_rs.format = types.SimpleNamespace(rgb8="rgb8", z16="z16")

    class _FakeDev:
        def get_info(self, k: str) -> str:
            return {"name": "Intel RealSense D435", "sn": "147122076712", "fw": "5.17"}[k]

        def first_depth_sensor(self) -> Any:
            return types.SimpleNamespace(get_depth_scale=lambda: 0.001)

    class _FakeSP:
        def as_video_stream_profile(self) -> Any:
            return self

        def get_intrinsics(self) -> Any:
            return fake_intr

        def get_extrinsics_to(self, _other: Any) -> Any:
            return fake_ext

    class _FakeFrame:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def get_data(self) -> np.ndarray:
            return self._arr

        def get_timestamp(self) -> float:
            return 1234.0

    class _FakeFrameset:
        def get_color_frame(self) -> Any:
            return _FakeFrame(np.zeros((480, 848, 3), dtype=np.uint8))

        def get_depth_frame(self) -> Any:
            return _FakeFrame(np.full((480, 848), 500, dtype=np.uint16))

    class _FakeProfile:
        def get_device(self) -> Any:
            return _FakeDev()

        def get_stream(self, _s: str) -> Any:
            return _FakeSP()

    class _FakePipeline:
        def start(self, _cfg: Any) -> Any:
            return _FakeProfile()

        def wait_for_frames(self, _timeout: int) -> Any:
            return _FakeFrameset()

        def stop(self) -> None:
            return None

    fake_rs.context = lambda: types.SimpleNamespace(query_devices=lambda: [_FakeDev()])
    fake_rs.config = lambda: types.SimpleNamespace(enable_device=lambda *_: None, enable_stream=lambda *_: None)
    fake_rs.pipeline = _FakePipeline
    fake_rs.align = lambda _s: types.SimpleNamespace(process=lambda fs: fs)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)

    assert RealSenseCamera.list_devices()[0]["serial"] == "147122076712"
    with RealSenseCamera(serial="147122076712") as cam:
        prof = cam.get_calibration()
        assert prof.camera_model == "d435"
        assert "depth_to_color" in prof.sensor_extrinsics
        frame = cam.read_frame(align_to_color=True)
        assert frame.rgb.shape == (480, 848, 3)
        assert frame.aligned_depth_m is not None and float(frame.aligned_depth_m[0, 0]) == pytest.approx(0.5)

    # 3. Mock pyorbbecsdk end-to-end.
    fake_ob: Any = types.ModuleType("pyorbbecsdk")
    fake_ob.OBSensorType = types.SimpleNamespace(COLOR_SENSOR="c", DEPTH_SENSOR="d")
    fake_ob.OBFormat = types.SimpleNamespace(RGB="rgb", Y16="y16")
    fake_ob.OBStreamType = types.SimpleNamespace(COLOR_STREAM="c")
    ob_intr = types.SimpleNamespace(width=1280, height=800, fx=612.5, fy=612.7, cx=633.2, cy=399.8)
    ob_dist = types.SimpleNamespace(
        k1=-1.09,
        k2=0.57,
        p1=0.0,
        p2=0.0,
        k3=-0.08,
        k4=-1.07,
        k5=0.54,
        k6=-0.07,
        model="OBCameraDistortionModel.BROWN_CONRADY_K6",
    )

    class _ObFrame:
        # pyorbbecsdk get_depth_scale() returns millimeters per raw uint16 unit (e.g. 0.1 mm -> 0.0001 m).
        def __init__(self, w: int, h: int, buf: bytes, scale: float = 0.1) -> None:
            self._w, self._h, self._buf, self._scale = w, h, buf, scale

        def get_width(self) -> int:
            return self._w

        def get_height(self) -> int:
            return self._h

        def get_data(self) -> bytes:
            return self._buf

        def get_depth_scale(self) -> float:
            return self._scale

    class _ObFrameset:
        def get_color_frame(self) -> Any:
            return _ObFrame(1280, 800, bytes(1280 * 800 * 3))

        def get_depth_frame(self) -> Any:
            return _ObFrame(1280, 800, np.full((800, 1280), 3000, dtype=np.uint16).tobytes())

    class _ObPipeline:
        def __init__(self, _dev: Any) -> None:
            pass

        def get_stream_profile_list(self, _t: str) -> Any:
            return types.SimpleNamespace(get_video_stream_profile=lambda *a: object())

        def start(self, _c: Any) -> None:
            pass

        def stop(self) -> None:
            pass

        def wait_for_frames(self, _t: int) -> Any:
            return _ObFrameset()

        def get_camera_param(self) -> Any:
            return types.SimpleNamespace(
                rgb_intrinsic=ob_intr,
                rgb_distortion=ob_dist,
                depth_intrinsic=ob_intr,
                depth_distortion=ob_dist,
            )

    ob_info = types.SimpleNamespace(get_name=lambda: "Gemini 305", get_serial_number=lambda: "CV2C861000RV")
    ob_dev = types.SimpleNamespace(get_device_info=lambda: ob_info)
    ob_list = types.SimpleNamespace(get_count=lambda: 1, get_device_by_index=lambda _i: ob_dev)
    fake_ob.Context = lambda: types.SimpleNamespace(query_devices=lambda: ob_list)
    fake_ob.Pipeline = _ObPipeline
    fake_ob.Config = lambda: types.SimpleNamespace(enable_stream=lambda *_: None)
    fake_ob.AlignFilter = lambda align_to_stream: types.SimpleNamespace(process=lambda fs: fs)
    monkeypatch.setitem(sys.modules, "pyorbbecsdk", fake_ob)

    assert OrbbecCamera.list_devices()[0]["serial"] == "CV2C861000RV"
    with OrbbecCamera(serial="CV2C861000RV") as ob_cam:
        ob_prof = ob_cam.get_calibration()
        assert ob_prof.camera_model == "gemini_305"
        ob_frame = ob_cam.read_frame()
        assert ob_frame.depth_m is not None and float(ob_frame.depth_m[0, 0]) == pytest.approx(0.3, abs=1e-4)
        assert ob_frame.aligned_depth_m is not None and float(ob_frame.aligned_depth_m[0, 0]) == pytest.approx(
            0.3, abs=1e-4
        )
        assert ob_cam.get_calibration().depth_scale_m == pytest.approx(0.0001, abs=1e-9)

    # 4. Mock pyzed.sl end-to-end.
    fake_zed_pkg: Any = types.ModuleType("pyzed")
    fake_sl: Any = types.ModuleType("pyzed.sl")
    fake_sl.UNIT = types.SimpleNamespace(METER="m")
    fake_sl.DEPTH_MODE = types.SimpleNamespace(NEURAL="neural")
    fake_sl.ERROR_CODE = types.SimpleNamespace(SUCCESS="ok")
    fake_sl.VIEW = types.SimpleNamespace(LEFT="left")
    fake_sl.MEASURE = types.SimpleNamespace(DEPTH="depth")

    class _FakeMat:
        def __init__(self) -> None:
            self._data: np.ndarray = np.zeros((1, 1), dtype=np.float32)

        def get_data(self) -> np.ndarray:
            return self._data

    class _FakeZedCam:
        @staticmethod
        def get_device_list() -> list[Any]:
            return [types.SimpleNamespace(camera_model="ZED X Nano", serial_number=42)]

        def open(self, _p: Any) -> str:
            return "ok"

        def close(self) -> None:
            pass

        def get_camera_information(self) -> Any:
            left = types.SimpleNamespace(fx=450.0, fy=450.0, cx=479.5, cy=299.5)
            cfg = types.SimpleNamespace(
                resolution=types.SimpleNamespace(width=960, height=600),
                calibration_parameters=types.SimpleNamespace(left_cam=left),
            )
            return types.SimpleNamespace(serial_number=42, camera_configuration=cfg)

        def grab(self) -> str:
            return "ok"

        def retrieve_image(self, mat: _FakeMat, _v: str) -> None:
            mat._data = np.zeros((600, 960, 4), dtype=np.uint8)

        def retrieve_measure(self, mat: _FakeMat, _m: str) -> None:
            mat._data = np.full((600, 960), 0.4, dtype=np.float32)

    fake_sl.Mat = _FakeMat
    fake_sl.InitParameters = lambda: types.SimpleNamespace(set_from_serial_number=lambda *_: None)
    fake_sl.Camera = _FakeZedCam
    fake_zed_pkg.sl = fake_sl
    monkeypatch.setitem(sys.modules, "pyzed", fake_zed_pkg)
    monkeypatch.setitem(sys.modules, "pyzed.sl", fake_sl)

    assert ZedCamera.list_devices()[0]["serial"] == "42"
    with ZedCamera(serial=42) as z_cam:
        z_prof = z_cam.get_calibration()
        assert z_prof.camera_model == "zed_x_nano"
        z_frame = z_cam.read_frame()
        assert z_frame.rgb.shape == (600, 960, 3)
        assert z_frame.depth_m is not None and float(z_frame.depth_m[0, 0]) == pytest.approx(0.4)


def test_kannala_brandt_zero_coeffs_and_brown_conrady_12_14_match_opencv() -> None:
    cv2 = pytest.importorskip("cv2")

    # Zero-coeff Kannala-Brandt must NOT downgrade to pinhole.
    intr_fe_zero = CameraIntrinsics(
        640, 480, 250.0, 250.0, 320.0, 240.0, distortion_model="kannala_brandt", coeffs=(0.0, 0.0, 0.0, 0.0)
    )
    assert intr_fe_zero.distortion_model == "kannala_brandt"
    assert intr_fe_zero.coeffs == (0.0, 0.0, 0.0, 0.0)
    assert intr_fe_zero.is_distorted is True
    intr_fe_empty = CameraIntrinsics(640, 480, 250.0, 250.0, 320.0, 240.0, distortion_model="kannala_brandt", coeffs=())
    assert intr_fe_empty == intr_fe_zero

    rng = np.random.default_rng(123)
    pts = np.column_stack(
        [rng.uniform(-0.6, 0.6, size=32), rng.uniform(-0.4, 0.4, size=32), rng.uniform(0.6, 1.5, size=32)]
    )
    pts_with_unit = np.vstack([np.array([[1.0, 0.0, 1.0]]), pts])
    for fe_coeffs in ((0.0, 0.0, 0.0, 0.0), (0.04, -0.01, 0.002, -0.0005)):
        intr_fe = CameraIntrinsics(
            640, 480, 250.0, 250.0, 320.0, 240.0, distortion_model="kannala_brandt", coeffs=fe_coeffs
        )
        uv_ours = project_points(pts_with_unit, intr_fe)
        uv_cv, _ = cv2.fisheye.projectPoints(
            pts_with_unit.reshape(-1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            intr_fe.matrix,
            np.array(fe_coeffs, dtype=np.float64),
        )
        np.testing.assert_allclose(uv_ours, uv_cv.reshape(-1, 2), atol=1e-9)
        recovered = deproject_pixels(uv_ours, pts_with_unit[:, 2], intr_fe)
        np.testing.assert_allclose(recovered, pts_with_unit, atol=1e-6)

    # OpenCV 12-coeff thin-prism and 14-coeff tilted-sensor models.
    pts_bc = np.column_stack(
        [rng.uniform(-0.35, 0.35, size=32), rng.uniform(-0.25, 0.25, size=32), rng.uniform(0.6, 1.5, size=32)]
    )
    c12 = (-0.1, 0.05, 0.002, -0.003, 0.01, -0.08, 0.04, -0.01, 0.015, -0.004, -0.012, 0.003)
    c14 = (*c12, 0.06, -0.04)
    for coeffs in (c12, c14):
        intr_bc = CameraIntrinsics(
            640, 480, 500.0, 505.0, 320.0, 240.0, distortion_model="brown_conrady", coeffs=coeffs
        )
        uv_ours = project_points(pts_bc, intr_bc)
        uv_cv, _ = cv2.projectPoints(
            pts_bc.reshape(-1, 1, 3),
            np.zeros(3),
            np.zeros(3),
            intr_bc.matrix,
            np.array(coeffs, dtype=np.float64),
        )
        np.testing.assert_allclose(uv_ours, uv_cv.reshape(-1, 2), atol=1e-9)
        recovered = deproject_pixels(uv_ours, pts_bc[:, 2], intr_bc)
        np.testing.assert_allclose(recovered, pts_bc, atol=1e-6)

    # inverse_brown_conrady / modified_brown_conrady must reject unsupported coeff counts.
    for bad_model in ("inverse_brown_conrady", "modified_brown_conrady"):
        for bad_len in (8, 12, 14):
            with pytest.raises(ValueError, match="expects 0 or 5"):
                CameraIntrinsics(
                    640, 480, 500.0, 500.0, 320.0, 240.0, distortion_model=bad_model, coeffs=(0.0,) * bad_len
                )


def test_sdk_intrinsics_adapters_handle_kannala_brandt4_and_orbbec_models() -> None:
    from types import SimpleNamespace

    from ufactory.hardware.cameras import _ob_intrinsics_to_model

    assert normalize_distortion_model("distortion.kannala_brandt4") == "kannala_brandt"
    assert normalize_distortion_model("OBCameraDistortionModel.KANNALA_BRANDT4") == "kannala_brandt"

    # RealSense 5-element kannala_brandt4 -> 4 coeffs; non-zero 5th coeff rejected.
    rs_kb = SimpleNamespace(
        width=848,
        height=480,
        fx=420.0,
        fy=420.0,
        ppx=424.0,
        ppy=240.0,
        model=SimpleNamespace(name="kannala_brandt4"),
        coeffs=[0.04, -0.01, 0.002, -0.0005, 0.0],
    )
    m_rs = rs_intrinsics_to_model(rs_kb)
    assert m_rs.distortion_model == "kannala_brandt"
    assert m_rs.coeffs == pytest.approx((0.04, -0.01, 0.002, -0.0005))

    rs_kb_bad = SimpleNamespace(**{**rs_kb.__dict__, "coeffs": [0.04, -0.01, 0.002, -0.0005, 0.01]})
    with pytest.raises(ValueError, match="trailing zero 5th coeff"):
        rs_intrinsics_to_model(rs_kb_bad)

    rs_none = SimpleNamespace(**{**rs_kb.__dict__, "model": SimpleNamespace(name="none"), "coeffs": [0.0] * 5})
    assert rs_intrinsics_to_model(rs_none).distortion_model == "pinhole"

    # Orbbec: NONE, MODIFIED_BROWN_CONRADY, INVERSE_BROWN_CONRADY, BROWN_CONRADY, BROWN_CONRADY_K6, KANNALA_BRANDT4.
    ob_intr = SimpleNamespace(width=640, height=480, fx=500.0, fy=500.0, cx=320.0, cy=240.0)
    for ob_model, exp_model, exp_coeffs in (
        ("OBCameraDistortionModel.NONE", "pinhole", ()),
        ("OBCameraDistortionModel.MODIFIED_BROWN_CONRADY", "modified_brown_conrady", (0.1, -0.2, 0.001, -0.002, 0.03)),
        ("OBCameraDistortionModel.INVERSE_BROWN_CONRADY", "inverse_brown_conrady", (0.1, -0.2, 0.001, -0.002, 0.03)),
    ):
        ob_dist = SimpleNamespace(model=ob_model, k1=0.1, k2=-0.2, p1=0.001, p2=-0.002, k3=0.03, k4=0.0, k5=0.0, k6=0.0)
        out = _ob_intrinsics_to_model(ob_intr, ob_dist)
        assert out.distortion_model == exp_model
        assert out.coeffs == pytest.approx(exp_coeffs)

    ob_kb = SimpleNamespace(
        model="OBCameraDistortionModel.KANNALA_BRANDT4",
        k1=0.04,
        k2=-0.01,
        k3=0.002,
        k4=-0.0005,
        k5=0.0,
        k6=0.0,
        p1=0.0,
        p2=0.0,
    )
    out_kb = _ob_intrinsics_to_model(ob_intr, ob_kb)
    assert out_kb.distortion_model == "kannala_brandt"
    assert out_kb.coeffs == pytest.approx((0.04, -0.01, 0.002, -0.0005))

    # Non-zero extra terms must fail closed instead of being silently dropped.
    with pytest.raises(ValueError, match="expected zero k4/k5/k6"):
        _ob_intrinsics_to_model(
            ob_intr,
            SimpleNamespace(
                model="OBCameraDistortionModel.MODIFIED_BROWN_CONRADY",
                k1=0.1,
                k2=0.0,
                p1=0.0,
                p2=0.0,
                k3=0.0,
                k4=0.05,
                k5=0.0,
                k6=0.0,
            ),
        )
    with pytest.raises(ValueError, match="expected zero p1/p2/k5/k6"):
        _ob_intrinsics_to_model(
            ob_intr,
            SimpleNamespace(
                model="OBCameraDistortionModel.KANNALA_BRANDT4",
                k1=0.04,
                k2=0.0,
                k3=0.0,
                k4=0.0,
                k5=0.0,
                k6=0.0,
                p1=0.01,
                p2=0.0,
            ),
        )

    # Also test real pyrealsense2 and pyorbbecsdk objects when installed.
    try:
        import pyrealsense2 as rs
    except ImportError:
        rs = None
    if rs is not None:
        r_i = rs.intrinsics()
        r_i.width, r_i.height = 848, 480
        r_i.fx, r_i.fy, r_i.ppx, r_i.ppy = 420.0, 420.0, 424.0, 240.0
        r_i.model = rs.distortion.kannala_brandt4
        r_i.coeffs = [0.04, -0.01, 0.002, -0.0005, 0.0]
        assert rs_intrinsics_to_model(r_i).distortion_model == "kannala_brandt"

    try:
        import pyorbbecsdk as ob
    except ImportError:
        ob = None
    if ob is not None:
        oi = ob.OBCameraIntrinsic()
        oi.width, oi.height, oi.fx, oi.fy, oi.cx, oi.cy = 640, 480, 500.0, 500.0, 320.0, 240.0
        for enum_val, expected in (
            (ob.OBCameraDistortionModel.NONE, "pinhole"),
            (ob.OBCameraDistortionModel.MODIFIED_BROWN_CONRADY, "modified_brown_conrady"),
            (ob.OBCameraDistortionModel.INVERSE_BROWN_CONRADY, "inverse_brown_conrady"),
            (ob.OBCameraDistortionModel.BROWN_CONRADY, "brown_conrady"),
            (ob.OBCameraDistortionModel.BROWN_CONRADY_K6, "brown_conrady"),
            (ob.OBCameraDistortionModel.KANNALA_BRANDT4, "kannala_brandt"),
        ):
            od = ob.OBCameraDistortion()
            od.model = enum_val
            od.k1 = 0.05
            assert _ob_intrinsics_to_model(oi, od).distortion_model == expected


def test_read_wrist_depth_masks_no_hit_rays_before_offset_and_optical_z() -> None:
    import types

    from ufactory.cameras import get_camera_optical_spec, nominal_intrinsics_for
    from ufactory.simulation.cameras import apply_stereo_depth_model, read_wrist_depth_m

    for cam_key in ("d405", "d435"):
        spec = get_camera_optical_spec(cam_key)
        intr = nominal_intrinsics_for(cam_key, stream="depth", res=(848, 480))
        # Simulate default Genesis Raycaster behavior where no_hit_value == max_range == spec.max_z_m.
        miss_img = np.full((480, 848), spec.max_z_m, dtype=np.float32)
        sensor = types.SimpleNamespace(
            options=types.SimpleNamespace(max_range=spec.max_z_m, no_hit_value=spec.max_z_m),
            read_image=lambda arr=miss_img: arr,
        )
        depth_z = read_wrist_depth_m(sensor, ray_start_offset_m=0.01, to_optical_z=True, intrinsics=intr)
        masked = apply_stereo_depth_model(depth_z, spec, intr)
        assert int(np.count_nonzero(masked > 0.0)) == 0, cam_key

        # Valid hit pixels remain accurately compensated and projected to optical Z.
        hit_img = miss_img.copy()
        hit_img[240, 424] = np.float32(0.39)  # +0.01 m offset -> 0.40 m along principal ray
        hit_sensor = types.SimpleNamespace(
            options=types.SimpleNamespace(max_range=spec.max_z_m, no_hit_value=spec.max_z_m),
            read_image=lambda arr=hit_img: arr,
        )
        hit_z = read_wrist_depth_m(hit_sensor, ray_start_offset_m=0.01, to_optical_z=True, intrinsics=intr)
        assert float(hit_z[240, 424]) == pytest.approx(0.40, abs=1e-4)
        assert float(hit_z[0, 0]) == 0.0


def test_rectify_depth_with_rotation_converts_optical_z_and_rejects_backfacing() -> None:
    pytest.importorskip("cv2")
    import math

    from ufactory.cameras import CameraIntrinsics, compute_rectify_maps, rectify_depth

    intr = CameraIntrinsics(width=641, height=481, fx=400.0, fy=400.0, cx=320.0, cy=240.0)
    src_depth = np.ones((481, 641), dtype=np.float32)
    src_depth[240, 0] = 0.0  # invalid pixel must stay invalid

    # 30 deg rotation about Y: center dst ray (0,0,1) maps to src ray with r_src_z = cos(30 deg) -> Z_dst = 1/cos(30 deg).
    theta = math.radians(30.0)
    rot_y = np.array(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ],
        dtype=np.float64,
    )
    maps = compute_rectify_maps(intr, intr, rotation_dst_from_src=rot_y)
    rect_z = rectify_depth(src_depth, maps)
    assert float(rect_z[240, 320]) == pytest.approx(1.0 / math.cos(theta), abs=1e-4)

    # Identity rotation preserves valid depth and invalid zero pixels.
    maps_id = compute_rectify_maps(intr, intr, rotation_dst_from_src=np.eye(3, dtype=np.float64))
    rect_id = rectify_depth(src_depth, maps_id)
    assert float(rect_id[240, 320]) == pytest.approx(1.0, abs=1e-6)
    assert float(rect_id[240, 0]) == 0.0

    # 180 deg rotation makes all destination rays back-facing in source frame -> all invalid.
    rot_flip = np.diag([-1.0, 1.0, -1.0])
    maps_back = compute_rectify_maps(intr, intr, rotation_dst_from_src=rot_flip)
    assert not np.any(maps_back.valid_mask)
    rect_back = rectify_depth(src_depth, maps_back)
    assert int(np.count_nonzero(rect_back > 0.0)) == 0


@pytest.mark.parametrize(
    ("color_res", "color_f", "depth_res", "depth_f"),
    [
        ((848, 480), 607.0, (424, 240), 210.0),
        ((848, 480), 607.0, (848, 480), 210.0),
    ],
)
def test_d405_and_orbbec_preserve_distinct_depth_intrinsics(
    monkeypatch: pytest.MonkeyPatch,
    color_res: tuple[int, int],
    color_f: float,
    depth_res: tuple[int, int],
    depth_f: float,
) -> None:
    import sys
    import types

    from ufactory.hardware.cameras import OrbbecCamera, RealSenseCamera

    # 1. RealSense D405 with distinct color and depth stream intrinsics
    fake_rs: Any = types.ModuleType("pyrealsense2")
    fake_rs.camera_info = types.SimpleNamespace(name="name", serial_number="sn", firmware_version="fw")
    fake_rs.stream = types.SimpleNamespace(color="color", depth="depth")
    fake_rs.format = types.SimpleNamespace(rgb8="rgb8", z16="z16")
    fake_ext = types.SimpleNamespace(rotation=[1, 0, 0, 0, 1, 0, 0, 0, 1], translation=[0.0, 0.0, 0.0])

    c_intr = types.SimpleNamespace(
        width=color_res[0],
        height=color_res[1],
        fx=color_f,
        fy=color_f,
        ppx=color_res[0] * 0.5,
        ppy=color_res[1] * 0.5,
        model=types.SimpleNamespace(name="none"),
        coeffs=[0.0] * 5,
    )
    d_intr = types.SimpleNamespace(
        width=depth_res[0],
        height=depth_res[1],
        fx=depth_f,
        fy=depth_f,
        ppx=depth_res[0] * 0.5,
        ppy=depth_res[1] * 0.5,
        model=types.SimpleNamespace(name="none"),
        coeffs=[0.0] * 5,
    )

    class _D405Dev:
        def get_info(self, k: str) -> str:
            return {"name": "Intel RealSense D405", "sn": "D405TEST001", "fw": "5.17"}[k]

        def first_depth_sensor(self) -> Any:
            return types.SimpleNamespace(get_depth_scale=lambda: 0.0001)

    class _SP:
        def __init__(self, intr: Any) -> None:
            self._intr = intr

        def as_video_stream_profile(self) -> Any:
            return self

        def get_intrinsics(self) -> Any:
            return self._intr

        def get_extrinsics_to(self, _other: Any) -> Any:
            return fake_ext

    class _Profile:
        def get_device(self) -> Any:
            return _D405Dev()

        def get_stream(self, s: str) -> Any:
            return _SP(c_intr if s == "color" else d_intr)

    class _Pipeline:
        def start(self, _cfg: Any) -> Any:
            return _Profile()

        def stop(self) -> None:
            return None

    fake_rs.context = lambda: types.SimpleNamespace(query_devices=lambda: [_D405Dev()])
    fake_rs.config = lambda: types.SimpleNamespace(enable_device=lambda *_: None, enable_stream=lambda *_: None)
    fake_rs.pipeline = _Pipeline
    fake_rs.align = lambda _s: types.SimpleNamespace(process=lambda fs: fs)
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)

    with RealSenseCamera(serial="D405TEST001", color_res=color_res, depth_res=depth_res) as cam:
        prof = cam.get_calibration()
        assert prof.camera_model == "d405"
        got_color = prof.stream_intrinsics("color")
        got_left = prof.stream_intrinsics("left")
        got_depth = prof.stream_intrinsics("depth")
        assert got_color is not None and got_color.res == color_res and got_color.fx == pytest.approx(color_f)
        assert got_left is not None and got_left.res == color_res and got_left.fx == pytest.approx(color_f)
        assert got_depth is not None and got_depth.res == depth_res and got_depth.fx == pytest.approx(depth_f)

    # 2. Orbbec Gemini 305 with distinct color and depth stream intrinsics
    fake_ob: Any = types.ModuleType("pyorbbecsdk")
    fake_ob.OBSensorType = types.SimpleNamespace(COLOR_SENSOR="c", DEPTH_SENSOR="d")
    fake_ob.OBFormat = types.SimpleNamespace(RGB="rgb", Y16="y16")
    fake_ob.OBStreamType = types.SimpleNamespace(COLOR_STREAM="c")
    ob_c = types.SimpleNamespace(
        width=color_res[0], height=color_res[1], fx=color_f, fy=color_f, cx=color_res[0] * 0.5, cy=color_res[1] * 0.5
    )
    ob_d = types.SimpleNamespace(
        width=depth_res[0], height=depth_res[1], fx=depth_f, fy=depth_f, cx=depth_res[0] * 0.5, cy=depth_res[1] * 0.5
    )
    ob_dist = types.SimpleNamespace(model="OBCameraDistortionModel.NONE")

    class _ObPipe:
        def __init__(self, _dev: Any) -> None:
            pass

        def get_stream_profile_list(self, _t: str) -> Any:
            return types.SimpleNamespace(get_video_stream_profile=lambda *a: object())

        def start(self, _c: Any) -> None:
            pass

        def stop(self) -> None:
            pass

        def get_camera_param(self) -> Any:
            return types.SimpleNamespace(
                rgb_intrinsic=ob_c, rgb_distortion=ob_dist, depth_intrinsic=ob_d, depth_distortion=ob_dist
            )

        def wait_for_frames(self, _timeout_ms: int) -> Any:
            depth = types.SimpleNamespace(get_depth_scale=lambda: 0.1)
            return types.SimpleNamespace(get_depth_frame=lambda: depth)

    ob_info = types.SimpleNamespace(get_name=lambda: "Gemini 305", get_serial_number=lambda: "OBTEST001")
    ob_dev = types.SimpleNamespace(get_device_info=lambda: ob_info)
    ob_list = types.SimpleNamespace(get_count=lambda: 1, get_device_by_index=lambda _i: ob_dev)
    fake_ob.Context = lambda: types.SimpleNamespace(query_devices=lambda: ob_list)
    fake_ob.Pipeline = _ObPipe
    fake_ob.Config = lambda: types.SimpleNamespace(enable_stream=lambda *_: None)
    fake_ob.AlignFilter = lambda align_to_stream: types.SimpleNamespace(process=lambda fs: fs)
    monkeypatch.setitem(sys.modules, "pyorbbecsdk", fake_ob)

    with OrbbecCamera(serial="OBTEST001", color_res=color_res, depth_res=depth_res) as ob_cam:
        ob_prof = ob_cam.get_calibration()
        got_c = ob_prof.stream_intrinsics("color")
        got_d = ob_prof.stream_intrinsics("depth")
        assert got_c is not None and got_c.res == color_res and got_c.fx == pytest.approx(color_f)
        assert got_d is not None and got_d.res == depth_res and got_d.fx == pytest.approx(depth_f)


def test_orbbec_depth_scale_stability_across_scales_missing_frames_and_reopen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ufactory.hardware.cameras import OrbbecCamera

    intr = types.SimpleNamespace(width=2, height=2, fx=1.0, fy=1.0, cx=0.5, cy=0.5)
    dist = types.SimpleNamespace(model="OBCameraDistortionModel.NONE")
    params = types.SimpleNamespace(rgb_intrinsic=intr, rgb_distortion=dist, depth_intrinsic=intr, depth_distortion=dist)
    color = types.SimpleNamespace(get_width=lambda: 2, get_height=lambda: 2, get_data=lambda: bytes(12))

    # 1. Variable scale (1.0 mm/unit -> 0.001 m): profile before read_frame matches frame and post-read profile.
    def _make_frameset(scale_mm: float | None, raw_val: int = 500) -> Any:
        depth = (
            None
            if scale_mm is None
            else types.SimpleNamespace(
                get_width=lambda: 2,
                get_height=lambda: 2,
                get_depth_scale=lambda: scale_mm,
                get_data=lambda: np.full((2, 2), raw_val, dtype=np.uint16).tobytes(),
            )
        )
        return types.SimpleNamespace(get_color_frame=lambda: color, get_depth_frame=lambda: depth)

    ob_direct = OrbbecCamera()
    ob_direct._active_serial = "DIRECT-TEST"
    ob_direct._pipeline = types.SimpleNamespace(
        get_camera_param=lambda: params,
        wait_for_frames=lambda _t: _make_frameset(1.0, raw_val=500),
        stop=lambda: None,
    )
    before = ob_direct.get_calibration()
    frame = ob_direct.read_frame(align_to_color=False)
    after = ob_direct.get_calibration()
    assert before.depth_scale_m == pytest.approx(0.001, abs=1e-9)
    assert after.depth_scale_m == pytest.approx(0.001, abs=1e-9)
    assert frame.depth_m is not None and float(frame.depth_m[0, 0]) == pytest.approx(0.5, abs=1e-6)
    ob_direct.close()
    assert ob_direct._depth_scale is None

    # 2. Missing depth frame fails closed instead of exporting a guessed 0.0001 m scale.
    ob_missing = OrbbecCamera()
    ob_missing._active_serial = "MISSING-DEPTH"
    ob_missing._pipeline = types.SimpleNamespace(
        get_camera_param=lambda: params,
        wait_for_frames=lambda _t: _make_frameset(None),
        stop=lambda: None,
    )
    with pytest.raises(RuntimeError, match="depth scale is unknown"):
        ob_missing.get_calibration()
    ob_missing.close()

    # 3. Reopening camera with a different scale resets prior scale cleanly via open()/close().
    active_scale = [1.0]
    fake_ob: Any = types.ModuleType("pyorbbecsdk")
    fake_ob.OBSensorType = types.SimpleNamespace(COLOR_SENSOR="c", DEPTH_SENSOR="d")
    fake_ob.OBFormat = types.SimpleNamespace(RGB="rgb", Y16="y16")
    fake_ob.OBStreamType = types.SimpleNamespace(COLOR_STREAM="c")

    class _DynamicPipe:
        def __init__(self, _dev: Any) -> None:
            pass

        def get_stream_profile_list(self, _t: str) -> Any:
            return types.SimpleNamespace(get_video_stream_profile=lambda *a: object())

        def start(self, _c: Any) -> None:
            pass

        def stop(self) -> None:
            pass

        def get_camera_param(self) -> Any:
            return params

        def wait_for_frames(self, _t: int) -> Any:
            return _make_frameset(active_scale[0])

    ob_info = types.SimpleNamespace(get_name=lambda: "Gemini 305", get_serial_number=lambda: "OB-REOPEN")
    ob_dev = types.SimpleNamespace(get_device_info=lambda: ob_info)
    ob_list = types.SimpleNamespace(get_count=lambda: 1, get_device_by_index=lambda _i: ob_dev)
    fake_ob.Context = lambda: types.SimpleNamespace(query_devices=lambda: ob_list)
    fake_ob.Pipeline = _DynamicPipe
    fake_ob.Config = lambda: types.SimpleNamespace(enable_stream=lambda *_: None)
    fake_ob.AlignFilter = lambda align_to_stream: types.SimpleNamespace(process=lambda fs: fs)
    monkeypatch.setitem(sys.modules, "pyorbbecsdk", fake_ob)

    cam = OrbbecCamera(serial="OB-REOPEN")
    with cam:
        assert cam.get_calibration().depth_scale_m == pytest.approx(0.001, abs=1e-9)
    assert cam._depth_scale is None
    active_scale[0] = 0.1
    with cam:
        assert cam.get_calibration().depth_scale_m == pytest.approx(0.0001, abs=1e-9)


def test_orbbec_frame_aggregation_sync_ae_logger_and_partial_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    from ufactory.hardware.cameras import OrbbecCamera

    events: list[tuple[str, Any]] = []
    intr = types.SimpleNamespace(width=2, height=2, fx=1.0, fy=1.0, cx=0.5, cy=0.5)
    dist = types.SimpleNamespace(model="OBCameraDistortionModel.NONE")
    params = types.SimpleNamespace(rgb_intrinsic=intr, rgb_distortion=dist, depth_intrinsic=intr, depth_distortion=dist)
    color = types.SimpleNamespace(get_width=lambda: 2, get_height=lambda: 2, get_data=lambda: bytes(12))
    depth = types.SimpleNamespace(
        get_width=lambda: 2,
        get_height=lambda: 2,
        get_depth_scale=lambda: 0.1,
        get_data=lambda: np.full((2, 2), 3000, dtype=np.uint16).tobytes(),
    )
    partial_fs = types.SimpleNamespace(get_color_frame=lambda: None, get_depth_frame=lambda: depth)
    full_fs = types.SimpleNamespace(get_color_frame=lambda: color, get_depth_frame=lambda: depth)
    wait_seq = [full_fs, partial_fs, full_fs]  # 1st for open() depth probe, 2nd partial, 3rd full in read_frame()

    class _FakeCtx:
        @staticmethod
        def set_logger_to_file(level: Any, path: str) -> None:
            events.append(("log_file", (level, path)))

        @staticmethod
        def set_logger_to_console(level: Any) -> None:
            events.append(("log_console", level))

        def query_devices(self) -> Any:
            info = types.SimpleNamespace(get_name=lambda: "Gemini 305", get_serial_number=lambda: "OB-AGG-01")
            dev = types.SimpleNamespace(get_device_info=lambda: info)
            return types.SimpleNamespace(get_count=lambda: 1, get_device_by_index=lambda _i: dev)

    class _FakeCfg:
        def enable_stream(self, _sp: Any) -> None:
            events.append(("enable_stream", True))

        def set_frame_aggregate_output_mode(self, mode: Any) -> None:
            events.append(("aggregate_mode", mode))

    class _FakePipe:
        def __init__(self, _dev: Any) -> None:
            pass

        def get_stream_profile_list(self, _t: str) -> Any:
            return types.SimpleNamespace(get_video_stream_profile=lambda *a: object())

        def enable_frame_sync(self) -> None:
            events.append(("frame_sync", True))

        def start(self, _c: Any) -> None:
            events.append(("start", True))

        def stop(self) -> None:
            events.append(("stop", True))

        def get_device(self) -> Any:
            return types.SimpleNamespace(set_int_property=lambda prop, val: events.append(("set_int", (prop, val))))

        def get_camera_param(self) -> Any:
            return params

        def wait_for_frames(self, _t: int) -> Any:
            return wait_seq.pop(0) if wait_seq else full_fs

    fake_ob: Any = types.ModuleType("pyorbbecsdk")
    fake_ob.OBLogLevel = types.SimpleNamespace(NONE="none")
    fake_ob.OBSensorType = types.SimpleNamespace(COLOR_SENSOR="c", DEPTH_SENSOR="d")
    fake_ob.OBFormat = types.SimpleNamespace(RGB="rgb", Y16="y16")
    fake_ob.OBStreamType = types.SimpleNamespace(COLOR_STREAM="c")
    fake_ob.OBFrameAggregateOutputMode = types.SimpleNamespace(FULL_FRAME_REQUIRE="full_req")
    fake_ob.OBPropertyID = types.SimpleNamespace(OB_PROP_DEVICE_AE_REFERENCE_INT="ae_ref")
    fake_ob.Context = _FakeCtx
    fake_ob.Config = _FakeCfg
    fake_ob.Pipeline = _FakePipe
    fake_ob.AlignFilter = lambda align_to_stream: types.SimpleNamespace(
        process=lambda fs: types.SimpleNamespace(as_frame_set=lambda: fs)
    )
    monkeypatch.setitem(sys.modules, "pyorbbecsdk", fake_ob)

    with OrbbecCamera(serial="OB-AGG-01", color_res=(848, 480), depth_res=(848, 480), ae_reference=1) as cam:
        frame = cam.read_frame(align_to_color=True)
        assert frame.rgb.shape == (2, 2, 3)
        assert frame.aligned_depth_m is not None and float(frame.aligned_depth_m[0, 0]) == pytest.approx(0.3, abs=1e-4)

    assert any(k == "log_file" and v[0] == "none" for k, v in events)
    assert ("log_console", "none") in events
    assert ("aggregate_mode", "full_req") in events
    assert ("frame_sync", True) in events
    assert ("set_int", ("ae_ref", 1)) in events


def test_camera_flush_frames_drains_stale_queues() -> None:
    from ufactory.hardware.cameras import OrbbecCamera, RealSenseCamera

    ob_cam = OrbbecCamera(serial="OB-FLUSH")
    with pytest.raises(RuntimeError, match="not open"):
        ob_cam.flush_frames()

    wait_calls: list[int] = []
    ob_queue: list[object | None] = [object(), object(), object(), None, object()]

    class _ObFlushPipe:
        def wait_for_frames(self, timeout_ms: int) -> object | None:
            wait_calls.append(timeout_ms)
            return ob_queue.pop(0) if ob_queue else None

    ob_cam._pipeline = _ObFlushPipe()
    assert ob_cam.flush_frames() == 3
    assert wait_calls == [0, 0, 0, 0]
    assert len(ob_queue) == 1  # fresh frame after None remains queued for read_frame()

    rs_cam = RealSenseCamera(serial="RS-FLUSH")
    with pytest.raises(RuntimeError, match="not open"):
        rs_cam.flush_frames()

    rs_queue: list[bool] = [True, True, False]

    class _RsFlushPipe:
        def poll_for_frames(self) -> bool:
            return rs_queue.pop(0) if rs_queue else False

    rs_cam._pipeline = _RsFlushPipe()
    assert rs_cam.flush_frames() == 2
    assert rs_queue == []

"""GPU closed-loop projection tests for Genesis wrist cameras and DepthCamera sensors."""

from __future__ import annotations

import numpy as np
import pytest

from ufactory.cameras import project_points
from ufactory.config import load_robot_config
from ufactory.robots.assembly import AssemblyError, compose_robot_urdf
from ufactory.simulation import (
    GenesisRuntimeManager,
    apply_stereo_depth_model,
    attach_wrist_camera,
    create_wrist_depth_sensor_options,
    create_wrist_rasterizer_sensor_options,
    make_rigid_options,
    read_wrist_depth_m,
    sync_wrist_camera,
)

Q_READY = (0.0, -0.63088336, -0.837867545, 0.0, 1.468750905, 0.0)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("camera", "ft_sensor"),
    [
        ("d435", None),
        ("d435", "ft_sensor_ai1500"),
        ("gemini_305", None),
    ],
)
def test_genesis_rasterizer_and_depth_camera_projection_alignment(camera: str, ft_sensor: str | None) -> None:
    gs = pytest.importorskip("genesis")

    try:
        urdf = compose_robot_urdf("xarm6", "gripper_g2", accessory=camera, ft_sensor=ft_sensor)
    except AssemblyError as exc:
        if "excluded from PyPI wheel" in str(exc):
            pytest.skip(str(exc))
        raise
    cfg = load_robot_config("xarm6")
    with GenesisRuntimeManager(cfg.simulation):
        scene = gs.Scene(
            show_viewer=False,
            sim_options=gs.options.SimOptions(dt=0.01),
            rigid_options=make_rigid_options(gs),
            vis_options=gs.options.VisOptions(ambient_light=(0.6, 0.6, 0.6)),
        )
        scene.add_entity(gs.morphs.Plane(pos=(0.0, 0.0, -0.008)))
        # Bright red marker cube at known 3D pose in front of the downward-looking wrist camera.
        target_pos = np.array([0.42, 0.04, 0.04], dtype=np.float64)
        scene.add_entity(
            gs.morphs.Sphere(radius=0.018, pos=tuple(target_pos.tolist()), fixed=True, collision=True),
            surface=gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=(1.0, 0.0, 0.0))),
        )
        robot = scene.add_entity(gs.morphs.URDF(file=urdf, fixed=True))
        wrist_cam, mount = attach_wrist_camera(
            scene,
            None,
            urdf,
            camera,
            stream=None,
            res=(848, 480),
            near=0.01,
            far=5.0,
        )
        # Verify RasterizerCameraOptions builder constructs cleanly.
        rast_opts = create_wrist_rasterizer_sensor_options(robot, mount)
        assert rast_opts.res == (848, 480)

        depth_opts = create_wrist_depth_sensor_options(robot, mount)
        depth_sensor = scene.add_sensor(depth_opts)

        scene.build()
        arm_dofs = [robot.get_joint(f"joint{i + 1}").dofs_idx_local[0] for i in range(6)]
        robot.set_dofs_position(np.asarray(Q_READY, dtype=np.float64), arm_dofs, zero_velocity=True)
        wrist_cam.attach(robot.get_link(mount.attached_link), mount.offset_T_gl)
        scene.step()
        sync_wrist_camera(wrist_cam)

        rgb, depth, _, _ = wrist_cam.render(rgb=True, depth=True)
        rgb_arr = np.asarray(rgb, dtype=np.uint8)
        depth_arr = np.asarray(depth, dtype=np.float32)

        # Analytic projection using camera's exact world transform converted back to OpenCV convention.
        t_bo = np.asarray(wrist_cam.transform, dtype=np.float64) @ np.diag([1.0, -1.0, -1.0, 1.0])
        t_ob = np.linalg.inv(t_bo)
        p_cam = t_ob[:3, :3] @ target_pos + t_ob[:3, 3]
        uv_expected = project_points(p_cam[None, :], mount.intrinsics)[0]

        red_mask = (rgb_arr[..., 0] > 180) & (rgb_arr[..., 1] < 80) & (rgb_arr[..., 2] < 80)
        ys, xs = np.nonzero(red_mask)
        assert len(xs) > 30, "Target red sphere not visible in wrist camera view"
        u_obs = float(np.mean(xs))
        v_obs = float(np.mean(ys))
        pix_err = float(np.hypot(u_obs - uv_expected[0], v_obs - uv_expected[1]))
        assert pix_err < 0.75, (
            f"Projection mismatch: obs=({u_obs:.2f},{v_obs:.2f}), exp={uv_expected}, err={pix_err:.3f}px"
        )

        # Depth at sphere center matches analytic optical Z distance to surface (center Z - radius).
        d_center = float(depth_arr[int(round(uv_expected[1])), int(round(uv_expected[0]))])
        expected_z = float(p_cam[2] - 0.018)
        assert abs(d_center - expected_z) < 0.002, f"Rasterizer depth={d_center:.4f} vs exp={expected_z:.4f}"

        # Verify DepthCamera raycaster matches the same scene geometry along optical Z (clearing the camera housing).
        ds_z = read_wrist_depth_m(depth_sensor, ray_start_offset_m=0.01, to_optical_z=True, intrinsics=mount.intrinsics)
        assert ds_z.shape == (480, 848)
        d_ray_z = float(ds_z[int(round(uv_expected[1])), int(round(uv_expected[0]))])
        assert abs(d_ray_z - expected_z) < 0.002, f"DepthCamera Z={d_ray_z:.4f} vs exp={expected_z:.4f}"

        # Verify stereo depth model preserves target depth while masking disparity blind-zone pixels.
        masked = apply_stereo_depth_model(depth_arr, camera, mount.intrinsics)
        assert float(masked[int(round(uv_expected[1])), int(round(uv_expected[0]))]) > 0.2
        assert int(np.sum(masked == 0.0)) > 0

"""Quantitative sim-to-real view alignment metrics and diagnostic panel rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ufactory.cameras.extrinsics import validate_se3
from ufactory.cameras.intrinsics import CameraIntrinsics, deproject_pixels, project_points

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class AlignmentMetrics:
    """Summary metrics quantifying sim-vs-real camera view alignment."""

    reprojection_rmse_px: float | None = None
    reprojection_max_px: float | None = None
    depth_plane_median_err_mm: float | None = None
    depth_plane_mae_mm: float | None = None
    edge_chamfer_px: float | None = None
    mask_iou: float | None = None


def evaluate_corner_reprojection(
    corners_2d_obs: NDArray[Any],
    points_3d_base: NDArray[Any],
    t_base_optical_cv: NDArray[Any],
    intrinsics: CameraIntrinsics,
) -> tuple[float, float, FloatArray]:
    """Return ``(rmse_px, max_px, projected_uv)`` for observed 2D corners vs base-frame 3D points."""
    obs = np.asarray(corners_2d_obs, dtype=np.float64).reshape(-1, 2)
    pts_base = np.asarray(points_3d_base, dtype=np.float64).reshape(-1, 3)
    if obs.shape != (len(pts_base), 2):
        raise ValueError(f"Mismatched corner counts: obs={obs.shape}, pts_base={pts_base.shape}")
    t_bo = validate_se3(t_base_optical_cv, label="t_base_optical_cv")
    t_ob = np.linalg.inv(t_bo)
    pts_cam = pts_base @ t_ob[:3, :3].T + t_ob[:3, 3]
    proj = project_points(pts_cam, intrinsics)
    errs = np.linalg.norm(proj - obs, axis=1)
    finite = errs[np.isfinite(errs)]
    if len(finite) == 0:
        return float("inf"), float("inf"), proj
    return float(np.sqrt(np.mean(finite * finite))), float(np.max(finite)), proj


def evaluate_depth_plane_error(
    depth_m: NDArray[Any],
    t_base_optical_cv: NDArray[Any],
    intrinsics: CameraIntrinsics,
    *,
    expected_z_m: float,
    roi_mask: NDArray[Any] | None = None,
    z_tol_m: float = 0.05,
    stride: int = 4,
) -> dict[str, float]:
    """Measure median / MAE Z-height residual (mm) of a real depth map against a horizontal plane."""
    d = np.asarray(depth_m, dtype=np.float64)
    if d.shape != (intrinsics.height, intrinsics.width):
        raise ValueError(f"depth_m shape {d.shape} does not match intrinsics {(intrinsics.height, intrinsics.width)}")
    t_bo = validate_se3(t_base_optical_cv, label="t_base_optical_cv")
    ys, xs = np.mgrid[0 : intrinsics.height : stride, 0 : intrinsics.width : stride]
    z = d[ys, xs].ravel()
    valid = np.isfinite(z) & (z > 0.05) & (z < 3.0)
    if roi_mask is not None:
        mask = np.asarray(roi_mask, dtype=bool)
        valid &= mask[ys, xs].ravel()
    if not np.any(valid):
        return {"count": 0.0, "median_err_mm": float("nan"), "mae_mm": float("nan"), "median_z_mm": float("nan")}
    uv = np.column_stack([xs.ravel()[valid], ys.ravel()[valid]])
    pts_cam = deproject_pixels(uv, z[valid], intrinsics)
    pts_base = pts_cam @ t_bo[:3, :3].T + t_bo[:3, 3]
    err_m = pts_base[:, 2] - float(expected_z_m)
    inliers = np.abs(err_m) <= float(z_tol_m)
    if not np.any(inliers):
        return {
            "count": 0.0,
            "median_err_mm": float("nan"),
            "mae_mm": float("nan"),
            "median_z_mm": float(np.median(pts_base[:, 2]) * 1000.0),
        }
    return {
        "count": float(np.sum(inliers)),
        "median_err_mm": float(np.median(err_m[inliers]) * 1000.0),
        "mae_mm": float(np.mean(np.abs(err_m[inliers])) * 1000.0),
        "median_z_mm": float(np.median(pts_base[inliers, 2]) * 1000.0),
    }


def _annotate_panel(img_rgb: NDArray[Any], label: str) -> NDArray[Any]:
    import cv2

    out = img_rgb.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 30), (18, 22, 28), thickness=-1)
    cv2.putText(out, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 244, 248), 1, cv2.LINE_AA)
    return out


def _draw_corners(img_rgb: NDArray[Any], corners: NDArray[Any] | None, color: tuple[int, int, int]) -> NDArray[Any]:
    if corners is None:
        return img_rgb
    import cv2

    out = img_rgb.copy()
    pts = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    valid = np.all(np.isfinite(pts), axis=1)
    if len(pts) == 4 and np.all(valid):
        poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(out, [poly], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
    for pt in pts[valid]:
        cv2.circle(out, (int(round(pt[0])), int(round(pt[1]))), 4, color, thickness=-1, lineType=cv2.LINE_AA)
    return out


def render_alignment_panel(
    real_rgb: NDArray[Any],
    sim_rgb: NDArray[Any],
    *,
    real_depth_m: NDArray[Any] | None = None,
    sim_depth_m: NDArray[Any] | None = None,
    real_corners: NDArray[Any] | None = None,
    sim_corners: NDArray[Any] | None = None,
    real_label: str = "Real",
    sim_label: str = "Genesis Sim",
) -> NDArray[Any]:
    """Build a 2x2 RGB (+ optional depth row -> 3x2) comparison panel in uint8 RGB."""
    import cv2

    real = np.asarray(real_rgb, dtype=np.uint8)
    sim = np.asarray(sim_rgb, dtype=np.uint8)
    if real.shape[:2] != sim.shape[:2]:
        sim = cv2.resize(sim, (real.shape[1], real.shape[0]), interpolation=cv2.INTER_LINEAR)

    real_ann = _draw_corners(real, real_corners, (0, 255, 100))
    sim_ann = _draw_corners(sim, sim_corners, (255, 60, 200))
    blend = cv2.addWeighted(real, 0.5, sim, 0.5, 0.0)
    blend = _draw_corners(blend, real_corners, (0, 255, 100))
    blend = _draw_corners(blend, sim_corners, (255, 60, 200))

    real_edges = cv2.Canny(cv2.cvtColor(real, cv2.COLOR_RGB2GRAY), 60, 140)
    sim_edges = cv2.Canny(cv2.cvtColor(sim, cv2.COLOR_RGB2GRAY), 60, 140)
    edge_vis = np.zeros_like(real)
    edge_vis[real_edges > 0] = (0, 255, 100)
    edge_vis[sim_edges > 0] = (255, 60, 200)
    both = (real_edges > 0) & (sim_edges > 0)
    edge_vis[both] = (255, 255, 255)

    row0 = np.concatenate([_annotate_panel(real_ann, real_label), _annotate_panel(sim_ann, sim_label)], axis=1)
    row1 = np.concatenate(
        [
            _annotate_panel(blend, "50/50 Blend (Green=Real, Magenta=Sim)"),
            _annotate_panel(edge_vis, "Edges (Green=Real, Magenta=Sim, White=Overlap)"),
        ],
        axis=1,
    )
    rows = [row0, row1]

    if real_depth_m is not None and sim_depth_m is not None:
        rd = np.asarray(real_depth_m, dtype=np.float32)
        sd = np.asarray(sim_depth_m, dtype=np.float32)
        if rd.shape != sd.shape:
            sd = cv2.resize(sd, (rd.shape[1], rd.shape[0]), interpolation=cv2.INTER_NEAREST)
        r_valid = np.isfinite(rd) & (rd > 0.02) & (rd < 2.0)
        d_norm = np.clip((rd - 0.1) / 0.8, 0.0, 1.0)
        d_u8 = np.where(r_valid, (255.0 * (1.0 - d_norm)).astype(np.uint8), 0)
        rd_color = cv2.cvtColor(cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
        rd_color[~r_valid] = (15, 15, 20)

        diff_mm = np.abs(rd - sd) * 1000.0
        d_both = r_valid & np.isfinite(sd) & (sd > 0.02) & (sd < 2.0)
        e_u8 = np.where(d_both, np.clip(diff_mm / 30.0 * 255.0, 0.0, 255.0).astype(np.uint8), 0)
        err_color = cv2.cvtColor(cv2.applyColorMap(e_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
        err_color[~d_both] = (15, 15, 20)
        med_mm = float(np.median(diff_mm[d_both])) if np.any(d_both) else float("nan")
        rows.append(
            np.concatenate(
                [
                    _annotate_panel(rd_color, "Real Depth (0.1-0.9 m)"),
                    _annotate_panel(err_color, f"|Real - Sim| Depth Diff (0-30 mm, med={med_mm:.1f} mm)"),
                ],
                axis=1,
            )
        )
    return np.concatenate(rows, axis=0)

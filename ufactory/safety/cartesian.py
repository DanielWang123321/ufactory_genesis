"""Task-agnostic Cartesian straight-line and corner-blend collision preflight helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float64]
IKSolverFn = Callable[[FloatArray, FloatArray], tuple[FloatArray, float, float]]


@dataclass(frozen=True)
class CartesianPreflightResult:
    """Summary of a fail-closed Cartesian line or corner-blend preflight check."""

    label: str
    max_dq_deg: float
    min_ee_z_mm: float
    min_dist_mm: float
    closest_pair: str
    environment: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "max_dq_deg": round(self.max_dq_deg, 2),
            "min_ee_z_mm": round(self.min_ee_z_mm, 2),
            "min_dist_mm": round(self.min_dist_mm, 2),
            "closest_pair": self.closest_pair,
            "environment": self.environment,
        }


def _wrap180_deg(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def _pose_error_vec(t_cur: FloatArray, t_tgt: FloatArray) -> FloatArray:
    pos_err = t_tgt[:3, 3] - t_cur[:3, 3]
    r_err = t_tgt[:3, :3] @ t_cur[:3, :3].T
    rot_err = Rotation.from_matrix(r_err).as_rotvec()
    return np.asarray(np.concatenate([pos_err, rot_err]), dtype=np.float64)


def _check_joint_abs_limits(
    q_rad: FloatArray,
    joint_abs_limits_deg: Mapping[int, float] | None,
    context: str,
) -> None:
    if not joint_abs_limits_deg:
        return
    for idx, limit_deg in joint_abs_limits_deg.items():
        val_deg = math.degrees(float(q_rad[int(idx)]))
        if abs(val_deg) > float(limit_deg):
            raise RuntimeError(f"{context} violates |J{int(idx) + 1}|<={float(limit_deg):.1f} deg: {val_deg:.2f} deg")


def flange_down_target_matrix(
    pos_m: Sequence[float] | NDArray[np.floating[Any]],
    yaw_deg: float,
) -> FloatArray:
    """Build a 4x4 homogeneous target pose with gripper-down ``RPY=(pi, 0, yaw_rad)``."""
    target = np.eye(4, dtype=np.float64)
    target[:3, :3] = Rotation.from_euler("xyz", [math.pi, 0.0, math.radians(float(yaw_deg))]).as_matrix()
    target[:3, 3] = np.asarray(pos_m, dtype=np.float64).reshape(3)
    return target


def solve_mujoco_pose_ik_dls(
    backend: Any,
    target_pose: FloatArray,
    q_init: FloatArray,
    *,
    joint_names: Sequence[str],
    ee_link: str = "link6",
    joint_abs_limits_deg: Mapping[int, float] | None = None,
    max_iters: int = 120,
    eps: float = 1e-5,
) -> tuple[FloatArray, float, float]:
    """Solve damped least-squares pose IK on a MuJoCo collision backend."""
    q = np.asarray(q_init, dtype=np.float64).copy().reshape(-1)
    n_dof = len(joint_names)
    if q.shape[0] != n_dof:
        raise ValueError(f"expected q_init of length {n_dof}, got {q.shape[0]}")
    lows = np.array([backend.model.jnt_range[backend.model.joint(n).id][0] for n in joint_names], dtype=np.float64)
    highs = np.array([backend.model.jnt_range[backend.model.joint(n).id][1] for n in joint_names], dtype=np.float64)
    if joint_abs_limits_deg:
        for idx, limit_deg in joint_abs_limits_deg.items():
            lim_rad = math.radians(float(limit_deg))
            lows[int(idx)] = max(lows[int(idx)], -lim_rad)
            highs[int(idx)] = min(highs[int(idx)], lim_rad)

    def _fk(q_vec: FloatArray) -> FloatArray:
        pos, rot = backend.body_pose_in_base(ee_link, q_vec)
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = pos
        return mat

    lam2 = 1e-4
    for _ in range(int(max_iters)):
        t_cur = _fk(q)
        err = _pose_error_vec(t_cur, target_pose)
        pos_err = float(np.linalg.norm(err[:3]))
        rot_err_deg = float(math.degrees(np.linalg.norm(err[3:])))
        if pos_err < 1e-5 and rot_err_deg < 0.005:
            return q, pos_err, rot_err_deg
        jac = np.zeros((6, n_dof), dtype=np.float64)
        for j in range(n_dof):
            qp = q.copy()
            qp[j] += float(eps)
            jac[:, j] = _pose_error_vec(t_cur, _fk(qp)) / float(eps)
        dq = jac.T @ np.linalg.solve(jac @ jac.T + lam2 * np.eye(6, dtype=np.float64), err)
        max_step = float(np.max(np.abs(dq)))
        if max_step > 0.25:
            dq *= 0.25 / max_step
        q = np.clip(q + dq, lows, highs)

    err = _pose_error_vec(_fk(q), target_pose)
    return q, float(np.linalg.norm(err[:3])), float(math.degrees(np.linalg.norm(err[3:])))


def check_cartesian_segment_clearance(
    backend: Any,
    pos_start_m: Sequence[float] | NDArray[np.floating[Any]],
    yaw_start_deg: float,
    pos_end_m: Sequence[float] | NDArray[np.floating[Any]],
    yaw_end_deg: float,
    q_start: NDArray[np.floating[Any]],
    *,
    label: str,
    ik_solver: IKSolverFn,
    ee_link: str = "link6",
    samples: int = 25,
    min_clearance_m: float = 0.010,
    max_ik_pos_err_m: float = 0.0005,
    max_ik_rot_err_deg: float = 0.15,
    max_step_deg: float = 20.0,
    joint_abs_limits_deg: Mapping[int, float] | None = None,
) -> CartesianPreflightResult:
    """Fail-closed Cartesian straight-line IK continuity and collision preflight."""
    if int(samples) < 1:
        raise ValueError(f"samples must be >= 1, got {samples!r}")
    p0 = np.asarray(pos_start_m, dtype=np.float64).reshape(3)
    p1 = np.asarray(pos_end_m, dtype=np.float64).reshape(3)
    dyaw_deg = _wrap180_deg(float(yaw_end_deg) - float(yaw_start_deg))
    q_init = np.asarray(q_start, dtype=np.float64).copy().reshape(-1)
    q_prev = q_init.copy()
    min_dist = math.inf
    min_ee_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(int(samples) + 1):
        alpha = i / int(samples)
        pos_i = (1.0 - alpha) * p0 + alpha * p1
        yaw_i = float(yaw_start_deg) + alpha * dyaw_deg
        q_i, pe, re = ik_solver(flange_down_target_matrix(pos_i, yaw_i), q_prev)
        q_i = np.asarray(q_i, dtype=np.float64).reshape(-1)
        if pe > float(max_ik_pos_err_m) or re > float(max_ik_rot_err_deg):
            raise RuntimeError(f"Cartesian segment {label!r} step {i} IK failed: {pe * 1000:.2f} mm / {re:.2f} deg")
        _check_joint_abs_limits(q_i, joint_abs_limits_deg, f"Cartesian segment {label!r} step {i}")
        if i > 0:
            step_deg = float(np.max(np.abs(np.degrees(q_i - q_prev))))
            if step_deg > float(max_step_deg):
                raise RuntimeError(
                    f"Cartesian segment {label!r} step {i} jump {step_deg:.2f} deg > {float(max_step_deg):.1f} deg"
                )
        fk_pos, _ = backend.body_pose_in_base(ee_link, q_i)
        min_ee_z = min(min_ee_z, float(fk_pos[2]))
        res = backend.check(q_i, stage=label)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Cartesian segment {label!r} step {i} returned non-finite collision distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < float(min_clearance_m):
            raise RuntimeError(
                f"Cartesian segment {label!r} failed collision preflight at step {i}: "
                f"{res.min_distance_m * 1000:.1f} mm < {float(min_clearance_m) * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
        q_prev = q_i
    max_dq_deg = float(np.max(np.abs(np.degrees(q_prev - q_init))))
    return CartesianPreflightResult(
        label=label,
        max_dq_deg=max_dq_deg,
        min_ee_z_mm=min_ee_z * 1000.0,
        min_dist_mm=min_dist * 1000.0,
        closest_pair=closest_pair,
        environment=closest_env,
    )


def check_blended_corner_clearance(
    backend: Any,
    pos_a_m: Sequence[float] | NDArray[np.floating[Any]],
    pos_corner_m: Sequence[float] | NDArray[np.floating[Any]],
    pos_b_m: Sequence[float] | NDArray[np.floating[Any]],
    yaw_a_deg: float,
    yaw_corner_deg: float,
    yaw_b_deg: float,
    q_corner: NDArray[np.floating[Any]],
    *,
    radius_m: float,
    label: str,
    ik_solver: IKSolverFn,
    ee_link: str = "link6",
    samples: int = 25,
    min_clearance_m: float = 0.010,
    max_ik_pos_err_m: float = 0.0005,
    max_ik_rot_err_deg: float = 0.15,
    joint_abs_limits_deg: Mapping[int, float] | None = None,
) -> CartesianPreflightResult:
    """Fail-closed quadratic Bezier corner-blend IK continuity and collision preflight."""
    if int(samples) < 1:
        raise ValueError(f"samples must be >= 1, got {samples!r}")
    pa = np.asarray(pos_a_m, dtype=np.float64).reshape(3)
    pc = np.asarray(pos_corner_m, dtype=np.float64).reshape(3)
    pb = np.asarray(pos_b_m, dtype=np.float64).reshape(3)
    v_in = pc - pa
    v_out = pb - pc
    d_in = float(np.linalg.norm(v_in))
    d_out = float(np.linalg.norm(v_out))
    if d_in < 1e-6 or d_out < 1e-6:
        raise RuntimeError(f"Blended corner {label!r} has degenerate segment length: in={d_in:.6f}, out={d_out:.6f}")
    u_in = v_in / d_in
    u_out = v_out / d_out
    r_eff = min(max(0.0, float(radius_m)), 0.45 * d_in, 0.45 * d_out)
    p_in = pc - r_eff * u_in
    p_out = pc + r_eff * u_out

    dyaw_in = _wrap180_deg(float(yaw_corner_deg) - float(yaw_a_deg))
    dyaw_out = _wrap180_deg(float(yaw_b_deg) - float(yaw_corner_deg))
    d_yc_in = -(r_eff / d_in) * dyaw_in
    d_yc_out = (r_eff / d_out) * dyaw_out

    q_prev = np.asarray(q_corner, dtype=np.float64).copy().reshape(-1)
    q_first: FloatArray | None = None
    min_dist = math.inf
    min_ee_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(int(samples) + 1):
        t = i / int(samples)
        omt = 1.0 - t
        pos_i = (omt * omt) * p_in + (2.0 * omt * t) * pc + (t * t) * p_out
        yaw_i = float(yaw_corner_deg) + (omt * omt) * d_yc_in + (t * t) * d_yc_out
        q_i, pe, re = ik_solver(flange_down_target_matrix(pos_i, yaw_i), q_prev)
        q_i = np.asarray(q_i, dtype=np.float64).reshape(-1)
        if pe > float(max_ik_pos_err_m) or re > float(max_ik_rot_err_deg):
            raise RuntimeError(f"Blended corner {label!r} step {i} IK failed: {pe * 1000:.2f} mm / {re:.2f} deg")
        _check_joint_abs_limits(q_i, joint_abs_limits_deg, f"Blended corner {label!r} step {i}")
        fk_pos, _ = backend.body_pose_in_base(ee_link, q_i)
        min_ee_z = min(min_ee_z, float(fk_pos[2]))
        res = backend.check(q_i, stage=label)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Blended corner {label!r} step {i} returned non-finite collision distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < float(min_clearance_m):
            raise RuntimeError(
                f"Blended corner {label!r} failed collision preflight at step {i}: "
                f"{res.min_distance_m * 1000:.1f} mm < {float(min_clearance_m) * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
        if q_first is None:
            q_first = q_i.copy()
        q_prev = q_i
    assert q_first is not None
    max_dq_deg = float(np.max(np.abs(np.degrees(q_prev - q_first))))
    return CartesianPreflightResult(
        label=label,
        max_dq_deg=max_dq_deg,
        min_ee_z_mm=min_ee_z * 1000.0,
        min_dist_mm=min_dist * 1000.0,
        closest_pair=closest_pair,
        environment=closest_env,
    )


__all__ = [
    "CartesianPreflightResult",
    "IKSolverFn",
    "check_blended_corner_clearance",
    "check_cartesian_segment_clearance",
    "flange_down_target_matrix",
    "solve_mujoco_pose_ik_dls",
]

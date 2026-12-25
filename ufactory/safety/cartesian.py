"""Task-agnostic Cartesian straight-line and corner-blend collision preflight helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ufactory.kinematics.orientation import so3_log, wrap_angle_deg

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


def _require_finite_scalar(value: float, name: str) -> float:
    scalar = float(value)
    if not math.isfinite(scalar):
        raise RuntimeError(f"{name} must be finite, got {value!r}")
    return scalar


def _require_finite_array(values: Sequence[float] | NDArray[np.floating[Any]], name: str) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"{name} contains non-finite values")
    return arr


def _pose_error_vec(t_cur: FloatArray, t_tgt: FloatArray) -> FloatArray:
    pos_err = t_tgt[:3, 3] - t_cur[:3, 3]
    r_err = t_tgt[:3, :3] @ t_cur[:3, :3].T
    rot_err = so3_log(_require_finite_array(r_err, "rotation matrix"))
    return np.asarray(np.concatenate([pos_err, rot_err]), dtype=np.float64)


def _check_joint_abs_limits(
    q_rad: FloatArray,
    joint_abs_limits_deg: Mapping[int, float] | None,
    context: str,
) -> None:
    if not np.all(np.isfinite(q_rad)):
        raise RuntimeError(f"{context} contains non-finite joint values")
    if not joint_abs_limits_deg:
        return
    for idx, limit_deg in joint_abs_limits_deg.items():
        lim = _require_finite_scalar(limit_deg, f"{context} joint limit")
        val_deg = math.degrees(float(q_rad[int(idx)]))
        if not math.isfinite(val_deg) or abs(val_deg) > lim:
            raise RuntimeError(f"{context} violates |J{int(idx) + 1}|<={lim:.1f} deg: {val_deg:.2f} deg")


def flange_down_target_matrix(
    pos_m: Sequence[float] | NDArray[np.floating[Any]],
    yaw_deg: float,
) -> FloatArray:
    """Build a 4x4 homogeneous target pose with gripper-down ``RPY=(pi, 0, yaw_rad)``."""
    pos = _require_finite_array(pos_m, "target position").reshape(3)
    yaw_rad = math.radians(_require_finite_scalar(yaw_deg, "yaw_deg"))
    cos_y = math.cos(yaw_rad)
    sin_y = math.sin(yaw_rad)
    target = np.eye(4, dtype=np.float64)
    target[:3, :3] = np.array(
        [
            [cos_y, sin_y, 0.0],
            [sin_y, -cos_y, 0.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    target[:3, 3] = pos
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
    """Solve damped least-squares pose IK using MuJoCo native ``mj_jacBody`` and quaternion math."""
    del eps  # Retained in signature for compatibility; Jacobian is computed analytically via mj_jacBody.
    target_pose = _require_finite_array(target_pose, "target_pose").reshape(4, 4)
    q = _require_finite_array(q_init, "q_init").copy().reshape(-1)
    joint_names_tuple = tuple(str(name) for name in joint_names)
    n_dof = len(joint_names_tuple)
    if q.shape[0] != n_dof:
        raise ValueError(f"expected q_init of length {n_dof}, got {q.shape[0]}")
    n_iters = int(max_iters)
    if n_iters < 0:
        raise ValueError(f"max_iters must be non-negative, got {max_iters!r}")
    backend_joints = getattr(backend, "joint_names", None)
    if backend_joints is not None and tuple(str(name) for name in backend_joints) != joint_names_tuple:
        raise ValueError(f"joint_names {joint_names_tuple!r} must match backend.joint_names {tuple(backend_joints)!r}")

    mujoco = backend.mujoco
    model = backend.model
    data = backend.data
    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, ee_link))
    if body_id < 0:
        raise ValueError(f"body {ee_link!r} missing from MuJoCo model")

    joint_ids: list[int] = []
    for name in joint_names_tuple:
        jid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))
        if jid < 0:
            raise ValueError(f"joint {name!r} missing from MuJoCo model")
        joint_ids.append(jid)
    dof_cols = [int(model.jnt_dofadr[jid]) for jid in joint_ids]
    lows = np.array([model.jnt_range[jid][0] for jid in joint_ids], dtype=np.float64)
    highs = np.array([model.jnt_range[jid][1] for jid in joint_ids], dtype=np.float64)
    if joint_abs_limits_deg:
        for idx, limit_deg in joint_abs_limits_deg.items():
            j_idx = int(idx)
            if not (0 <= j_idx < n_dof):
                raise ValueError(f"joint limit index {j_idx} out of range for {n_dof} joints")
            lim_val = _require_finite_scalar(limit_deg, f"joint_abs_limits_deg[{j_idx}]")
            if lim_val < 0.0:
                raise ValueError(f"joint limit for joint index {j_idx} must be non-negative, got {lim_val!r}")
            lim_rad = math.radians(lim_val)
            lows[j_idx] = max(lows[j_idx], -lim_rad)
            highs[j_idx] = min(highs[j_idx], lim_rad)
    if not (np.all(np.isfinite(lows)) and np.all(np.isfinite(highs)) and np.all(lows <= highs)):
        raise ValueError("joint limits have an empty or non-finite feasible intersection")

    q = np.clip(q, lows, highs)

    tgt_pos = np.ascontiguousarray(target_pose[:3, 3], dtype=np.float64)
    tgt_quat = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(tgt_quat, np.ascontiguousarray(target_pose[:3, :3], dtype=np.float64).reshape(-1))
    rot_body = np.empty(3, dtype=np.float64)
    err = np.empty(6, dtype=np.float64)
    jacp = np.zeros((3, int(model.nv)), dtype=np.float64)
    jacr = np.zeros((3, int(model.nv)), dtype=np.float64)
    jac = np.empty((6, n_dof), dtype=np.float64)
    damping_eye = 1e-4 * np.eye(6, dtype=np.float64)

    def _eval_error(q_vec: FloatArray) -> tuple[float, float]:
        data.qpos[:] = backend.full_q(q_vec)
        mujoco.mj_kinematics(model, data)
        err[:3] = tgt_pos - data.xpos[body_id]
        mujoco.mju_subQuat(rot_body, tgt_quat, data.xquat[body_id])
        err[3:] = data.xmat[body_id].reshape(3, 3) @ rot_body
        return float(np.linalg.norm(err[:3])), float(math.degrees(np.linalg.norm(err[3:])))

    for _ in range(n_iters):
        pos_err, rot_err_deg = _eval_error(q)
        if pos_err < 1e-5 and rot_err_deg < 0.005:
            return q.copy(), pos_err, rot_err_deg
        mujoco.mj_comPos(model, data)
        mujoco.mj_jacBody(model, data, jacp, jacr, body_id)
        jac[:3, :] = jacp[:, dof_cols]
        jac[3:, :] = jacr[:, dof_cols]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + damping_eye, err)
        max_step = float(np.max(np.abs(dq)))
        if max_step > 0.25:
            dq *= 0.25 / max_step
        q = np.clip(q + dq, lows, highs)

    pos_err, rot_err_deg = _eval_error(q)
    return q.copy(), pos_err, rot_err_deg


def _check_backend_clearance(
    backend: Any,
    q_rad: FloatArray,
    *,
    stage: str,
    gripper_drives: Sequence[float | None] | None,
) -> Any:
    if gripper_drives is None:
        return backend.check(q_rad, stage=stage)
    drives = tuple(gripper_drives)
    if not drives:
        raise ValueError("gripper_drives must be non-empty when provided")
    worst: Any = None
    for drive in drives:
        res = (
            backend.check(q_rad, stage=stage)
            if drive is None
            else backend.check(q_rad, stage=stage, gripper_drive=float(drive))
        )
        if not math.isfinite(res.min_distance_m):
            return res
        if worst is None or (res.colliding and not worst.colliding) or res.min_distance_m < worst.min_distance_m:
            worst = res
    return worst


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
    gripper_drives: Sequence[float | None] | None = None,
) -> CartesianPreflightResult:
    """Fail-closed Cartesian straight-line IK continuity and collision preflight."""
    if int(samples) < 1:
        raise ValueError(f"samples must be >= 1, got {samples!r}")
    p0 = _require_finite_array(pos_start_m, f"Cartesian segment {label!r} pos_start_m").reshape(3)
    p1 = _require_finite_array(pos_end_m, f"Cartesian segment {label!r} pos_end_m").reshape(3)
    yaw_s = _require_finite_scalar(yaw_start_deg, f"Cartesian segment {label!r} yaw_start_deg")
    yaw_e = _require_finite_scalar(yaw_end_deg, f"Cartesian segment {label!r} yaw_end_deg")
    min_clear = _require_finite_scalar(min_clearance_m, f"Cartesian segment {label!r} min_clearance_m")
    max_pe = _require_finite_scalar(max_ik_pos_err_m, f"Cartesian segment {label!r} max_ik_pos_err_m")
    max_re = _require_finite_scalar(max_ik_rot_err_deg, f"Cartesian segment {label!r} max_ik_rot_err_deg")
    max_step = _require_finite_scalar(max_step_deg, f"Cartesian segment {label!r} max_step_deg")
    dyaw_deg = wrap_angle_deg(yaw_e - yaw_s)
    q_init = _require_finite_array(q_start, f"Cartesian segment {label!r} q_start").copy().reshape(-1)
    q_prev = q_init.copy()
    max_dq_deg = 0.0
    min_dist = math.inf
    min_ee_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(int(samples) + 1):
        alpha = i / int(samples)
        pos_i = (1.0 - alpha) * p0 + alpha * p1
        yaw_i = yaw_s + alpha * dyaw_deg
        q_i, pe, re = ik_solver(flange_down_target_matrix(pos_i, yaw_i), q_prev.copy())
        q_i = np.asarray(q_i, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(q_i)):
            raise RuntimeError(f"Cartesian segment {label!r} step {i} returned non-finite joint values")
        pe_val = float(pe)
        re_val = float(re)
        if not math.isfinite(pe_val) or not math.isfinite(re_val) or pe_val > max_pe or re_val > max_re:
            raise RuntimeError(
                f"Cartesian segment {label!r} step {i} IK failed: {pe_val * 1000:.2f} mm / {re_val:.2f} deg"
            )
        _check_joint_abs_limits(q_i, joint_abs_limits_deg, f"Cartesian segment {label!r} step {i}")
        step_deg = float(np.max(np.abs(np.degrees(q_i - q_prev))))
        if not math.isfinite(step_deg) or step_deg > max_step:
            raise RuntimeError(f"Cartesian segment {label!r} step {i} jump {step_deg:.2f} deg > {max_step:.1f} deg")
        fk_pos, _ = backend.body_pose_in_base(ee_link, q_i)
        fk_arr = np.asarray(fk_pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(fk_arr)):
            raise RuntimeError(f"Cartesian segment {label!r} step {i} returned non-finite FK position")
        min_ee_z = min(min_ee_z, float(fk_arr[2]))
        res = _check_backend_clearance(backend, q_i, stage=label, gripper_drives=gripper_drives)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Cartesian segment {label!r} step {i} returned non-finite collision distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < min_clear:
            raise RuntimeError(
                f"Cartesian segment {label!r} failed collision preflight at step {i}: "
                f"{res.min_distance_m * 1000:.1f} mm < {min_clear * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
        max_dq_deg = max(max_dq_deg, float(np.max(np.abs(np.degrees(q_i - q_init)))))
        q_prev = q_i.copy()
    return CartesianPreflightResult(
        label=label,
        max_dq_deg=max_dq_deg,
        min_ee_z_mm=min_ee_z * 1000.0,
        min_dist_mm=min_dist * 1000.0,
        closest_pair=closest_pair,
        environment=closest_env,
    )


def clamp_blend_radius_m(
    pos_a_m: Sequence[float] | NDArray[np.floating[Any]],
    pos_corner_m: Sequence[float] | NDArray[np.floating[Any]],
    pos_b_m: Sequence[float] | NDArray[np.floating[Any]],
    radius_m: float,
    *,
    max_fraction: float = 0.45,
) -> float:
    """Clamp a non-negative blend radius to ``max_fraction`` of adjacent segment lengths."""
    pa = _require_finite_array(pos_a_m, "blend pos_a_m").reshape(3)
    pc = _require_finite_array(pos_corner_m, "blend pos_corner_m").reshape(3)
    pb = _require_finite_array(pos_b_m, "blend pos_b_m").reshape(3)
    rad_val = _require_finite_scalar(radius_m, "blend radius_m")
    frac = _require_finite_scalar(max_fraction, "blend max_fraction")
    if rad_val < 0.0:
        raise RuntimeError(f"Blended corner radius_m must be non-negative, got {rad_val!r}")
    if not (0.0 < frac <= 0.5):
        raise ValueError(f"max_fraction must lie in (0, 0.5], got {frac!r}")
    d_in = float(np.linalg.norm(pc - pa))
    d_out = float(np.linalg.norm(pb - pc))
    if d_in < 1e-6 or d_out < 1e-6:
        raise RuntimeError(f"Blended corner has degenerate segment length: in={d_in:.6f}, out={d_out:.6f}")
    return min(rad_val, frac * d_in, frac * d_out)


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
    max_step_deg: float = 20.0,
    joint_abs_limits_deg: Mapping[int, float] | None = None,
    gripper_drives: Sequence[float | None] | None = None,
) -> CartesianPreflightResult:
    """Fail-closed quadratic Bezier corner-blend IK continuity and collision preflight."""
    if int(samples) < 1:
        raise ValueError(f"samples must be >= 1, got {samples!r}")
    pa = _require_finite_array(pos_a_m, f"Blended corner {label!r} pos_a_m").reshape(3)
    pc = _require_finite_array(pos_corner_m, f"Blended corner {label!r} pos_corner_m").reshape(3)
    pb = _require_finite_array(pos_b_m, f"Blended corner {label!r} pos_b_m").reshape(3)
    yaw_a = _require_finite_scalar(yaw_a_deg, f"Blended corner {label!r} yaw_a_deg")
    yaw_c = _require_finite_scalar(yaw_corner_deg, f"Blended corner {label!r} yaw_corner_deg")
    yaw_b = _require_finite_scalar(yaw_b_deg, f"Blended corner {label!r} yaw_b_deg")
    rad_val = _require_finite_scalar(radius_m, f"Blended corner {label!r} radius_m")
    min_clear = _require_finite_scalar(min_clearance_m, f"Blended corner {label!r} min_clearance_m")
    max_pe = _require_finite_scalar(max_ik_pos_err_m, f"Blended corner {label!r} max_ik_pos_err_m")
    max_re = _require_finite_scalar(max_ik_rot_err_deg, f"Blended corner {label!r} max_ik_rot_err_deg")
    max_step = _require_finite_scalar(max_step_deg, f"Blended corner {label!r} max_step_deg")
    v_in = pc - pa
    v_out = pb - pc
    d_in = float(np.linalg.norm(v_in))
    d_out = float(np.linalg.norm(v_out))
    if d_in < 1e-6 or d_out < 1e-6:
        raise RuntimeError(f"Blended corner {label!r} has degenerate segment length: in={d_in:.6f}, out={d_out:.6f}")
    if rad_val < 0.0:
        raise RuntimeError(f"Blended corner {label!r} radius_m must be non-negative, got {rad_val!r}")
    max_rad = 0.45 * min(d_in, d_out)
    if rad_val > max_rad + 1e-9:
        raise RuntimeError(
            f"Blended corner {label!r} radius_m {rad_val * 1000:.2f} mm exceeds 45% segment limit {max_rad * 1000:.2f} mm"
        )
    u_in = v_in / d_in
    u_out = v_out / d_out
    r_eff = min(rad_val, max_rad)
    p_in = pc - r_eff * u_in
    p_out = pc + r_eff * u_out

    dyaw_in = wrap_angle_deg(yaw_c - yaw_a)
    dyaw_out = wrap_angle_deg(yaw_b - yaw_c)
    d_yc_in = -(r_eff / d_in) * dyaw_in
    d_yc_out = (r_eff / d_out) * dyaw_out

    q_corner_arr = _require_finite_array(q_corner, f"Blended corner {label!r} q_corner").copy().reshape(-1)
    q_prev = q_corner_arr.copy()
    q_ref: FloatArray | None = q_corner_arr if r_eff == 0.0 else None
    max_dq_deg = 0.0
    min_dist = math.inf
    min_ee_z = math.inf
    closest_pair = ""
    closest_env = False
    for i in range(int(samples) + 1):
        t = i / int(samples)
        omt = 1.0 - t
        pos_i = (omt * omt) * p_in + (2.0 * omt * t) * pc + (t * t) * p_out
        yaw_i = yaw_c + (omt * omt) * d_yc_in + (t * t) * d_yc_out
        q_i, pe, re = ik_solver(flange_down_target_matrix(pos_i, yaw_i), q_prev.copy())
        q_i = np.asarray(q_i, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(q_i)):
            raise RuntimeError(f"Blended corner {label!r} step {i} returned non-finite joint values")
        pe_val = float(pe)
        re_val = float(re)
        if not math.isfinite(pe_val) or not math.isfinite(re_val) or pe_val > max_pe or re_val > max_re:
            raise RuntimeError(
                f"Blended corner {label!r} step {i} IK failed: {pe_val * 1000:.2f} mm / {re_val:.2f} deg"
            )
        _check_joint_abs_limits(q_i, joint_abs_limits_deg, f"Blended corner {label!r} step {i}")
        if i > 0 or r_eff == 0.0:
            step_deg = float(np.max(np.abs(np.degrees(q_i - q_prev))))
            if not math.isfinite(step_deg) or step_deg > max_step:
                raise RuntimeError(f"Blended corner {label!r} step {i} jump {step_deg:.2f} deg > {max_step:.1f} deg")
        fk_pos, _ = backend.body_pose_in_base(ee_link, q_i)
        fk_arr = np.asarray(fk_pos, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(fk_arr)):
            raise RuntimeError(f"Blended corner {label!r} step {i} returned non-finite FK position")
        min_ee_z = min(min_ee_z, float(fk_arr[2]))
        res = _check_backend_clearance(backend, q_i, stage=label, gripper_drives=gripper_drives)
        if not math.isfinite(res.min_distance_m):
            raise RuntimeError(f"Blended corner {label!r} step {i} returned non-finite collision distance")
        if res.min_distance_m < min_dist:
            min_dist = float(res.min_distance_m)
            closest_pair = f"{res.link_a}<->{res.link_b}"
            closest_env = bool(res.environment)
        if res.colliding or res.min_distance_m < min_clear:
            raise RuntimeError(
                f"Blended corner {label!r} failed collision preflight at step {i}: "
                f"{res.min_distance_m * 1000:.1f} mm < {min_clear * 1000:.1f} mm "
                f"({res.link_a}<->{res.link_b}, env={res.environment})"
            )
        if q_ref is None:
            q_ref = q_i.copy()
        max_dq_deg = max(max_dq_deg, float(np.max(np.abs(np.degrees(q_i - q_ref)))))
        q_prev = q_i.copy()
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
    "clamp_blend_radius_m",
    "flange_down_target_matrix",
    "solve_mujoco_pose_ik_dls",
]

"""Thin Torch-free wrapper around Genesis 1.7.0+ batched GPU motion planning."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np

from ufactory.simulation.compat import require_batched_motion_planner

_QUAT_MIN_NORM = 1e-12


def _normalize_quat_to_wxyz(quat: Any, *, input_order: str) -> Any:
    """Validate quaternion shape/finiteness/norm and convert XYZW inputs to Genesis WXYZ."""

    if input_order not in {"xyzw", "wxyz"}:
        raise ValueError(f"unsupported quaternion order: {input_order!r}")

    if hasattr(quat, "isfinite"):
        dtype = getattr(quat, "dtype", None)
        if dtype is not None and (dtype is bool or "bool" in str(dtype)):
            raise ValueError("goal quaternion must contain floating-point values")
        if dtype is not None and not getattr(dtype, "is_floating_point", True):
            raise ValueError("goal quaternion tensor must be floating-point")
        shape = tuple(quat.shape)
        if len(shape) not in (1, 2) or shape[-1] != 4:
            raise ValueError(f"goal quaternion must have shape (4,) or (B, 4); got {shape}")
        if not bool(quat.isfinite().all().item()):
            raise ValueError("goal quaternion must contain only finite values")
        norms = (quat * quat).sum(dim=-1).sqrt()
        if not bool((norms > _QUAT_MIN_NORM).all().item()):
            raise ValueError("goal quaternion must have non-zero norm")
        if input_order == "xyzw":
            return quat[..., [3, 0, 1, 2]]
        return quat

    arr = np.asarray(quat)
    if arr.dtype.kind == "b" or not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError("goal quaternion must contain real numeric values")
    if arr.ndim not in (1, 2) or arr.shape[-1] != 4:
        raise ValueError(f"goal quaternion must have shape (4,) or (B, 4); got {arr.shape}")
    out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    arr_f = np.asarray(arr, dtype=out_dtype)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError("goal quaternion must contain only finite values")
    norms_np = np.linalg.norm(arr_f, axis=-1)
    if not np.all(norms_np > _QUAT_MIN_NORM):
        raise ValueError("goal quaternion must have non-zero norm")
    if input_order == "xyzw":
        return np.ascontiguousarray(arr_f[..., [3, 0, 1, 2]])
    return np.ascontiguousarray(arr_f)


def _is_real_scalar(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating))


def _build_vel_limit_override(vel_limit_rad_s: Any, prev_limit: Any) -> Any:
    """Validate and broadcast a positive velocity-limit override to match ``prev_limit``."""

    prev_shape = tuple(prev_limit.shape)
    if len(prev_shape) not in (1, 2):
        raise ValueError(f"expected 1D or 2D DOF velocity limit array; got shape {prev_shape}")
    n_dofs = int(prev_shape[-1])

    if _is_real_scalar(vel_limit_rad_s):
        scalar = float(vel_limit_rad_s)
        if not math.isfinite(scalar) or scalar <= 0.0:
            raise ValueError(f"vel_limit_rad_s must be finite and positive; got {vel_limit_rad_s!r}")
        if hasattr(prev_limit, "new_full"):
            return prev_limit.new_full(prev_shape, scalar)
        return np.full(prev_shape, scalar, dtype=np.float32)

    raw: Any = vel_limit_rad_s
    if hasattr(raw, "detach"):
        raw = raw.detach().cpu().numpy()
    arr = np.asarray(raw)
    if arr.dtype.kind == "b" or not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError("vel_limit_rad_s must be a positive real scalar or 1D numeric sequence")
    if arr.ndim != 1 or arr.shape[0] != n_dofs:
        raise ValueError(f"vel_limit_rad_s expected length {n_dofs}; got shape {arr.shape}")
    arr_f = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr_f)) or not np.all(arr_f > 0.0):
        raise ValueError("vel_limit_rad_s entries must be finite and positive")

    if hasattr(prev_limit, "new_tensor"):
        vec = prev_limit.new_tensor(arr_f.tolist())
        return vec.expand(prev_shape).clone()
    return np.broadcast_to(arr_f.astype(np.float32), prev_shape).copy()


def _validate_non_bool_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    parsed = int(value)
    if parsed < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return parsed


def plan_entity_path(
    robot: Any,
    *,
    qpos_goal: Any | None = None,
    qpos_start: Any | None = None,
    goal_link: Any | None = None,
    goal_pos: Any | None = None,
    goal_quat_xyzw: Any | None = None,
    goal_quat_wxyz: Any | None = None,
    vel_limit_rad_s: float | Sequence[float] | np.ndarray | None = None,
    vel_limit_dofs_idx_local: Sequence[int] | None = None,
    num_waypoints: int | None = None,
    max_retry: int = 4,
    safety_margin: float = 0.005,
    ignore_collision: bool = False,
    envs_idx: Any | None = None,
    ee_link_name: str | None = None,
    with_entity: Any | None = None,
    attach_held_entities: bool = True,
    seed: int | None = None,
) -> Any:
    """Plan a certified collision-free trajectory via Genesis 1.7.0+ ``RigidEntity.plan_path``.

    Accepts either a joint-space goal (``qpos_goal``) or a Cartesian goal (``goal_link`` plus
    ``goal_pos`` and/or orientation). Project-standard ``goal_quat_xyzw`` is converted to Genesis
    ``wxyz``. When ``vel_limit_rad_s`` is provided, the entity's DOF velocity limits are
    temporarily overridden and restored in a ``finally`` block regardless of planning outcome.
    """

    require_batched_motion_planner(robot)

    if goal_quat_xyzw is not None and goal_quat_wxyz is not None:
        raise ValueError("Specify at most one of 'goal_quat_xyzw' or 'goal_quat_wxyz'.")

    has_cartesian = goal_pos is not None or goal_quat_xyzw is not None or goal_quat_wxyz is not None
    if (qpos_goal is None) == (not has_cartesian):
        raise ValueError("Specify exactly one of 'qpos_goal' or a Cartesian goal ('goal_pos'/'goal_quat_*').")
    if has_cartesian and goal_link is None:
        raise ValueError("'goal_link' is required for a Cartesian goal.")
    if (ee_link_name is None) != (with_entity is None):
        raise ValueError("'ee_link_name' and 'with_entity' must be specified together.")

    if not _is_real_scalar(safety_margin):
        raise ValueError("safety_margin must be a finite non-negative real number")
    margin_f = float(safety_margin)
    if not math.isfinite(margin_f) or margin_f < 0.0:
        raise ValueError("safety_margin must be a finite non-negative real number")

    max_retry_i = _validate_non_bool_int(max_retry, "max_retry", minimum=0)
    num_waypoints_i = (
        None if num_waypoints is None else _validate_non_bool_int(num_waypoints, "num_waypoints", minimum=2)
    )

    goal_quat: Any | None = None
    if goal_quat_xyzw is not None:
        goal_quat = _normalize_quat_to_wxyz(goal_quat_xyzw, input_order="xyzw")
    elif goal_quat_wxyz is not None:
        goal_quat = _normalize_quat_to_wxyz(goal_quat_wxyz, input_order="wxyz")

    plan_kwargs: dict[str, Any] = {
        "qpos_goal": qpos_goal,
        "qpos_start": qpos_start,
        "num_waypoints": num_waypoints_i,
        "max_retry": max_retry_i,
        "safety_margin": margin_f,
        "ignore_collision": bool(ignore_collision),
        "envs_idx": envs_idx,
        "goal_link": goal_link,
        "goal_pos": goal_pos,
        "goal_quat": goal_quat,
        "ee_link_name": ee_link_name,
        "with_entity": with_entity,
        "attach_held_entities": bool(attach_held_entities),
        "seed": seed,
    }

    if vel_limit_rad_s is None:
        return robot.plan_path(**plan_kwargs)

    prev = robot.get_dofs_vel_limit(dofs_idx_local=vel_limit_dofs_idx_local)
    prev_backup = prev.clone() if hasattr(prev, "clone") else np.array(prev, copy=True)
    override = _build_vel_limit_override(vel_limit_rad_s, prev)
    try:
        robot.set_dofs_vel_limit(override, dofs_idx_local=vel_limit_dofs_idx_local)
        return robot.plan_path(**plan_kwargs)
    finally:
        robot.set_dofs_vel_limit(prev_backup, dofs_idx_local=vel_limit_dofs_idx_local)


__all__ = [
    "plan_entity_path",
    "require_batched_motion_planner",
]

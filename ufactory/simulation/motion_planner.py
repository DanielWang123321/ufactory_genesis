"""Thin Torch-free wrapper around Genesis 1.7.0+ batched GPU motion planning."""

from __future__ import annotations

import math
from collections.abc import Sequence
from numbers import Integral
from typing import Any

import numpy as np

from ufactory.simulation.compat import normalize_envs_idx, require_batched_motion_planner

_QUAT_MIN_NORM = 1e-12


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool; got {type(value).__name__}")
    return bool(value)


def _resolve_entity_n_qs(robot: Any) -> int | None:
    n_qs = getattr(robot, "n_qs", None)
    if n_qs is None:
        return None
    if isinstance(n_qs, bool) or not isinstance(n_qs, Integral) or int(n_qs) <= 0:
        raise ValueError(f"robot.n_qs must be a positive integer; got {n_qs!r}")
    return int(n_qs)


def _resolve_entity_n_envs(robot: Any) -> int | None:
    solver = getattr(robot, "solver", None) or getattr(robot, "_solver", None)
    for candidate in (
        getattr(solver, "n_envs", None),
        getattr(getattr(robot, "scene", None), "n_envs", None),
        getattr(robot, "n_envs", None),
    ):
        if candidate is None:
            continue
        if isinstance(candidate, bool):
            raise ValueError(f"robot environment count must be a non-negative integer; got {candidate!r}")
        if isinstance(candidate, Integral):
            parsed = int(candidate)
            if parsed < 0:
                raise ValueError(f"robot environment count must be a non-negative integer; got {parsed}")
            return parsed
    return None


def _resolve_selected_envs_count(envs_idx: Any, n_envs: int | None) -> int | None:
    if n_envs == 0:
        if envs_idx is not None:
            raise ValueError("envs_idx is not supported for a non-parallelized scene (n_envs=0)")
        return 1
    if envs_idx is None:
        return n_envs
    if isinstance(envs_idx, slice):
        if n_envs is None:
            return None
        count = len(range(*envs_idx.indices(n_envs)))
    elif isinstance(envs_idx, range):
        if n_envs is not None and len(envs_idx) > 0:
            if min(envs_idx) < -n_envs or max(envs_idx) >= n_envs:
                raise ValueError(f"envs_idx out of range for n_envs={n_envs}")
        count = len(envs_idx)
    elif not isinstance(envs_idx, bool) and isinstance(envs_idx, Integral):
        if n_envs is not None and not (-n_envs <= int(envs_idx) < n_envs):
            raise ValueError(f"envs_idx out of range for n_envs={n_envs}")
        count = 1
    elif isinstance(envs_idx, (list, tuple)) and len(envs_idx) == 0:
        count = 0
    else:
        raw: Any = envs_idx
        if hasattr(raw, "detach"):
            raw = raw.detach().cpu().numpy()
        arr = np.asarray(raw)
        if arr.dtype == np.bool_:
            if arr.ndim != 1:
                raise ValueError(f"boolean envs_idx mask must be 1D; got shape {arr.shape}")
            if n_envs is not None and arr.shape[0] != n_envs:
                raise ValueError(f"boolean envs_idx mask must have shape ({n_envs},); got {arr.shape}")
            count = int(arr.sum())
        elif np.issubdtype(arr.dtype, np.integer):
            if arr.ndim not in (0, 1):
                raise ValueError(f"integer envs_idx must be 0D or 1D; got shape {arr.shape}")
            flat = arr.reshape(-1)
            if n_envs is not None and flat.size > 0 and not np.all((flat >= -n_envs) & (flat < n_envs)):
                raise ValueError(f"envs_idx out of range for n_envs={n_envs}")
            count = int(flat.size)
        else:
            raise ValueError("envs_idx must be integer indices, a slice/range, or a boolean mask")
    if count == 0:
        raise ValueError("envs_idx must select at least one environment")
    return count


def _validate_plan_array(
    value: Any,
    name: str,
    *,
    expected_last_dim: int | None,
    expected_batch: int | None,
) -> tuple[Any, tuple[int, ...]]:
    """Validate finiteness, rank (1D broadcast or 2D batch), last dimension, and batch size."""

    if hasattr(value, "isfinite"):
        dtype = getattr(value, "dtype", None)
        if dtype is not None:
            dtype_str = str(dtype)
            if dtype is bool or "bool" in dtype_str:
                raise ValueError(f"{name} must contain real numeric values")
            if bool(getattr(dtype, "is_complex", False)) or "complex" in dtype_str:
                raise ValueError(f"{name} must contain real numeric values")
        shape = tuple(int(d) for d in value.shape)
        if len(shape) not in (1, 2) or shape[-1] < 1:
            raise ValueError(f"{name} must be 1D or 2D with non-empty last dimension; got {shape}")
        if expected_last_dim is not None and shape[-1] != expected_last_dim:
            raise ValueError(f"{name} must have shape ({expected_last_dim},) or (B, {expected_last_dim}); got {shape}")
        if len(shape) == 2 and expected_batch is not None and shape[0] != expected_batch:
            raise ValueError(f"{name} batch size {shape[0]} does not match selected environment count {expected_batch}")
        if not bool(value.isfinite().all().item()):
            raise ValueError(f"{name} must contain only finite values")
        return value, shape

    arr = np.asarray(value)
    if arr.dtype.kind == "b" or not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f"{name} must contain real numeric values")
    shape = tuple(int(d) for d in arr.shape)
    if len(shape) not in (1, 2) or shape[-1] < 1:
        raise ValueError(f"{name} must be 1D or 2D with non-empty last dimension; got {shape}")
    if expected_last_dim is not None and shape[-1] != expected_last_dim:
        raise ValueError(f"{name} must have shape ({expected_last_dim},) or (B, {expected_last_dim}); got {shape}")
    if len(shape) == 2 and expected_batch is not None and shape[0] != expected_batch:
        raise ValueError(f"{name} batch size {shape[0]} does not match selected environment count {expected_batch}")
    out_dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float64
    arr_f = np.asarray(arr, dtype=out_dtype)
    if not np.all(np.isfinite(arr_f)):
        raise ValueError(f"{name} must contain only finite values")
    return np.ascontiguousarray(arr_f), shape


def _normalize_quat_to_wxyz(quat: Any, *, input_order: str, expected_batch: int | None = None) -> Any:
    """Validate quaternion shape/batch/finiteness/norm and convert XYZW inputs to Genesis WXYZ."""

    if input_order not in {"xyzw", "wxyz"}:
        raise ValueError(f"unsupported quaternion order: {input_order!r}")

    if hasattr(quat, "isfinite"):
        dtype = getattr(quat, "dtype", None)
        if dtype is not None and (dtype is bool or "bool" in str(dtype)):
            raise ValueError("goal quaternion must contain floating-point values")
        if dtype is not None and not getattr(dtype, "is_floating_point", True):
            raise ValueError("goal quaternion tensor must be floating-point")
        shape = tuple(int(d) for d in quat.shape)
        if len(shape) not in (1, 2) or shape[-1] != 4:
            raise ValueError(f"goal quaternion must have shape (4,) or (B, 4); got {shape}")
        if len(shape) == 2 and expected_batch is not None and shape[0] != expected_batch:
            raise ValueError(
                f"goal quaternion batch size {shape[0]} does not match selected environment count {expected_batch}"
            )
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
    if arr.ndim == 2 and expected_batch is not None and arr.shape[0] != expected_batch:
        raise ValueError(
            f"goal quaternion batch size {arr.shape[0]} does not match selected environment count {expected_batch}"
        )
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

    Accepts either a joint-space goal (``qpos_goal``) or a full 6-DoF Cartesian goal (``goal_link``,
    ``goal_pos``, and one of ``goal_quat_xyzw`` / ``goal_quat_wxyz``). Partial Cartesian goals are
    rejected because Genesis 1.7.0 always solves and certifies both position and orientation.
    Project-standard ``goal_quat_xyzw`` is converted to Genesis ``wxyz``.

    Broadcasting rules for ``qpos_start``, ``qpos_goal``, ``goal_pos``, and ``goal_quat_*``:
    1D inputs ``(D,)`` must match the target last dimension exactly and broadcast across all
    selected environments; 2D inputs ``(B, D)`` must match both the last dimension and the
    selected environment count. When ``vel_limit_rad_s`` is provided, the entity's DOF velocity
    limits are temporarily overridden and restored in a ``finally`` block regardless of outcome.
    """

    require_batched_motion_planner(robot)

    if goal_quat_xyzw is not None and goal_quat_wxyz is not None:
        raise ValueError("Specify at most one of 'goal_quat_xyzw' or 'goal_quat_wxyz'.")

    has_quat = goal_quat_xyzw is not None or goal_quat_wxyz is not None
    has_cartesian = goal_pos is not None or has_quat
    if (qpos_goal is None) == (not has_cartesian):
        raise ValueError("Specify exactly one of 'qpos_goal' or a Cartesian goal ('goal_pos' and 'goal_quat_*').")
    if qpos_goal is not None and goal_link is not None:
        raise ValueError("'goal_link' cannot be combined with 'qpos_goal'.")
    if has_cartesian:
        if goal_link is None:
            raise ValueError("'goal_link' is required for a Cartesian goal.")
        if goal_pos is None or not has_quat:
            raise ValueError(
                "Cartesian goals require both 'goal_pos' and orientation ('goal_quat_xyzw' or 'goal_quat_wxyz') "
                "because Genesis 1.7.0 always solves and certifies full 6-DoF pose goals."
            )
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
    ignore_collision_b = _validate_bool(ignore_collision, "ignore_collision")
    attach_held_entities_b = _validate_bool(attach_held_entities, "attach_held_entities")
    seed_i: int | None
    if seed is None:
        seed_i = None
    elif isinstance(seed, bool) or not isinstance(seed, Integral):
        raise ValueError("seed must be an integer")
    else:
        seed_i = int(seed)

    normalized_envs_idx = normalize_envs_idx(envs_idx)
    n_qs = _resolve_entity_n_qs(robot)
    n_envs = _resolve_entity_n_envs(robot)
    b_plan = _resolve_selected_envs_count(normalized_envs_idx, n_envs)

    qpos_start_val: Any | None = None
    start_shape: tuple[int, ...] | None = None
    if qpos_start is not None:
        qpos_start_val, start_shape = _validate_plan_array(
            qpos_start, "qpos_start", expected_last_dim=n_qs, expected_batch=b_plan
        )

    qpos_goal_val: Any | None = None
    goal_shape: tuple[int, ...] | None = None
    if qpos_goal is not None:
        qpos_goal_val, goal_shape = _validate_plan_array(
            qpos_goal, "qpos_goal", expected_last_dim=n_qs, expected_batch=b_plan
        )

    if start_shape is not None and goal_shape is not None and n_qs is None and start_shape[-1] != goal_shape[-1]:
        raise ValueError(f"qpos_start last dimension ({start_shape[-1]}) does not match qpos_goal ({goal_shape[-1]})")

    goal_pos_val: Any | None = None
    pos_shape: tuple[int, ...] | None = None
    if goal_pos is not None:
        goal_pos_val, pos_shape = _validate_plan_array(goal_pos, "goal_pos", expected_last_dim=3, expected_batch=b_plan)

    goal_quat: Any | None = None
    quat_shape: tuple[int, ...] | None = None
    if goal_quat_xyzw is not None:
        goal_quat = _normalize_quat_to_wxyz(goal_quat_xyzw, input_order="xyzw", expected_batch=b_plan)
    elif goal_quat_wxyz is not None:
        goal_quat = _normalize_quat_to_wxyz(goal_quat_wxyz, input_order="wxyz", expected_batch=b_plan)
    if goal_quat is not None:
        quat_shape = tuple(int(d) for d in goal_quat.shape)

    batch_sizes = {
        name: shape[0]
        for name, shape in (
            ("qpos_start", start_shape),
            ("qpos_goal", goal_shape),
            ("goal_pos", pos_shape),
            ("goal_quat", quat_shape),
        )
        if shape is not None and len(shape) == 2
    }
    if len(set(batch_sizes.values())) > 1:
        raise ValueError(f"2D planning inputs must have matching batch sizes; got {batch_sizes}")

    plan_kwargs: dict[str, Any] = {
        "qpos_goal": qpos_goal_val,
        "qpos_start": qpos_start_val,
        "num_waypoints": num_waypoints_i,
        "max_retry": max_retry_i,
        "safety_margin": margin_f,
        "ignore_collision": ignore_collision_b,
        "envs_idx": normalized_envs_idx,
        "goal_link": goal_link,
        "goal_pos": goal_pos_val,
        "goal_quat": goal_quat,
        "ee_link_name": ee_link_name,
        "with_entity": with_entity,
        "attach_held_entities": attach_held_entities_b,
        "seed": seed_i,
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

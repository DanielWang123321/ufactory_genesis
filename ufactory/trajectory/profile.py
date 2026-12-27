"""Time-parameterized trajectory profiles for UFACTORY trajectory programs.

The runtime kernel here is a self-contained NumPy implementation of the
*linear-segment-with-parabolic-blends* (LSPB / trapezoidal) velocity law and a
Cartesian-linear task-space profile. For xArm ``MODE_SERVO`` this host-side
sampling is the safety-critical time law: ``set_servo_angle_j`` and
``set_servo_cartesian`` refresh absolute targets, and their SDK
``speed``/``mvacc``/``mvtime`` fields are reserved. The same absolute target
stream replayed in simulation (Genesis PD) and on the real arm is aligned per
tick by construction.

All profile math in this module is plain NumPy.

Unit policy
------------
* joint space (``MoveJ``): rad / rad·s⁻¹ / rad·s⁻²
* Cartesian task space (``MoveL``, flange / configured EE in robot base frame):
  m / m·s⁻¹ / m·s⁻²
* gripper gap (``Gripper``): m (two-finger physical gap)
"""

from __future__ import annotations

import math

import numpy as np

from ufactory.control.lspb import (
    LSPB_EPS,
    joint_lspb_trajectory,
    lspb_acceleration,
    lspb_alpha_for_duration,
    lspb_displacement,
    lspb_duration,
    lspb_velocity,
    sample_grid,
)
from ufactory.types import FloatArray

DEFAULT_LINK_LINEAR_REACH_M = 0.4


def joint_lspb_samples(
    q0: FloatArray,
    q1: FloatArray,
    *,
    rate: float,
    v_max: float,
    a_max: float,
) -> tuple[FloatArray, int, float]:
    """Synchronized multi-DOF LSPB joint trajectory sampled at ``rate``.

    All DOFs share one duration (the bottleneck DOF), so joint endpoints are
    reached simultaneously. Returns ``(Q[N, ndof], N, duration_s)`` where the
    last row equals ``q1`` and row 0 is the first streamed target after ``q0``.
    """
    q, _, _, n, duration = joint_lspb_trajectory(q0, q1, rate=rate, v_max=v_max, a_max=a_max)
    return q, n, duration


def linear_cartesian_samples(
    p0: FloatArray,
    p1: FloatArray,
    *,
    rate: float,
    v_max: float,
    a_max: float,
) -> tuple[FloatArray, int, float]:
    """Cartesian straight-line LSPB profile (EE xyz in robot base frame).

    Path is the straight segment ``p0 -> p1``; scalar progress along the line
    follows an LSPB velocity law (trapezoidal/triangular). Orientation is owned
    by the executor or task template, so only ``xyz`` is parameterized. Returns
    ``(P[N, 3], N, duration_s)`` with the last row equal to ``p1``.
    """
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    p1 = np.asarray(p1, dtype=np.float64).reshape(3)
    vec = p1 - p0
    length = float(np.linalg.norm(vec))
    if length < LSPB_EPS:
        return p1.reshape(1, -1).copy(), 1, 0.0
    duration = lspb_duration(length, v_max, a_max)
    if duration <= LSPB_EPS:
        duration = max(LSPB_EPS, length / max(v_max, LSPB_EPS))
    n = max(1, int(math.ceil(duration * rate - LSPB_EPS)))
    duration = float(n) / float(rate)
    u = sample_grid(n)
    alpha = lspb_alpha_for_duration(length, v_max, a_max, duration)
    disp = lspb_displacement(u, length, alpha)
    direction = vec / length
    pts = p0 + disp[:, None] * direction[None, :]
    return pts, n, duration


def gap_lspb_samples(
    gap_start: float,
    gap_end: float,
    *,
    rate: float,
    duration_s: float,
    a_max: float = 0.5,
) -> tuple[FloatArray, int, float]:
    """Gripper G2 gap interpolation (m) as a parabolic-blend profile.

    Returns gap targets (m) sampled at ``rate`` over ``duration_s``. The gap
    distance is fit into the fixed duration under the accel bound ``a_max`` (a
    generous cruise cap is used, so the blend is bounded by acceleration); the
    velocity is zero at both endpoints.
    """
    d = abs(float(gap_end) - float(gap_start))
    duration = float(duration_s)
    if duration <= LSPB_EPS:
        return np.array([[float(gap_end)]], dtype=np.float64), 1, 0.0
    if d < LSPB_EPS:
        n = max(1, int(math.ceil(duration * rate - LSPB_EPS)))
        duration = float(n) / float(rate)
        return np.full((n, 1), float(gap_end), dtype=np.float64), n, duration
    n = max(1, int(math.ceil(duration * rate - LSPB_EPS)))
    duration = float(n) / float(rate)
    u = sample_grid(n)
    v_cap = d / duration + a_max * duration
    alpha = lspb_alpha_for_duration(d, v_cap, a_max, duration)
    disp = lspb_displacement(u, d, alpha)
    s = 1.0 if gap_end >= gap_start else -1.0
    # The blend never leaves [start, end]; clip float round-off (0.022 + 0.063 = 0.08500000000000005), which would
    # otherwise exceed the gripper's configured open gap and be rejected by the real gripper adapter.
    lo, hi = sorted((float(gap_start), float(gap_end)))
    gaps = np.clip(float(gap_start) + s * disp, lo, hi)
    return gaps.reshape(-1, 1), n, duration


def joint_limits(speed_rad_s: float, mvacc_rad_s2: float) -> tuple[float, float]:
    """Map (speed, mvacc) to (v_max, a_max) for joint-space (MoveJ) profiles."""
    v = float(speed_rad_s)
    a = float(mvacc_rad_s2)
    return (v if v > 0 else LSPB_EPS, a if a > 0 else LSPB_EPS)


def linear_limits_from_joint(
    speed_rad_s: float,
    mvacc_rad_s2: float,
    *,
    reach_m: float = DEFAULT_LINK_LINEAR_REACH_M,
) -> tuple[float, float]:
    """Derive (v_lin m/s, a_lin m/s²) from joint (speed, mvacc) via a working reach.

    A task-relevant linear reach is used so
    a single ``--speed-rad-s`` / ``--mvacc-rad-s2`` CLI pair drives both MoveJ
    and MoveL while staying physically reasonable.
    """
    r = float(reach_m) if reach_m > 0 else DEFAULT_LINK_LINEAR_REACH_M
    return joint_limits(speed_rad_s * r, mvacc_rad_s2 * r)


__all__ = [
    "DEFAULT_LINK_LINEAR_REACH_M",
    "LSPB_EPS",
    "gap_lspb_samples",
    "joint_limits",
    "joint_lspb_samples",
    "joint_lspb_trajectory",
    "linear_cartesian_samples",
    "linear_limits_from_joint",
    "lspb_acceleration",
    "lspb_alpha_for_duration",
    "lspb_displacement",
    "lspb_duration",
    "lspb_velocity",
    "sample_grid",
]

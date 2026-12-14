"""Analytical LSPB (trapezoidal / triangular) time-parameterization primitives."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from ufactory.types import FloatArray

LSPB_EPS = 1e-12


def lspb_duration(distance: float, v_max: float, a_max: float) -> float:
    """Time-optimal LSPB duration for a scalar displacement ``distance``.

    A trapezoidal profile (accel / cruise / decel) is used when the cruise
    velocity ``v_max`` is reachable within ``a_max``; otherwise the triangular
    bang-bang-accel limit is used. End-points have zero velocity.
    """
    d = abs(float(distance))
    v = float(v_max)
    a = float(a_max)
    if d < LSPB_EPS or v <= 0.0 or a <= 0.0:
        return 0.0
    d_a = v * v / (2.0 * a)
    if d >= 2.0 * d_a - LSPB_EPS:
        t_a = v / a
        t_c = (d - 2.0 * d_a) / v
        return 2.0 * t_a + t_c
    return 2.0 * math.sqrt(d / a)


def lspb_alpha_for_duration(d: float, v_max: float, a_max: float, duration: float) -> float:
    """Normalized accel-time fraction (0, 0.5] fitting ``d`` into fixed ``duration`` under ``v_max`` and ``a_max``."""
    dur = float(duration)
    if dur <= 0.0 or d < LSPB_EPS or a_max <= 0.0:
        return 0.5
    t_a_v = v_max / a_max
    if t_a_v <= dur * 0.5 + LSPB_EPS and (v_max * dur - v_max * t_a_v) >= d - LSPB_EPS:
        t_a = t_a_v
    else:
        t_a = dur * 0.5
    alpha = max(LSPB_EPS, min(0.5, t_a / dur))
    disc = 1.0 - 4.0 * d / (a_max * dur * dur)
    if disc >= 0.0:
        alpha_fit = 0.5 * (1.0 - math.sqrt(disc))
        if LSPB_EPS <= alpha_fit <= 0.5:
            alpha = alpha_fit
    return alpha


def lspb_displacement(u: FloatArray, d: float, alpha: float) -> FloatArray:
    """LSPB displacement over normalized time ``u`` in ``[0, 1]``."""
    a = max(alpha, LSPB_EPS)
    area = 1.0 - a
    out: FloatArray = np.empty_like(u, dtype=np.float64)
    accel = u <= a
    decel = u >= (1.0 - a)
    cruise = ~(accel | decel)
    ua = u[accel]
    out[accel] = d * (ua * ua) / (2.0 * a * area)
    uc = u[cruise]
    out[cruise] = d * (a * 0.5 + (uc - a)) / area
    ud = u[decel]
    w_decel = (1.0 - 1.5 * a) + (ud - 0.5 * ud * ud - ((1.0 - a) - 0.5 * (1.0 - a) ** 2)) / a
    out[decel] = d * w_decel / area
    return out


def lspb_velocity(u: FloatArray, d: float, alpha: float, duration: float) -> FloatArray:
    """Analytical LSPB speed ``ds/dt`` over normalized time ``u`` in ``[0, 1]``."""
    dur = float(duration)
    if dur <= LSPB_EPS or abs(float(d)) < LSPB_EPS:
        zeros: FloatArray = np.zeros_like(u, dtype=np.float64)
        return zeros
    a = max(alpha, LSPB_EPS)
    area = 1.0 - a
    out: FloatArray = np.empty_like(u, dtype=np.float64)
    accel = u <= a
    decel = u >= (1.0 - a)
    cruise = ~(accel | decel)
    out[accel] = d * u[accel] / (a * area * dur)
    out[cruise] = d / (area * dur)
    out[decel] = d * np.maximum(1.0 - u[decel], 0.0) / (a * area * dur)
    return out


def lspb_acceleration(u: FloatArray, d: float, alpha: float, duration: float) -> FloatArray:
    """Analytical LSPB acceleration ``d²s/dt²`` over normalized time ``u`` in ``[0, 1]``."""
    dur = float(duration)
    if dur <= LSPB_EPS or abs(float(d)) < LSPB_EPS:
        zeros: FloatArray = np.zeros_like(u, dtype=np.float64)
        return zeros
    a = max(alpha, LSPB_EPS)
    area = 1.0 - a
    acc_mag = d / (a * area * dur * dur)
    out: FloatArray = np.zeros_like(u, dtype=np.float64)
    accel = u <= a
    decel = u >= (1.0 - a)
    out[accel] = acc_mag
    out[decel] = -acc_mag
    return out


def sample_grid(n: int) -> FloatArray:
    """Return normalized interior+endpoint sample grid ``(1..n)/n`` of length ``max(1, n)``."""
    count = max(1, int(n))
    grid: FloatArray = np.arange(1, count + 1, dtype=np.float64) / float(count)
    return grid


def joint_lspb_trajectory(
    q0: Sequence[float] | FloatArray,
    q1: Sequence[float] | FloatArray,
    *,
    rate: float,
    v_max: float,
    a_max: float,
) -> tuple[FloatArray, FloatArray, FloatArray, int, float]:
    """Synchronized multi-DOF LSPB joint trajectory with analytical velocity and acceleration.

    All DOFs share one duration (the bottleneck DOF), so joint endpoints are
    reached simultaneously. Returns ``(Q[N, ndof], Qd[N, ndof], Qdd[N, ndof], N, duration_s)``
    where the last row of ``Q`` equals ``q1`` and row 0 is the first streamed
    target after ``q0``.
    """
    q0_arr: FloatArray = np.asarray(q0, dtype=np.float64).reshape(-1)
    q1_arr: FloatArray = np.asarray(q1, dtype=np.float64).reshape(-1)
    if q0_arr.shape != q1_arr.shape:
        raise ValueError(f"joint shape mismatch q0={q0_arr.shape} q1={q1_arr.shape}")
    delta: FloatArray = q1_arr - q0_arr
    dist: FloatArray = np.abs(delta)
    if np.max(dist) < LSPB_EPS:
        zeros: FloatArray = np.zeros((1, q0_arr.size), dtype=np.float64)
        return q1_arr.reshape(1, -1).copy(), zeros, zeros.copy(), 1, 0.0
    durations = [lspb_duration(float(d_ii), v_max, a_max) for d_ii in dist]
    duration = max(durations)
    if duration <= LSPB_EPS:
        duration = max(LSPB_EPS, float(np.max(dist)) / max(v_max, LSPB_EPS))
    # Never round a time-optimal duration down: doing so silently violates the
    # requested velocity/acceleration limits on the discrete command stream.
    n = max(1, int(math.ceil(duration * rate - LSPB_EPS)))
    duration = float(n) / float(rate)
    u = sample_grid(n)
    q: FloatArray = np.empty((n, q0_arr.size), dtype=np.float64)
    qd: FloatArray = np.zeros((n, q0_arr.size), dtype=np.float64)
    qdd: FloatArray = np.zeros((n, q0_arr.size), dtype=np.float64)
    for i in range(q0_arr.size):
        d_i = float(dist[i])
        if d_i < LSPB_EPS:
            q[:, i] = q1_arr[i]
            continue
        s = 1.0 if q1_arr[i] >= q0_arr[i] else -1.0
        alpha = lspb_alpha_for_duration(d_i, v_max, a_max, duration)
        q[:, i] = q0_arr[i] + s * lspb_displacement(u, d_i, alpha)
        qd[:, i] = s * lspb_velocity(u, d_i, alpha, duration)
        qdd[:, i] = s * lspb_acceleration(u, d_i, alpha, duration)
    return q, qd, qdd, n, duration


__all__ = [
    "LSPB_EPS",
    "joint_lspb_trajectory",
    "lspb_acceleration",
    "lspb_alpha_for_duration",
    "lspb_displacement",
    "lspb_duration",
    "lspb_velocity",
    "sample_grid",
]

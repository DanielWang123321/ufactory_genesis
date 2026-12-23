"""Unit tests for task-agnostic Cartesian segment and corner-blend preflight helpers."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.safety import (
    CartesianPreflightResult,
    check_blended_corner_clearance,
    check_cartesian_segment_clearance,
    flange_down_target_matrix,
)


class _StubBackend:
    def __init__(self, *, min_distance_m: float = 0.050, colliding: bool = False) -> None:
        self.min_distance_m = min_distance_m
        self.colliding = colliding

    def body_pose_in_base(self, ee_link: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert ee_link == "link6"
        return np.asarray(q[:3], dtype=np.float64), np.eye(3, dtype=np.float64)

    def check(self, q: np.ndarray, *, stage: str) -> SimpleNamespace:
        _ = (q, stage)
        return SimpleNamespace(
            min_distance_m=self.min_distance_m,
            colliding=self.colliding,
            link_a="link6",
            link_b="box_wall_ny",
            environment=True,
        )


def _linear_ik(target_pose: np.ndarray, q_init: np.ndarray) -> tuple[np.ndarray, float, float]:
    _ = q_init
    q = np.zeros(6, dtype=np.float64)
    q[:3] = target_pose[:3, 3]
    yaw = math.atan2(float(target_pose[1, 0]), float(target_pose[0, 0]))
    q[5] = yaw
    return q, 0.0, 0.0


def test_flange_down_target_matrix_orientation() -> None:
    mat = flange_down_target_matrix((0.3, -0.1, 0.4), 30.0)
    assert mat.shape == (4, 4)
    assert np.allclose(mat[:3, 3], [0.3, -0.1, 0.4])
    assert mat[2, 2] == pytest.approx(-1.0)


def test_cartesian_segment_preflight_pass_and_failures() -> None:
    res = check_cartesian_segment_clearance(
        _StubBackend(min_distance_m=0.025),
        (0.30, 0.0, 0.30),
        0.0,
        (0.30, 0.10, 0.35),
        10.0,
        np.array([0.30, 0.0, 0.30, 0.0, 0.0, 0.0]),
        label="carry",
        ik_solver=_linear_ik,
        joint_abs_limits_deg={5: 45.0},
    )
    assert isinstance(res, CartesianPreflightResult)
    assert res.min_dist_mm == pytest.approx(25.0)
    assert res.to_dict()["label"] == "carry"

    # Reject collision / clearance violation
    with pytest.raises(RuntimeError, match="collision preflight"):
        check_cartesian_segment_clearance(
            _StubBackend(min_distance_m=0.005),
            (0.30, 0.0, 0.30),
            0.0,
            (0.30, 0.10, 0.35),
            0.0,
            np.zeros(6),
            label="tight",
            ik_solver=_linear_ik,
        )

    # Reject IK error
    with pytest.raises(RuntimeError, match="IK failed"):
        check_cartesian_segment_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.30),
            0.0,
            (0.30, 0.10, 0.35),
            0.0,
            np.zeros(6),
            label="bad_ik",
            ik_solver=lambda _t, q: (q, 0.002, 0.0),
        )

    # Reject joint limit violation
    with pytest.raises(RuntimeError, match=r"\|J6\|<=5.0"):
        check_cartesian_segment_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.30),
            0.0,
            (0.30, 0.10, 0.35),
            12.0,
            np.zeros(6),
            label="j6_limit",
            ik_solver=_linear_ik,
            joint_abs_limits_deg={5: 5.0},
        )


def test_blended_corner_preflight_pass_and_degenerate_reject() -> None:
    res = check_blended_corner_clearance(
        _StubBackend(min_distance_m=0.020),
        (0.30, -0.10, 0.18),
        (0.30, -0.10, 0.38),
        (0.30, 0.30, 0.38),
        0.0,
        0.0,
        15.0,
        np.array([0.30, -0.10, 0.38, 0.0, 0.0, 0.0]),
        radius_m=0.05,
        label="arch",
        ik_solver=_linear_ik,
        joint_abs_limits_deg={5: 45.0},
    )
    assert res.min_dist_mm == pytest.approx(20.0)
    with pytest.raises(RuntimeError, match="degenerate segment"):
        check_blended_corner_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.30),
            (0.30, 0.0, 0.30),
            (0.30, 0.2, 0.30),
            0.0,
            0.0,
            0.0,
            np.zeros(6),
            radius_m=0.05,
            label="deg",
            ik_solver=_linear_ik,
        )

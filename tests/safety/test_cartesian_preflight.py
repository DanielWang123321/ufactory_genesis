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
    clamp_blend_radius_m,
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


def test_cartesian_preflight_rejects_nonfinite_and_blended_jumps() -> None:
    # NaN IK residuals must fail closed on both straight segments and blended corners.
    with pytest.raises(RuntimeError, match="IK failed"):
        check_cartesian_segment_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.30),
            0.0,
            (0.35, 0.0, 0.30),
            0.0,
            np.zeros(6),
            label="seg_nan_res",
            ik_solver=lambda _t, q: (q.copy(), float("nan"), float("nan")),
            samples=2,
        )

    with pytest.raises(RuntimeError, match="IK failed"):
        check_blended_corner_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.20),
            (0.30, 0.0, 0.30),
            (0.30, 0.10, 0.30),
            0.0,
            0.0,
            0.0,
            np.zeros(6),
            radius_m=0.03,
            label="blend_nan_res",
            ik_solver=lambda _t, q: (q.copy(), float("nan"), 0.0),
            samples=2,
        )

    # NaN joint solutions must fail closed.
    bad_q = np.array([0.0, float("nan"), 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(RuntimeError, match="non-finite joint"):
        check_cartesian_segment_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.30),
            0.0,
            (0.35, 0.0, 0.30),
            0.0,
            np.zeros(6),
            label="seg_nan_q",
            ik_solver=lambda _t, _q: (bad_q.copy(), 0.0, 0.0),
            samples=2,
        )
    with pytest.raises(RuntimeError, match="non-finite joint"):
        check_blended_corner_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.20),
            (0.30, 0.0, 0.30),
            (0.30, 0.10, 0.30),
            0.0,
            0.0,
            0.0,
            np.zeros(6),
            radius_m=0.03,
            label="blend_nan_q",
            ik_solver=lambda _t, _q: (bad_q.copy(), 0.0, 0.0),
            samples=2,
        )

    # 0 -> 180 -> 0 deg J1 flip must be rejected by per-sample jump check, and if allowed
    # with a high threshold must report max_dq_deg == 180.0 (not 0.0).
    def _make_flip_ik() -> object:
        seq = [0.0, math.pi, 0.0]
        idx = {"i": 0}

        def _solver(_t: np.ndarray, _q: np.ndarray) -> tuple[np.ndarray, float, float]:
            q = np.zeros(6, dtype=np.float64)
            q[0] = seq[idx["i"]]
            idx["i"] += 1
            return q, 0.0, 0.0

        return _solver

    with pytest.raises(RuntimeError, match=r"jump 180\.00 deg"):
        check_blended_corner_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.20),
            (0.30, 0.0, 0.30),
            (0.30, 0.10, 0.30),
            0.0,
            0.0,
            0.0,
            np.zeros(6),
            radius_m=0.03,
            label="blend_flip_reject",
            ik_solver=_make_flip_ik(),  # type: ignore[arg-type]
            samples=2,
        )

    res_wide = check_blended_corner_clearance(
        _StubBackend(),
        (0.30, 0.0, 0.20),
        (0.30, 0.0, 0.30),
        (0.30, 0.10, 0.30),
        0.0,
        0.0,
        0.0,
        np.zeros(6),
        radius_m=0.03,
        label="blend_flip_measure",
        ik_solver=_make_flip_ik(),  # type: ignore[arg-type]
        samples=2,
        max_step_deg=200.0,
    )
    assert res_wide.max_dq_deg == pytest.approx(180.0)


def test_flange_down_and_pose_error_without_scipy() -> None:
    from ufactory.safety.cartesian import _pose_error_vec

    t0 = flange_down_target_matrix((0.3, -0.1, 0.4), 0.0)
    t90 = flange_down_target_matrix((0.3, -0.1, 0.4), 90.0)
    t180 = flange_down_target_matrix((0.3, -0.1, 0.4), 180.0)

    err90 = _pose_error_vec(t0, t90)
    assert np.allclose(err90[:3], 0.0)
    assert math.degrees(float(np.linalg.norm(err90[3:]))) == pytest.approx(90.0, abs=1e-9)

    err180 = _pose_error_vec(t0, t180)
    assert np.allclose(err180[:3], 0.0)
    assert math.degrees(float(np.linalg.norm(err180[3:]))) == pytest.approx(180.0, abs=1e-9)

    err0 = _pose_error_vec(t90, t90)
    assert np.allclose(err0, 0.0, atol=1e-12)


def test_cartesian_segment_rejects_first_sample_jump_from_q_start() -> None:
    # q_start = 0 deg, first (i=0) and all subsequent IK solutions = 180 deg must fail closed.
    with pytest.raises(RuntimeError, match=r"step 0 jump 180\.00 deg > 20\.0 deg"):
        check_cartesian_segment_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.30),
            0.0,
            (0.35, 0.0, 0.30),
            0.0,
            np.zeros(6),
            label="first_jump",
            ik_solver=lambda _t, _q: (np.array([math.pi, 0.0, 0.0, 0.0, 0.0, 0.0]), 0.0, 0.0),
            samples=5,
            max_step_deg=20.0,
        )


def test_blend_radius_clamp_and_strict_limit_enforcement() -> None:
    pa = (0.30, 0.0, 0.18)
    pc = (0.30, 0.0, 0.38)  # d_in = 0.20 -> 0.45 * d_in = 0.09
    pb = (0.30, 0.40, 0.38)  # d_out = 0.40 -> 0.45 * d_out = 0.18
    assert clamp_blend_radius_m(pa, pc, pb, 0.12) == pytest.approx(0.09)
    assert clamp_blend_radius_m(pa, pc, pb, 0.05) == pytest.approx(0.05)

    with pytest.raises(RuntimeError, match="non-negative"):
        clamp_blend_radius_m(pa, pc, pb, -0.01)

    with pytest.raises(RuntimeError, match="exceeds 45% segment limit"):
        check_blended_corner_clearance(
            _StubBackend(),
            pa,
            pc,
            pb,
            0.0,
            0.0,
            0.0,
            np.array([0.30, 0.0, 0.38, 0.0, 0.0, 0.0]),
            radius_m=0.10,
            label="too_big_radius",
            ik_solver=_linear_ik,
        )

    with pytest.raises(RuntimeError, match="non-negative"):
        check_blended_corner_clearance(
            _StubBackend(),
            pa,
            pc,
            pb,
            0.0,
            0.0,
            0.0,
            np.array([0.30, 0.0, 0.38, 0.0, 0.0, 0.0]),
            radius_m=-0.01,
            label="neg_radius",
            ik_solver=_linear_ik,
        )


def test_inplace_ik_mutation_and_zero_radius_corner_first_step_jump() -> None:
    def _inplace_flip_ik(_t: np.ndarray, q_seed: np.ndarray) -> tuple[np.ndarray, float, float]:
        q_seed[0] = math.pi
        return q_seed, 0.0, 0.0

    # Straight segment must copy q_prev so an in-place mutating IK solver cannot hide a 180 deg jump.
    with pytest.raises(RuntimeError, match=r"step 0 jump 180\.00 deg > 20\.0 deg"):
        check_cartesian_segment_clearance(
            _StubBackend(),
            (0.30, 0.0, 0.30),
            0.0,
            (0.35, 0.0, 0.30),
            0.0,
            np.zeros(6),
            label="inplace_seg",
            ik_solver=_inplace_flip_ik,
            samples=4,
            max_step_deg=20.0,
        )

    # Zero-radius corner sits directly at pc, so a 0 -> 180 deg jump at i == 0 must be rejected,
    # and with a wide jump threshold must report max_dq_deg == 180.0 (not 0.0).
    pa = (0.30, 0.0, 0.20)
    pc = (0.30, 0.0, 0.30)
    pb = (0.30, 0.10, 0.30)
    with pytest.raises(RuntimeError, match=r"step 0 jump 180\.00 deg > 20\.0 deg"):
        check_blended_corner_clearance(
            _StubBackend(),
            pa,
            pc,
            pb,
            0.0,
            0.0,
            0.0,
            np.zeros(6),
            radius_m=0.0,
            label="zero_radius_jump",
            ik_solver=_inplace_flip_ik,
            samples=4,
            max_step_deg=20.0,
        )

    res = check_blended_corner_clearance(
        _StubBackend(),
        pa,
        pc,
        pb,
        0.0,
        0.0,
        0.0,
        np.zeros(6),
        radius_m=0.0,
        label="zero_radius_measure",
        ik_solver=_inplace_flip_ik,
        samples=4,
        max_step_deg=200.0,
    )
    assert res.max_dq_deg == pytest.approx(180.0)


def test_cartesian_preflight_gripper_drives_uses_worst_clearance() -> None:
    class _DriveAwareBackend(_StubBackend):
        def __init__(self) -> None:
            super().__init__()
            self.seen_drives: list[float | None] = []

        def check(self, q: np.ndarray, *, stage: str, gripper_drive: float | None = None) -> SimpleNamespace:
            del q, stage
            self.seen_drives.append(gripper_drive)
            dist = 0.014 if gripper_drive == pytest.approx(0.8) else 0.045
            return SimpleNamespace(
                min_distance_m=dist,
                colliding=False,
                link_a="left_finger",
                link_b="box_wall",
                environment=True,
            )

    backend = _DriveAwareBackend()
    seg = check_cartesian_segment_clearance(
        backend,
        (0.30, 0.0, 0.30),
        0.0,
        (0.35, 0.0, 0.30),
        0.0,
        np.array([0.30, 0.0, 0.30, 0.0, 0.0, 0.0]),
        label="multi_drive_seg",
        ik_solver=_linear_ik,
        samples=2,
        gripper_drives=(0.1, 0.8),
    )
    assert seg.min_dist_mm == pytest.approx(14.0)
    assert backend.seen_drives == [0.1, 0.8, 0.1, 0.8, 0.1, 0.8]

    backend_blend = _DriveAwareBackend()
    corner = check_blended_corner_clearance(
        backend_blend,
        (0.30, 0.0, 0.20),
        (0.30, 0.0, 0.30),
        (0.30, 0.10, 0.30),
        0.0,
        0.0,
        0.0,
        np.array([0.30, 0.0, 0.30, 0.0, 0.0, 0.0]),
        radius_m=0.03,
        label="multi_drive_corner",
        ik_solver=_linear_ik,
        samples=2,
        gripper_drives=(0.1, 0.8),
    )
    assert corner.min_dist_mm == pytest.approx(14.0)
    assert backend_blend.seen_drives == [0.1, 0.8, 0.1, 0.8, 0.1, 0.8]


def test_solve_mujoco_pose_ik_dls_analytical_jacobian_accuracy() -> None:
    pytest.importorskip("mujoco")
    from ufactory.robots.paths import robot_urdf
    from ufactory.safety.adapters.mujoco import MujocoCollisionBackend
    from ufactory.safety.cartesian import solve_mujoco_pose_ik_dls

    joint_names = tuple(f"joint{i}" for i in range(1, 7))
    backend = MujocoCollisionBackend(
        robot_urdf("xarm6", "assembly:gripper_g2:stl"),
        joint_names=joint_names,
        ee_link="link6",
        tool_root_link="link6",
    )
    target = flange_down_target_matrix((0.32, 0.08, 0.28), 25.0)
    q_init = np.array([0.1, -0.4, -0.8, 0.0, 1.2, 0.1], dtype=np.float64)
    q_sol, pos_err, rot_err_deg = solve_mujoco_pose_ik_dls(
        backend,
        target,
        q_init,
        joint_names=joint_names,
        ee_link="link6",
    )
    assert pos_err < 1e-4
    assert rot_err_deg < 0.05
    fk_pos, fk_rot = backend.body_pose_in_base("link6", q_sol)
    assert np.allclose(fk_pos, target[:3, 3], atol=1e-4)
    assert np.allclose(fk_rot, target[:3, :3], atol=1e-3)


def test_solve_mujoco_pose_ik_dls_enforces_limits_before_convergence_and_validates_joints() -> None:
    pytest.importorskip("mujoco")
    from ufactory.robots.paths import robot_urdf
    from ufactory.safety.adapters.mujoco import MujocoCollisionBackend
    from ufactory.safety.cartesian import solve_mujoco_pose_ik_dls

    joint_names = tuple(f"joint{i}" for i in range(1, 7))
    backend = MujocoCollisionBackend(
        robot_urdf("xarm6", "assembly:gripper_g2:stl"),
        joint_names=joint_names,
        ee_link="link6",
        tool_root_link="link6",
    )
    q_scan, _, _ = solve_mujoco_pose_ik_dls(
        backend,
        flange_down_target_matrix((0.32, 0.0, 0.38), 0.0),
        np.array([0.0, -0.4, -0.8, 0.0, 1.2, 0.0], dtype=np.float64),
        joint_names=joint_names,
    )
    q_over = q_scan.copy()
    q_over[5] = 1.1  # ~63.025 deg > 45 deg
    pos_over, rot_over = backend.body_pose_in_base("link6", q_over)
    target_over = np.eye(4, dtype=np.float64)
    target_over[:3, :3] = rot_over
    target_over[:3, 3] = pos_over

    # Seed already hits target_over with zero error, but J6 violates 45 deg limit: must clamp first.
    q_limited, _, _ = solve_mujoco_pose_ik_dls(
        backend,
        target_over,
        q_over,
        joint_names=joint_names,
        joint_abs_limits_deg={5: 45.0},
    )
    assert abs(math.degrees(float(q_limited[5]))) <= 45.0 + 1e-9

    # max_iters=0 must also clamp q_init to limits.
    q_zero, _, _ = solve_mujoco_pose_ik_dls(
        backend,
        target_over,
        q_over,
        joint_names=joint_names,
        joint_abs_limits_deg={5: 45.0},
        max_iters=0,
    )
    assert abs(math.degrees(float(q_zero[5]))) <= 45.0 + 1e-9

    # Missing / reordered joint names or invalid limit spec must raise.
    with pytest.raises(ValueError, match="must match backend.joint_names|missing from MuJoCo model"):
        solve_mujoco_pose_ik_dls(
            backend, target_over, q_scan, joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "bogus")
        )
    with pytest.raises(ValueError, match="must match backend.joint_names"):
        solve_mujoco_pose_ik_dls(
            backend, target_over, q_scan, joint_names=("joint6", "joint5", "joint4", "joint3", "joint2", "joint1")
        )
    with pytest.raises(ValueError, match="non-negative"):
        solve_mujoco_pose_ik_dls(backend, target_over, q_scan, joint_names=joint_names, joint_abs_limits_deg={5: -10.0})
    with pytest.raises(ValueError, match="out of range"):
        solve_mujoco_pose_ik_dls(backend, target_over, q_scan, joint_names=joint_names, joint_abs_limits_deg={9: 45.0})

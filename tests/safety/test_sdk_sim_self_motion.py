"""SDK-simulation comparison of redundant arms: self-motion is accepted, end-effector disagreement is not."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ufactory.config import load_runtime_config
from ufactory.safety import CollisionResult
from ufactory.safety.sdk_sim import _quaternion_angle, validate_sdk_simulation


class SelfMotionKin:
    """FK double: only q1 + q2 moves the end effector (q1 - q2 is self-motion); q7 turns the flange about z."""

    def __init__(self, *, with_orientation: bool = True):
        self.with_orientation = with_orientation

    def forward(self, q):
        q = np.asarray(q, dtype=np.float64)
        xyz = (0.3 + 0.1 * (q[0] + q[1]), 0.0, 0.3 + 0.1 * q[2])
        if not self.with_orientation:
            return np.asarray(xyz)
        half = 0.5 * q[-1]
        return np.asarray((*xyz, 0.0, 0.0, math.sin(half), math.cos(half)))

    def inverse(self, pose, seed):
        return np.asarray(seed, dtype=np.float64)


class Clear:
    def check(self, q, *, stage, gripper_drive=None):
        return CollisionResult(False, 1.0, "link1", "table", environment=True)

    def check_all(self, q, *, stage, gripper_drive=None):
        return (self.check(q, stage=stage),)


def _validate(
    firmware_offset,
    *,
    dof=7,
    kinematics=None,
    limits=(-3.0, 3.0),
    collision=None,
    allowed_collision=None,
):
    config = load_runtime_config("xarm7" if dof == 7 else "xarm6")
    shadow = np.zeros((3, dof))
    firmware = shadow + np.asarray(firmware_offset, dtype=np.float64)
    return validate_sdk_simulation(
        robot_key=config.robot.key,
        serial_number="XS130502XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=firmware,
        stages=("a", "b", "c"),
        limits=config.safety,
        kinematics=kinematics or SelfMotionKin(),
        collision=collision or Clear(),
        allowed_collision=allowed_collision,
        joint_lower_rad=None if limits is None else np.full(dof, limits[0]),
        joint_upper_rad=None if limits is None else np.full(dof, limits[1]),
    )


ELBOW = [0.17, -0.17, 0.0, 0.0, 0.0, 0.0, 0.0]  # 10 deg apart, same end effector


def test_redundant_arm_accepts_a_different_elbow_when_the_end_effector_matches():
    evidence = _validate(ELBOW)

    assert evidence.passed, evidence.failures
    assert evidence.self_motion_allowed
    assert evidence.max_joint_error_rad == pytest.approx(0.17)
    assert evidence.max_ee_error_m == pytest.approx(0.0, abs=1e-12)
    assert evidence.max_ee_rotation_error_rad == pytest.approx(0.0, abs=1e-12)


def test_redundant_arm_rejects_end_effector_position_or_rotation_mismatch():
    moved = _validate([0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 10 mm along x
    turned = _validate([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.06])  # flange only: position unchanged

    assert not moved.passed
    assert any("FK error" in failure for failure in moved.failures)
    assert not turned.passed
    assert turned.max_ee_error_m == pytest.approx(0.0, abs=1e-12)
    assert turned.max_ee_rotation_error_rad == pytest.approx(0.06)
    assert any("rotation error" in failure for failure in turned.failures)


def test_redundant_arm_self_motion_needs_joint_limits_and_stays_inside_them():
    without_limits = _validate(ELBOW, limits=None)
    near_limit = _validate(ELBOW, limits=(-0.18, 0.18))  # 0.17 is inside 0.18 but not inside the 0.02 margin

    assert not without_limits.passed
    assert any("joint limits are required" in failure for failure in without_limits.failures)
    assert not near_limit.passed
    assert any("exceeds joint 1 limit" in failure for failure in near_limit.failures)


def test_redundant_arm_self_motion_needs_fk_orientation():
    evidence = _validate(ELBOW, kinematics=SelfMotionKin(with_orientation=False))

    assert not evidence.passed
    assert any("xyz+quaternion" in failure for failure in evidence.failures)


def test_non_redundant_arm_still_compares_joint_by_joint():
    evidence = _validate(ELBOW[:6], dof=6)

    assert not evidence.self_motion_allowed
    assert not evidence.passed
    assert any("joint error" in failure for failure in evidence.failures)


def test_quaternion_angle_is_the_rotation_angle():
    angle = 0.1
    q = np.asarray((0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)))
    identity = np.asarray((0.0, 0.0, 0.0, 1.0))

    assert _quaternion_angle(identity, q) == pytest.approx(angle)
    assert _quaternion_angle(identity, -q) == pytest.approx(angle)
    assert _quaternion_angle(q, q) == pytest.approx(0.0, abs=1e-15)


class _FixedCollision:
    def __init__(self, result: CollisionResult):
        self.result = result

    def check(self, q, *, stage, gripper_drive=None):
        return self.result

    def check_all(self, q, *, stage, gripper_drive=None):
        return (self.result,)


def test_redundant_arm_self_motion_fails_closed_on_collision_and_nan_distance():
    hit = CollisionResult(True, -0.002, "link3", "table", environment=True)
    failed = _validate(ELBOW, collision=_FixedCollision(hit))
    assert not failed.passed
    assert any("unsafe" in failure for failure in failed.failures)

    allowed = _validate(
        ELBOW,
        collision=_FixedCollision(hit),
        allowed_collision=lambda result, stage: result.link_a == "link3" and stage in {"a", "b", "c"},
    )
    assert allowed.passed, allowed.failures

    nan_result = CollisionResult(False, float("nan"), "link3", "table", environment=True)
    nan_failed = _validate(ELBOW, collision=_FixedCollision(nan_result))
    assert not nan_failed.passed
    assert any("non-finite distance" in failure for failure in nan_failed.failures)


@pytest.mark.parametrize(
    "bad_quat",
    [
        (0.0, 0.0, 0.0, 0.0),
        (1e-15, 0.0, 0.0, 0.0),
        (math.nan, 0.0, 0.0, 1.0),
        (math.inf, 0.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
    ],
)
def test_quaternion_angle_rejects_invalid_quaternions(bad_quat):
    identity = np.asarray((0.0, 0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="finite with nonzero norm"):
        _quaternion_angle(identity, np.asarray(bad_quat))
    with pytest.raises(ValueError, match="finite with nonzero norm"):
        _quaternion_angle(np.asarray(bad_quat), identity)


class _FaultyFK:
    def __init__(self, *, side: str, bad_index: int, mode: str) -> None:
        self.side = side
        self.bad_index = bad_index
        self.mode = mode
        self.calls = 0

    def forward(self, q):
        del q
        sample_index = self.calls // 2
        current_side = "host" if self.calls % 2 == 0 else "firmware"
        self.calls += 1
        if current_side == self.side and sample_index == self.bad_index:
            if self.mode == "nan_xyz":
                return np.asarray((math.nan, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0))
            if self.mode == "inf_xyz":
                return np.asarray((0.3, math.inf, 0.3, 0.0, 0.0, 0.0, 1.0))
            if self.mode == "zero_quat":
                return np.asarray((0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0))
            if self.mode == "tiny_quat":
                return np.asarray((0.3, 0.0, 0.3, 1e-15, 0.0, 0.0, 0.0))
            if self.mode == "inf_quat":
                return np.asarray((0.3, 0.0, 0.3, math.inf, 0.0, 0.0, 1.0))
            if self.mode == "nan_quat":
                return np.asarray((0.3, 0.0, 0.3, math.nan, 0.0, 0.0, 1.0))
            if self.mode == "fk_raises":
                raise RuntimeError("solver boom")
        return np.asarray((0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0))


@pytest.mark.parametrize("side", ["firmware", "host"])
@pytest.mark.parametrize("bad_index", [0, 1])
@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("nan_xyz", "non-finite position"),
        ("inf_xyz", "non-finite position"),
        ("zero_quat", "invalid orientation quaternion"),
        ("tiny_quat", "invalid orientation quaternion"),
        ("inf_quat", "invalid orientation quaternion"),
        ("nan_quat", "invalid orientation quaternion"),
        ("fk_raises", "FK failed"),
    ],
)
def test_validate_sdk_simulation_fails_closed_on_invalid_fk_outputs(side, bad_index, mode, expected):
    evidence = _validate(ELBOW, kinematics=_FaultyFK(side=side, bad_index=bad_index, mode=mode))

    assert not evidence.passed
    assert any(expected in failure and f"sample {bad_index}" in failure for failure in evidence.failures)


def test_validate_sdk_simulation_rejects_empty_streams():
    config = load_runtime_config("xarm7")
    evidence = validate_sdk_simulation(
        robot_key=config.robot.key,
        serial_number="XS130502XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config.sha256,
        shadow_joint_stream_rad=np.empty((0, 7)),
        firmware_joint_stream_rad=np.empty((0, 7)),
        stages=(),
        limits=config.safety,
        kinematics=SelfMotionKin(),
        collision=Clear(),
        joint_lower_rad=np.full(7, -3.0),
        joint_upper_rad=np.full(7, 3.0),
    )

    assert not evidence.passed
    assert any("identical dimensions" in failure for failure in evidence.failures)


def test_validate_sdk_simulation_6dof_catches_rotation_error_despite_missing_or_bad_frame():
    class _SwitchingFK:
        def __init__(self, mode: str) -> None:
            self.mode = mode
            self.calls = 0

        def forward(self, q):
            del q
            sample = self.calls // 2
            side = "host" if self.calls % 2 == 0 else "firmware"
            self.calls += 1
            if self.mode == "switch_3_to_7":
                if sample == 0:
                    return np.asarray((0.3, 0.0, 0.3))
                if sample == 1 and side == "firmware":
                    return np.asarray((0.3, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0))
                return np.asarray((0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0))
            if sample == 0 and side == "firmware":
                return np.asarray((0.3, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0))
            if sample == 1:
                if self.mode == "one_sided_xyz" and side == "firmware":
                    return np.asarray((0.3, 0.0, 0.3))
                if self.mode == "one_sided_len4_nan" and side == "firmware":
                    return np.asarray((0.3, 0.0, 0.3, math.nan))
                if self.mode == "switch_7_to_3":
                    return np.asarray((0.3, 0.0, 0.3))
            return np.asarray((0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0))

    cases = (
        ("one_sided_xyz", "mismatched pose lengths at sample 1"),
        ("one_sided_len4_nan", "invalid pose at sample 1"),
        ("switch_7_to_3", "switched pose format at sample 1"),
        ("switch_3_to_7", "switched pose format at sample 1"),
    )
    for mode, expected in cases:
        evidence = _validate([0.0] * 6, dof=6, kinematics=_SwitchingFK(mode))
        assert not evidence.passed, mode
        assert evidence.max_ee_rotation_error_rad == pytest.approx(math.pi), mode
        assert any("rotation error" in failure for failure in evidence.failures), (mode, evidence.failures)
        assert any(expected in failure for failure in evidence.failures), (mode, evidence.failures)


@pytest.mark.parametrize("bad_len", [4, 5, 6, 8])
def test_validate_sdk_simulation_rejects_invalid_pose_lengths(bad_len: int):
    class _BadLenFK:
        def forward(self, q):
            del q
            return np.zeros(bad_len, dtype=np.float64)

    evidence = _validate([0.0] * 6, dof=6, kinematics=_BadLenFK())
    assert not evidence.passed
    assert any("invalid pose at sample 0" in failure for failure in evidence.failures)


@pytest.mark.parametrize("dof", [6, 7])
def test_validate_sdk_simulation_rejects_mismatched_host_and_firmware_pose_lengths(dof: int):
    class _MismatchedFK:
        def __init__(self) -> None:
            self.calls = 0

        def forward(self, q):
            del q
            side = "host" if self.calls % 2 == 0 else "firmware"
            self.calls += 1
            if side == "host":
                return np.asarray((0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0))
            return np.asarray((0.3, 0.0, 0.3))

    evidence = _validate([0.0] * dof, dof=dof, kinematics=_MismatchedFK())
    assert not evidence.passed
    assert any("mismatched pose lengths at sample 0" in failure for failure in evidence.failures)
    if dof == 7:
        assert any("xyz+quaternion" in failure for failure in evidence.failures)


def test_validate_sdk_simulation_isolates_reused_fk_buffer_and_rejects_invalid_limits():
    class _ReusedBufferFK:
        def __init__(self) -> None:
            self._buf = np.zeros(7, dtype=np.float64)

        def forward(self, q):
            self._buf[:] = [
                0.3 + 0.1 * float(q[0]),
                0.0,
                0.3,
                0.0,
                0.0,
                math.sin(float(q[-1]) * 0.5),
                math.cos(float(q[-1]) * 0.5),
            ]
            return self._buf

    # 7-DoF firmware differs by 50 mm (q[0]=0.5) and 1 rad (q[-1]=1.0); reused buffer must NOT hide the error.
    evidence_buf = _validate([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dof=7, kinematics=_ReusedBufferFK())
    assert not evidence_buf.passed
    assert evidence_buf.max_ee_error_m == pytest.approx(0.05, abs=1e-6)
    assert evidence_buf.max_ee_rotation_error_rad == pytest.approx(1.0, abs=1e-6)

    # NaN / inverted / one-sided joint limits must fail closed.
    nan_limits = np.full(7, math.nan, dtype=np.float64)
    ev_nan = _validate([4.0, -4.0, 0.0, 0.0, 0.0, 0.0, 0.0], dof=7, limits=(nan_limits, nan_limits))
    assert not ev_nan.passed
    assert any("finite" in f for f in ev_nan.failures)

    ev_inverted = _validate(
        [0.0] * 7,
        dof=7,
        limits=(np.full(7, 1.0, dtype=np.float64), np.full(7, -1.0, dtype=np.float64)),
    )
    assert not ev_inverted.passed
    assert any("lower <= upper" in f for f in ev_inverted.failures)

    config6 = load_runtime_config("xarm6")
    ev_one_sided = validate_sdk_simulation(
        robot_key=config6.robot.key,
        serial_number="XS130502XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config6.sha256,
        shadow_joint_stream_rad=np.zeros((2, 6)),
        firmware_joint_stream_rad=np.zeros((2, 6)),
        stages=("a", "b"),
        limits=config6.safety,
        kinematics=SelfMotionKin(),
        collision=Clear(),
        joint_lower_rad=np.full(6, -3.0, dtype=np.float64),
        joint_upper_rad=None,
    )
    assert not ev_one_sided.passed
    assert any("must both be provided" in f for f in ev_one_sided.failures)


def test_validate_sdk_simulation_forwards_gripper_drives_and_matches_trajectory_check_geometry():
    from ufactory.cli.pick_place import _build_program
    from ufactory.manipulation.commands import build_manipulation_backends
    from ufactory.robots.assembly import resolve_robot_urdf
    from ufactory.safety.adapters import EnvironmentObstacle
    from ufactory.trajectory.trajectory_check import create_safety_gate

    recorded_drives: list[float | None] = []

    class _DriveRecordingCollision:
        def check_all(self, q, *, stage, gripper_drive=None):
            del q, stage
            recorded_drives.append(gripper_drive)
            return (CollisionResult(False, 0.05, "left_finger", "object", environment=True),)

    config6 = load_runtime_config("xarm6")
    drives = np.asarray([0.05, 0.66, 0.05], dtype=np.float64)
    ev = validate_sdk_simulation(
        robot_key=config6.robot.key,
        serial_number="XS130502XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config6.sha256,
        shadow_joint_stream_rad=np.zeros((3, 6)),
        firmware_joint_stream_rad=np.zeros((3, 6)),
        stages=("approach", "grip", "release"),
        limits=config6.safety,
        kinematics=SelfMotionKin(),
        collision=_DriveRecordingCollision(),
        gripper_drives=drives,
    )
    assert ev.passed, ev.failures
    assert recorded_drives == pytest.approx([0.05, 0.66, 0.05])

    # Length mismatch and non-finite drives fail closed.
    ev_bad_len = validate_sdk_simulation(
        robot_key=config6.robot.key,
        serial_number="XS130502XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config6.sha256,
        shadow_joint_stream_rad=np.zeros((3, 6)),
        firmware_joint_stream_rad=np.zeros((3, 6)),
        stages=("a", "b", "c"),
        limits=config6.safety,
        kinematics=SelfMotionKin(),
        collision=Clear(),
        gripper_drives=[0.05, 0.66],
    )
    assert not ev_bad_len.passed
    assert any("gripper_drives timeline" in f for f in ev_bad_len.failures)

    ev_nan_drive = validate_sdk_simulation(
        robot_key=config6.robot.key,
        serial_number="XS130502XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config6.sha256,
        shadow_joint_stream_rad=np.zeros((2, 6)),
        firmware_joint_stream_rad=np.zeros((2, 6)),
        stages=("a", "b"),
        limits=config6.safety,
        kinematics=SelfMotionKin(),
        collision=Clear(),
        gripper_drives=[0.05, math.nan],
    )
    assert not ev_nan_drive.passed
    assert any("non-finite" in f for f in ev_nan_drive.failures)

    # 0-DOF gripper passes None without raising in backends that forbid gripper_drive.
    class _ZeroDofCollision:
        def check_all(self, q, *, stage, gripper_drive=None):
            del q, stage
            if gripper_drive is not None:
                raise ValueError("0-DOF gripper must not receive gripper_drive")
            return (CollisionResult(False, 0.05, "vacuum", "table", environment=True),)

    ev_zero_dof = validate_sdk_simulation(
        robot_key=config6.robot.key,
        serial_number="XS130502XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config6.sha256,
        shadow_joint_stream_rad=np.zeros((2, 6)),
        firmware_joint_stream_rad=np.zeros((2, 6)),
        stages=("a", "b"),
        limits=config6.safety,
        kinematics=SelfMotionKin(),
        collision=_ZeroDofCollision(),
        gripper_drives=[None, None],
    )
    assert ev_zero_dof.passed, ev_zero_dof.failures

    # Real MuJoCo check on xArm6 + G2: last grip sample receives the exact planned gripper_drive
    # and matches trajectory-check finger-object signed distance.
    urdf = resolve_robot_urdf(config6.robot.key, config6.robot.urdf, assets_dir=config6.robot.assets_dir)
    params = config6.task.parameters
    obj_size = tuple(float(v) for v in params["object_size_m"])
    spawn_pos = tuple(float(v) for v in params["fixed_object_position_m"])
    place_pos = tuple(float(v) for v in params["fixed_target_position_m"])
    obstacles = (
        EnvironmentObstacle("table", (2.0, 2.0, 0.10), (0.0, 0.0, -0.05)),
        EnvironmentObstacle("object", obj_size, spawn_pos),
    )
    kin, collision = build_manipulation_backends(
        config6,
        urdf,
        obstacles=obstacles,
        spawn_center_m=spawn_pos,
        place_center_m=place_pos,
        relocated_stages=("place-descend", "place-settle", "release", "retreat", "return-home"),
        object_width_m=obj_size[1],
    )
    prog = _build_program(config6, kin)
    gate = create_safety_gate(
        config6,
        kinematics=kin,
        collision=collision,
        calibration_sha256="a" * 64,
        scene_sha256="b" * 64,
        urdf_path=urdf,
    )
    tl = gate.shadow_timeline(prog)
    assert tl.has_actuated_gripper is True
    grip_idx = max(i for i, stage in enumerate(tl.stages) if stage == "grip")
    q_grip = tl.q_rad[grip_idx : grip_idx + 1]
    drive_grip = tl.gripper_drive[grip_idx : grip_idx + 1]
    assert float(drive_grip[0]) > 0.5  # closed around the cube, not open_drive (~0.057)

    check_results = collision.check_all(q_grip[0], stage="grip", gripper_drive=float(drive_grip[0]))
    check_min_dist = min(float(r.min_distance_m) for r in check_results)

    ev_mujoco = validate_sdk_simulation(
        robot_key=config6.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=config6.sha256,
        shadow_joint_stream_rad=q_grip,
        firmware_joint_stream_rad=q_grip,
        stages=("grip",),
        limits=config6.safety,
        kinematics=kin,
        collision=collision,
        allowed_collision=gate.collision_allowed,
        joint_lower_rad=gate.joint_lower_rad,
        joint_upper_rad=gate.joint_upper_rad,
        gripper_drives=drive_grip,
    )
    assert ev_mujoco.passed, ev_mujoco.failures
    assert ev_mujoco.min_distance_m == pytest.approx(check_min_dist, abs=1e-9)

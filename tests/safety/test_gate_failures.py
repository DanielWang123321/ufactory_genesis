"""Failure-path coverage for every predictive trajectory safety check."""

from __future__ import annotations

import json
import time
from dataclasses import replace

import numpy as np
import pytest

from ufactory.config import load_runtime_config
from ufactory.robots.paths import robot_visual_glb_urdf
from ufactory.safety import CollisionResult, ViolationType
from ufactory.safety.gate import SafetyGate, program_sha256
from ufactory.safety.sdk_sim import (
    SDK_SIMULATION_EVIDENCE_MAX_AGE_S,
    load_sdk_simulation_evidence,
    validate_sdk_simulation,
)
from ufactory.trajectory.segments import Program, Segment
from ufactory.trajectory.trajectory_check import create_safety_gate


class Kin:
    def __init__(self, *, xyz=(0.3, 0.0, 0.3), quaternion=(0.0, 0.0, 0.0, 1.0), inverse=None, fail=False):
        self.xyz = xyz
        self.quaternion = quaternion
        self.inverse_result = inverse
        self.fail = fail

    def forward(self, q):
        if self.fail:
            raise RuntimeError("FK unavailable")
        quaternion = self.quaternion(q) if callable(self.quaternion) else self.quaternion
        return np.asarray((*self.xyz, *quaternion), dtype=np.float64)

    def inverse(self, pose, seed):
        if self.fail:
            raise RuntimeError("IK unavailable")
        return np.asarray(self.inverse_result if self.inverse_result is not None else seed, dtype=np.float64)


class Collision:
    def __init__(self, *results, fail=False):
        self.results = results or (CollisionResult(False, 1.0, "link1", "link3"),)
        self.fail = fail

    def check(self, q, *, stage, gripper_drive=None):
        if self.fail:
            raise RuntimeError("collision unavailable")
        return self.results[0]

    def check_all(self, q, *, stage, gripper_drive=None):
        if self.fail:
            raise RuntimeError("collision unavailable")
        return self.results


class MarginCollision(Collision):
    def __init__(self, *, fail=False):
        super().__init__()
        self.margin_calls: list[float] = []
        self.fail_margin = fail

    def check_all(self, q, *, stage, gripper_drive=None):
        raise AssertionError("full-distance fallback must not run when margin querying is available")

    def check_all_within_margin(self, q, *, stage, margin_m, gripper_drive=None):
        self.margin_calls.append(float(margin_m))
        if self.fail_margin:
            raise RuntimeError("margin collision unavailable")
        return ()


def program(samples=None, *, rate=50.0, robot="xarm6_1305", label="approach"):
    values = np.asarray(samples if samples is not None else [[0.001] * 6, [0.002] * 6], dtype=np.float64)
    return Program(
        [
            Segment(
                "movej",
                len(values) / rate,
                10.0,
                100.0,
                label,
                q_start=np.zeros(6),
                q_end=values[-1],
                q_samples=values,
                samples_count=len(values),
            )
        ],
        rate=rate,
        robot_key=robot,
    )


_UNSET = object()


def gate(*, kin=_UNSET, collision=_UNSET, config=None):
    cfg = config or load_runtime_config("xarm6")
    return SafetyGate(
        cfg,
        joint_lower_rad=[-3.0] * 6,
        joint_upper_rad=[3.0] * 6,
        kinematics=Kin() if kin is _UNSET else kin,
        collision=Collision() if collision is _UNSET else collision,
        urdf_sha256="u" * 64,
        calibration_sha256="c" * 64,
        scene_sha256="s" * 64,
    )


def kinds(report):
    return {item.type for item in report.violations}


def test_trajectory_check_prefers_margin_collision_capability_and_reports_query_details():
    collision = MarginCollision()
    report = gate(collision=collision).check_trajectory(program(), executor="servo_j")

    assert report.passed
    assert collision.margin_calls == [0.005, 0.005, 0.005]
    collision_check = next(check for check in report.checks if check.name == "collision")
    assert collision_check.details == {
        "query_mode": "security-margin-candidates",
        "margin_m": 0.005,
        "returned_pair_samples": 0,
    }


def test_trajectory_check_margin_query_failure_is_fail_closed_without_exact_fallback():
    report = gate(collision=MarginCollision(fail=True)).check_trajectory(program(), executor="servo_j")

    assert not report.passed
    assert ViolationType.BACKEND_UNAVAILABLE in kinds(report)


def test_constructor_rejects_bad_bounds():
    with pytest.raises(ValueError, match="shape"):
        SafetyGate(
            load_runtime_config("xarm6"),
            joint_lower_rad=[0],
            joint_upper_rad=[1],
            kinematics=None,
            collision=None,
            urdf_sha256="u",
            calibration_sha256="c",
            scene_sha256="s",
        )
    with pytest.raises(ValueError, match="finite"):
        gate_with = load_runtime_config("xarm6")
        SafetyGate(
            gate_with,
            joint_lower_rad=[-3] * 5 + [np.nan],
            joint_upper_rad=[3] * 6,
            kinematics=None,
            collision=None,
            urdf_sha256="u",
            calibration_sha256="c",
            scene_sha256="s",
        )
    with pytest.raises(ValueError, match="below"):
        SafetyGate(
            load_runtime_config("xarm6"),
            joint_lower_rad=[3] * 6,
            joint_upper_rad=[3] * 6,
            kinematics=None,
            collision=None,
            urdf_sha256="u",
            calibration_sha256="c",
            scene_sha256="s",
        )


def test_identity_executor_rate_and_required_backend_fail_closed():
    report = gate(kin=None, collision=None).check_trajectory(program(rate=25.0, robot="lite6"), executor="bad")
    assert {
        ViolationType.IDENTITY,
        ViolationType.TIMING,
        ViolationType.INVALID_INPUT,
        ViolationType.BACKEND_UNAVAILABLE,
    } <= kinds(report)


def test_joint_workspace_orientation_and_motion_limits_are_reported():
    cfg = load_runtime_config("xarm6")
    cfg = replace(
        cfg,
        motion=replace(cfg.motion, joint_speed_rad_s=0.01, joint_acceleration_rad_s2=0.01),
        safety=replace(cfg.safety, max_orientation_step_rad=0.1),
    )
    calls = iter(((0.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)))
    kin = Kin(xyz=(2.0, 0.0, -0.1), quaternion=lambda _q: next(calls))
    report = gate(kin=kin, config=cfg).check_trajectory(program([[2.99] * 6, [2.98] * 6]), executor="servo_j")
    assert {
        ViolationType.JOINT_LIMIT,
        ViolationType.Z_MIN,
        ViolationType.WORKSPACE,
        ViolationType.ORIENTATION,
        ViolationType.VELOCITY,
        ViolationType.ACCELERATION,
    } <= kinds(report)


@pytest.mark.parametrize(
    "result, expected",
    [
        (CollisionResult(True, -0.001, "link1", "link4"), ViolationType.SELF_COLLISION),
        (CollisionResult(True, -0.001, "link1", "table", environment=True), ViolationType.ENVIRONMENT_COLLISION),
        (CollisionResult(False, 0.001, "link1", "link4"), ViolationType.CLEARANCE),
        (CollisionResult(False, np.nan, "link1", "link4"), ViolationType.INVALID_INPUT),
    ],
)
def test_collision_failure_classes(result, expected):
    report = gate(collision=Collision(result)).check_trajectory(program(), executor="servo_j")
    assert expected in kinds(report)


def test_collision_exception_and_runtime_monitor_fail_closed():
    failing = gate(collision=Collision(fail=True))
    assert ViolationType.BACKEND_UNAVAILABLE in kinds(failing.check_trajectory(program(), executor="servo_j"))
    assert failing.runtime_monitor(np.zeros(6), "run").type is ViolationType.BACKEND_UNAVAILABLE
    assert gate().runtime_monitor(np.full(6, np.nan), "run").type is ViolationType.FEEDBACK
    assert gate().runtime_monitor(np.full(6, 3.1), "run").type is ViolationType.JOINT_LIMIT
    assert gate(kin=Kin(xyz=(2.0, 0.0, 0.3))).runtime_monitor(np.zeros(6), "run").type is ViolationType.WORKSPACE
    collision = Collision(CollisionResult(True, -0.01, "link1", "table", environment=True))
    assert gate(collision=collision).runtime_monitor(np.zeros(6), "run").type is ViolationType.ENVIRONMENT_COLLISION
    nan_collision = Collision(CollisionResult(False, float("nan"), "link1", "table", environment=True))
    assert gate(collision=nan_collision).runtime_monitor(np.zeros(6), "run").type is ViolationType.INVALID_INPUT
    assert gate().runtime_monitor(np.zeros(6), "run") is None


def test_movel_ik_jump_and_invalid_results():
    start = Segment(
        "movej",
        0.02,
        1.0,
        2.0,
        "start",
        q_start=np.zeros(6),
        q_end=np.zeros(6),
        q_samples=np.zeros((1, 6)),
        samples_count=1,
    )
    line = Segment(
        "movel",
        0.02,
        0.1,
        0.2,
        "line",
        pose_start=np.array([0.3, 0.0, 0.3]),
        pose_end=np.array([0.31, 0.0, 0.3]),
        samples_count=1,
    )
    mixed = Program([start, line], rate=50.0, robot_key="xarm6_1305")
    report = gate(kin=Kin(inverse=[1.0] * 6)).check_trajectory(mixed, executor="servo_j")
    assert ViolationType.IK_DISCONTINUITY in kinds(report)
    report = gate(kin=Kin(inverse=[np.nan] * 6)).check_trajectory(mixed, executor="servo_j")
    assert ViolationType.INVALID_INPUT in kinds(report)
    report = gate(kin=Kin(fail=True)).check_trajectory(mixed, executor="servo_j")
    assert ViolationType.INVALID_INPUT in kinds(report)


def test_segment_order_gripper_range_and_fk_outputs_fail_closed():
    line_only = _line_program()
    assert ViolationType.INVALID_INPUT in kinds(gate().check_trajectory(line_only, executor="servo_j"))

    grip = Segment("gripper", 0.02, 1.0, 1.0, "grasp", gap_start=0.2, gap_end=0.2, samples_count=1)
    assert ViolationType.INVALID_INPUT in kinds(
        gate().check_trajectory(Program([grip], rate=50.0, robot_key="xarm6_1305"), executor="servo_j")
    )

    q = np.zeros(6)
    start = Segment("movej", 0.02, 1.0, 2.0, "start", q_start=q, q_end=q, q_samples=q[None, :], samples_count=1)
    out_of_range = Program([start, grip], rate=50.0, robot_key="xarm6_1305")
    assert ViolationType.INVALID_INPUT in kinds(gate().check_trajectory(out_of_range, executor="servo_j"))
    no_gripper = replace(load_runtime_config("xarm6"), gripper=None)
    assert ViolationType.INVALID_INPUT in kinds(
        gate(config=no_gripper).check_trajectory(out_of_range, executor="servo_j")
    )

    for kin in (Kin(fail=True), Kin(xyz=(np.nan, 0.0, 0.0)), Kin(quaternion=(0.0, 0.0, 0.0, 0.0))):
        assert ViolationType.INVALID_INPUT in kinds(gate(kin=kin).check_trajectory(program(), executor="servo_j"))


def test_g2_trajectory_check_timeline_uses_geometric_joint_angles():
    from ufactory.grippers.g2 import gripper_g2_gap_m_to_sim_drive

    path = program(samples=[[0.0] * 6])
    gaps = (0, 0.010, 0.02415587200800565, 0.030, 0.060, 0.084)
    path.segments.extend(
        Segment("gripper", 0.02, 1.0, 1.0, "grip", gap_start=gap, gap_end=gap, samples_count=1) for gap in gaps
    )
    timeline, violations = gate()._build_timeline(path)
    assert not violations
    assert timeline is not None
    assert timeline.gripper_drive[-len(gaps) :].tolist() == pytest.approx(
        [gripper_g2_gap_m_to_sim_drive(gap) for gap in gaps], abs=1e-14
    )


def _line_program():
    line = Segment(
        "movel",
        0.02,
        0.1,
        0.2,
        "line",
        pose_start=np.array([0.3, 0.0, 0.3]),
        pose_end=np.array([0.31, 0.0, 0.3]),
        samples_count=1,
    )
    return Program([line], rate=50.0, robot_key="xarm6_1305")


def test_allowed_task_contacts_and_optional_collision_backend():
    finger = next(iter(load_runtime_config("xarm6").gripper.allowed_contact_links))
    allowed = Collision(CollisionResult(True, -0.001, finger, "object", environment=True))
    assert gate(collision=allowed).check_trajectory(program(label="grip"), executor="servo_j").passed

    object_table = Collision(CollisionResult(True, -0.001, "object", "table", environment=True))
    assert gate(collision=object_table).check_trajectory(program(label="place-descend"), executor="servo_j").passed

    cfg = load_runtime_config("xarm6")
    optional = replace(cfg, safety=replace(cfg.safety, require_collision=False))
    assert gate(config=optional, collision=None).check_trajectory(program(), executor="servo_j").passed


@pytest.mark.parametrize("simulation_model", [False, True], ids=["nominal", "simulation-glb"])
def test_lite6_has_no_link_wide_contact_exemption(simulation_model):
    config = load_runtime_config("lite6")
    urdf_path = robot_visual_glb_urdf(config.robot.key, with_lite6_gripper=True) if simulation_model else None
    lite_gate = create_safety_gate(
        config,
        kinematics=Kin(),
        collision=Collision(),
        calibration_sha256="c" * 64,
        scene_sha256="s" * 64,
        urdf_path=urdf_path,
    )
    finger_pair = CollisionResult(True, 0.0, "uflite_finger1", "uflite_finger2")
    expected_stages = {
        "grip",
        "grip-settle",
        "lift",
        "transit",
        "pre-release-settle",
        "place-descend",
        "place-settle",
        "release",
    }
    assert config.safety.exemptions == ()
    # A Genesis physics filter owned by the gripper; trajectory check skips finger pairs through the flange subtree rule.
    assert config.gripper is not None
    assert config.gripper.excluded_geometry_pairs == (("uflite_finger1_0", "uflite_finger2_0"),)
    for stage in (*expected_stages, "start", "home->pregrasp", "descend", "retreat", "return-home", "grasp", "place"):
        assert not lite_gate.collision_allowed(finger_pair, stage)

    finger_object = CollisionResult(True, 0.0, "uflite_finger1", "object", environment=True)
    shell_object = CollisionResult(True, 0.0, "uflite_gripper_link", "object", environment=True)
    assert not lite_gate.collision_allowed(finger_object, "descend")
    assert lite_gate.collision_allowed(finger_object, "grip")
    assert not lite_gate.collision_allowed(shell_object, "grip")
    assert config.safety.min_collision_distance_m == pytest.approx(0.005)


def test_collision_exemption_requires_exact_urdf_hash_and_stage():
    from ufactory.config.safety_policy import CollisionExemption

    base_config = load_runtime_config("xarm6")
    exemption = CollisionExemption(
        link_a="link1",
        link_b="link4",
        stage="approach",
        reason="unit test exemption",
        urdf_sha256="u" * 64,
        expires_version="9.9.9",
    )
    exempt_config = replace(base_config, safety=replace(base_config.safety, exemptions=(exemption,)))
    hit = Collision(CollisionResult(True, -0.001, "link1", "link4"))

    ok_report = gate(collision=hit, config=exempt_config).check_trajectory(
        program(label="approach"), executor="servo_j"
    )
    assert ok_report.passed
    assert ok_report.exemption_ids

    wrong_stage = gate(collision=hit, config=exempt_config).check_trajectory(
        program(label="descend"), executor="servo_j"
    )
    assert not wrong_stage.passed
    assert ViolationType.SELF_COLLISION in kinds(wrong_stage)

    wrong_hash_gate = SafetyGate(
        exempt_config,
        joint_lower_rad=[-3.0] * 6,
        joint_upper_rad=[3.0] * 6,
        kinematics=Kin(),
        collision=hit,
        urdf_sha256="0" * 64,
        calibration_sha256="c" * 64,
        scene_sha256="s" * 64,
    )
    wrong_hash_report = wrong_hash_gate.check_trajectory(program(label="approach"), executor="servo_j")
    assert not wrong_hash_report.passed
    assert ViolationType.SELF_COLLISION in kinds(wrong_hash_report)


def test_approval_rejects_empty_serial_and_cartesian_without_current_evidence():
    approved_gate = gate()
    joint_program = program()
    report = approved_gate.check_trajectory(joint_program, executor="servo_j")
    with pytest.raises(ValueError, match="complete robot serial"):
        approved_gate.approve(joint_program, report, expected_serial_number=" ")

    cart_report = approved_gate.check_trajectory(joint_program, executor="servo_cartesian")
    with pytest.raises(ValueError, match="requires passing"):
        approved_gate.approve(joint_program, cart_report, expected_serial_number="XI130506XXXXXX")

    shadow, stages = approved_gate.shadow_joint_stream(joint_program)
    cfg = load_runtime_config("xarm6")
    evidence = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256=cart_report.program_sha256,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=shadow.copy(),
        stages=stages,
        policy=cfg.safety,
        kinematics=Kin(),
        collision=Collision(),
    )
    assert (
        approved_gate.approve(
            joint_program, cart_report, expected_serial_number="XI130506XXXXXX", sdk_evidence=evidence
        ).expected_serial_number
        == "XI130506XXXXXX"
    )
    with pytest.raises(ValueError, match="stale"):
        approved_gate.approve(
            joint_program, cart_report, expected_serial_number="DIFFERENT-SERIAL", sdk_evidence=evidence
        )
    expired = replace(
        evidence,
        created_at_unix_s=time.time() - SDK_SIMULATION_EVIDENCE_MAX_AGE_S - 1.0,
    )
    with pytest.raises(ValueError, match="expired"):
        approved_gate.approve(
            joint_program,
            cart_report,
            expected_serial_number="XI130506XXXXXX",
            sdk_evidence=expired,
        )


def test_sdk_simulation_success_failures_and_strict_loader(tmp_path):
    cfg = load_runtime_config("xarm6")
    shadow = np.zeros((2, 6))
    evidence = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=shadow.copy(),
        stages=("a", "b"),
        policy=cfg.safety,
        kinematics=Kin(),
        collision=Collision(),
    )
    assert evidence.passed and evidence.samples == 2

    bad = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI",
        program_sha256="p",
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=np.ones((2, 6)),
        stages=("a", "b"),
        policy=cfg.safety,
        kinematics=Kin(),
        collision=Collision(CollisionResult(True, -0.1, "link1", "table", environment=True)),
    )
    assert not bad.passed and bad.max_joint_error_rad == 1.0

    path = tmp_path / "sdk.json"
    path.write_text(json.dumps({**evidence.__dict__, "failures": []}), encoding="utf-8")
    assert load_sdk_simulation_evidence(path) == evidence
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="fields"):
        load_sdk_simulation_evidence(path)


def _stationary_seed_program(q0):
    """Zero-length MoveJ seed followed by a MoveL, like servo_cartesian pick-place."""

    q0 = np.asarray(q0, dtype=np.float64)
    pose_start = np.array([0.3, 0.0, 0.3])
    pose_end = np.array([0.3, 0.0, 0.29])
    return Program(
        [
            Segment(
                "movej",
                0.04,
                1.0,
                1.0,
                "start",
                q_start=q0,
                q_end=q0,
                q_samples=np.repeat(q0[None, :], 2, axis=0),
                samples_count=2,
            ),
            Segment(
                "movel",
                0.5,
                0.1,
                0.8,
                "home->pregrasp",
                pose_start=pose_start,
                pose_end=pose_end,
            ),
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )


@pytest.mark.parametrize(
    ("offset_rad", "projected"),
    [(5e-4, True), (5e-3, False)],
)
def test_stationary_seed_projection_is_bounded(offset_rad, projected):
    q0 = np.full(6, 0.1)
    solved = q0 + offset_rad
    timeline, violations = gate(kin=Kin(inverse=solved))._build_timeline(_stationary_seed_program(q0))

    assert not violations
    expected_start = solved if projected else q0
    # Row 0 is the q_start prefix, rows 1-2 are the stationary seed samples.
    assert np.allclose(timeline.q_rad[:3], expected_start, atol=0.0)


def test_approved_program_constructor_is_private_and_hash_tamper_is_rejected():
    from ufactory.safety import ApprovedProgram
    from ufactory.trajectory.execution import ExecutionRejected, execute_sim

    approved_gate = gate()
    joint_program = program()
    report = approved_gate.check_trajectory(joint_program, executor="servo_j")
    assert report.passed
    approved = approved_gate.approve(joint_program, report, expected_serial_number="XI130506XXXXXX")
    with pytest.raises(TypeError, match="only be created"):
        ApprovedProgram(joint_program, report, "XI130506XXXXXX", _issuer=object())
    joint_program.metadata["tampered"] = True
    with pytest.raises(ExecutionRejected, match="changed"):
        execute_sim(approved, lambda _: None)


def test_cartesian_simulation_approval_does_not_weaken_hardware_evidence_gate():
    from ufactory.trajectory.execution import execute_sim

    approved_gate = gate()
    joint_program = program()
    report = approved_gate.check_trajectory(joint_program, executor="servo_cartesian")

    simulated = approved_gate.approve_simulation(joint_program, report)
    assert simulated.expected_serial_number == "SIMULATED-xarm6_1305"
    execute_sim(simulated, lambda _: None)

    with pytest.raises(ValueError, match="requires passing current SDK simulation evidence"):
        approved_gate.approve(joint_program, report, expected_serial_number="XI130506XXXXXX")


def test_failed_movel_segment_does_not_shift_subsequent_timeline_sample_index():
    call_count = {"n": 0}

    class MidFailKin(Kin):
        def inverse(self, pose, seed):
            del pose
            call_count["n"] += 1
            # Call 1 is _project_stationary_seed on start_seg; calls 2..5 are failing_movel rows 0..3.
            if call_count["n"] == 5:
                raise RuntimeError("singular target at movel row 3")
            return np.asarray(seed, dtype=np.float64)

    q0 = np.zeros(6, dtype=np.float64)
    start_seg = Segment(
        "movej",
        0.02,
        1.0,
        2.0,
        "start",
        q_start=q0,
        q_end=q0,
        q_samples=q0[None, :],
        samples_count=1,
    )
    failing_movel = Segment(
        "movel",
        0.10,
        1.0,
        10.0,
        "bad-line",
        pose_start=np.array([0.30, 0.0, 0.30]),
        pose_end=np.array([0.35, 0.0, 0.30]),
        samples_count=5,
    )
    tail_samples = np.vstack(
        [
            np.zeros(6),
            np.array([2.99, 0.0, 0.0, 0.0, 0.0, 0.0]),
            np.zeros(6),
        ]
    )
    tail_movej = Segment(
        "movej",
        0.06,
        10.0,
        100.0,
        "tail",
        q_start=q0,
        q_end=q0,
        q_samples=tail_samples,
        samples_count=3,
    )
    prog = Program([start_seg, failing_movel, tail_movej], rate=50.0, robot_key="xarm6_1305")
    report = gate(kin=MidFailKin()).check_trajectory(prog, executor="servo_j")

    ik_fail = next(v for v in report.violations if v.stage == "bad-line" and v.type is ViolationType.INVALID_INPUT)
    joint_limit = next(v for v in report.violations if v.stage == "tail" and v.type is ViolationType.JOINT_LIMIT)
    # start_seg contributes 2 timeline rows (q_start + 1 sample: indices 0, 1).
    # failing_movel fails on its 4th row (offset=3 -> sample_index=5) and is discarded.
    # tail_movej rows occupy timeline indices 2, 3, 4; its 2nd row (offset=1) is at index 3.
    assert ik_fail.sample_index == 5
    assert joint_limit.sample_index == 3


def test_movel_pose_samples_6d_trajectory_check_hash_and_validation() -> None:
    from ufactory.safety.gate import program_sha256

    q0 = np.zeros(6, dtype=np.float64)
    poses_a = np.array(
        [
            [0.36, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0],
            [0.36, 0.0, 0.29, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    poses_b = np.array(
        [
            [0.36, 0.0, 0.30, 0.0, 1.0, 0.0, 0.0],
            [0.36, 0.0, 0.29, 0.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    seen_poses: list[np.ndarray] = []

    class CaptureKin(Kin):
        def inverse(self, pose, seed):
            del seed
            seen_poses.append(np.asarray(pose, dtype=np.float64).copy())
            return q0.copy()

    def _prog(poses: np.ndarray, *, with_pose_start: bool = True) -> Program:
        start_seg = Segment(
            "movej",
            0.0,
            1.0,
            1.0,
            "start",
            q_start=q0,
            q_end=q0,
            q_samples=q0[None, :],
            samples_count=1,
        )
        move_seg = Segment(
            "movel",
            0.04,
            1.0,
            1.0,
            "cart-6d",
            pose_start=poses[0, :3].copy() if with_pose_start else None,
            pose_end=poses[-1, :3].copy() if with_pose_start else None,
            pose_samples=poses,
            samples_count=len(poses),
        )
        return Program([start_seg, move_seg], rate=50.0, robot_key="xarm6_1305")

    prog_a = _prog(poses_a, with_pose_start=False)
    prog_b = _prog(poses_b)
    assert program_sha256(prog_a) != program_sha256(prog_b)

    report = gate(kin=CaptureKin()).check_trajectory(prog_a, executor="servo_cartesian")
    assert report.passed, report.violations
    np.testing.assert_allclose(seen_poses[0][3:7], [1.0, 0.0, 0.0, 0.0])

    zero_quat = np.array([[0.36, 0.0, 0.30, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    bad_quat_report = gate(kin=CaptureKin()).check_trajectory(_prog(zero_quat), executor="servo_cartesian")
    assert not bad_quat_report.passed
    assert any(
        v.type is ViolationType.INVALID_INPUT and "nonzero norm" in v.message for v in bad_quat_report.violations
    )

    class BadWidthSeg:
        kind = "movel"
        label = "bad-cols"
        duration = 0.02
        v_max = 1.0
        a_max = 1.0
        q_start = None
        q_end = None
        q_samples = None
        pose_start = None
        pose_end = None
        pose_samples = None
        gap_start = None
        gap_end = None

        def samples(self, _rate: float) -> tuple[np.ndarray, int]:
            return np.zeros((2, 5), dtype=np.float64), 2

    bad_cols_prog = Program(
        [
            Segment("movej", 0.0, 1.0, 1.0, "start", q_start=q0, q_end=q0, q_samples=q0[None, :], samples_count=1),
            BadWidthSeg(),  # type: ignore[list-item]
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    bad_cols_report = gate(kin=CaptureKin()).check_trajectory(bad_cols_prog, executor="servo_cartesian")
    assert not bad_cols_report.passed
    assert any(v.type is ViolationType.INVALID_INPUT and "xyz" in v.message for v in bad_cols_report.violations)


def test_issue_approved_program_rejects_failed_report():
    from ufactory.safety.approved import issue_approved_program

    joint_program = program()
    failed = gate(collision=Collision(CollisionResult(True, -0.01, "link1", "link4"))).check_trajectory(
        joint_program, executor="servo_j"
    )
    assert not failed.passed
    with pytest.raises(ValueError, match="cannot approve a failed trajectory check report"):
        issue_approved_program(joint_program, failed, "XI130506XXXXXX")


def test_sdk_simulation_validation_edge_cases_and_loader_errors(tmp_path):
    import math

    cfg = load_runtime_config("xarm6")
    shadow = np.zeros((2, 6))

    # Mismatched dimensions (1D shadow, mismatched firmware shape, mismatched stage length)
    ev_1d = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=np.zeros(6),
        firmware_joint_stream_rad=np.zeros(6),
        stages=("a",),
        policy=cfg.safety,
        kinematics=Kin(),
        collision=Collision(),
    )
    assert not ev_1d.passed and ev_1d.samples == 0
    assert any("identical dimensions" in f for f in ev_1d.failures)

    ev_stage_mismatch = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=shadow.copy(),
        stages=("a",),
        policy=cfg.safety,
        kinematics=Kin(),
        collision=Collision(),
    )
    assert not ev_stage_mismatch.passed
    assert any("identical dimensions" in f for f in ev_stage_mismatch.failures)

    # Non-finite shadow/firmware
    bad_fw = shadow.copy()
    bad_fw[0, 0] = np.nan
    ev_nan = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=bad_fw,
        stages=("a", "b"),
        policy=cfg.safety,
        kinematics=Kin(),
        collision=Collision(),
    )
    assert not ev_nan.passed
    assert any("NaN or infinity" in f for f in ev_nan.failures)

    # Wrong-length joint limits
    ev_lim = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=shadow.copy(),
        stages=("a", "b"),
        policy=cfg.safety,
        kinematics=Kin(),
        collision=Collision(),
        joint_lower_rad=np.full(5, -3.0),
        joint_upper_rad=np.full(5, 3.0),
    )
    assert not ev_lim.passed
    assert any("one value per joint" in f for f in ev_lim.failures)

    # FK returning < 3 values
    class ShortFk(Kin):
        def forward(self, q):
            return np.array([0.1, 0.2], dtype=np.float64)

    ev_short = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=shadow.copy(),
        stages=("a", "b"),
        policy=cfg.safety,
        kinematics=ShortFk(),
        collision=Collision(),
    )
    assert not ev_short.passed
    assert any("invalid pose at sample 0" in f for f in ev_short.failures)

    # Non-redundant 6-DOF arm with xyz-only FK passes with inf rotation error
    class XyzOnlyFk(Kin):
        def forward(self, q):
            return np.array([0.3, 0.0, 0.3], dtype=np.float64)

    ev_xyz = validate_sdk_simulation(
        robot_key=cfg.robot.key,
        serial_number="XI130506XXXXXX",
        program_sha256="p" * 64,
        config_sha256=cfg.sha256,
        shadow_joint_stream_rad=shadow,
        firmware_joint_stream_rad=shadow.copy(),
        stages=("a", "b"),
        policy=cfg.safety,
        kinematics=XyzOnlyFk(),
        collision=Collision(),
    )
    assert ev_xyz.passed and not ev_xyz.self_motion_allowed
    assert ev_xyz.max_ee_rotation_error_rad == math.inf

    # Invalid created_at_unix_s
    for bad_ts in (0.0, -1.0, math.nan):
        ev_ts = validate_sdk_simulation(
            robot_key=cfg.robot.key,
            serial_number="XI130506XXXXXX",
            program_sha256="p" * 64,
            config_sha256=cfg.sha256,
            shadow_joint_stream_rad=shadow,
            firmware_joint_stream_rad=shadow.copy(),
            stages=("a", "b"),
            policy=cfg.safety,
            kinematics=Kin(),
            collision=Collision(),
            created_at_unix_s=bad_ts,
        )
        assert not ev_ts.passed
        assert any("creation time is invalid" in f for f in ev_ts.failures)

    # Loader errors: missing file, invalid JSON, unsupported format_version
    with pytest.raises(ValueError, match="cannot read SDK simulation evidence"):
        load_sdk_simulation_evidence(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot read SDK simulation evidence"):
        load_sdk_simulation_evidence(bad_json)
    bad_version = tmp_path / "format.json"
    bad_version.write_text(json.dumps({**ev_xyz.__dict__, "format_version": 999, "failures": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported SDK simulation evidence format version"):
        load_sdk_simulation_evidence(bad_version)


@pytest.mark.parametrize(
    ("field", "label"),
    [
        ("program_sha256", "program"),
        ("config_sha256", "config"),
        ("urdf_sha256", "urdf"),
        ("calibration_sha256", "calibration"),
        ("scene_sha256", "scene"),
    ],
)
def test_approve_and_approve_simulation_reject_all_hash_mismatches(field, label):
    approved_gate = gate()
    joint_program = program()
    report = approved_gate.check_trajectory(joint_program, executor="servo_j")
    assert report.passed
    tampered = replace(report, **{field: "f" * 64})
    with pytest.raises(ValueError, match=f"changed bindings: {label}"):
        approved_gate.approve(joint_program, tampered, expected_serial_number="XI130506XXXXXX")
    with pytest.raises(ValueError, match=f"cannot approve simulation: changed bindings: {label}"):
        approved_gate.approve_simulation(joint_program, tampered)


def test_approve_and_approve_simulation_reject_failed_and_cross_robot_reports():
    approved_gate = gate()
    joint_program = program()
    report = approved_gate.check_trajectory(joint_program, executor="servo_j")
    failed = gate(collision=Collision(CollisionResult(True, -0.01, "link1", "link4"))).check_trajectory(
        joint_program, executor="servo_j"
    )
    cross_robot = replace(report, robot_key="lite6")

    for bad_report in (failed, cross_robot):
        with pytest.raises(ValueError, match="failed or cross-robot"):
            approved_gate.approve(joint_program, bad_report, expected_serial_number="XI130506XXXXXX")
        with pytest.raises(ValueError, match="failed or cross-robot simulation"):
            approved_gate.approve_simulation(joint_program, bad_report)


def test_runtime_monitor_backend_unavailable_invalid_fk_and_include_collision_false():
    assert gate(kin=None).runtime_monitor(np.zeros(6), "run").type is ViolationType.BACKEND_UNAVAILABLE
    assert gate(kin=Kin(fail=True)).runtime_monitor(np.zeros(6), "run").type is ViolationType.BACKEND_UNAVAILABLE
    assert (
        gate(kin=Kin(xyz=(np.nan, 0.0, 0.3))).runtime_monitor(np.zeros(6), "run").type
        is ViolationType.BACKEND_UNAVAILABLE
    )

    class ShortKin(Kin):
        def forward(self, q):
            return np.array([0.3, 0.0], dtype=np.float64)

    assert gate(kin=ShortKin()).runtime_monitor(np.zeros(6), "run").type is ViolationType.BACKEND_UNAVAILABLE
    assert gate(collision=Collision(fail=True)).runtime_monitor(np.zeros(6), "run", include_collision=False) is None
    assert gate(collision=None).runtime_monitor(np.zeros(6), "run", include_collision=False) is None
    assert (
        gate(collision=None).runtime_monitor(np.zeros(6), "run", include_collision=True).type
        is ViolationType.BACKEND_UNAVAILABLE
    )


def test_trajectory_check_segment_validation_fallback_collision_and_shadow_stream_errors():
    import math

    class RaisingSeg:
        kind = "movej"
        label = "raising"

        def samples(self, _rate: float):
            raise ValueError("bad seg")

    class BadMatrixSeg:
        kind = "movej"
        label = "bad-matrix"
        duration = 0.02
        v_max = 1.0
        a_max = 2.0
        q_start = None
        q_end = None
        pose_start = None
        pose_end = None
        gap_start = None
        gap_end = None

        def __init__(self, arr: np.ndarray):
            self._arr = arr

        def samples(self, _rate: float):
            return self._arr, len(self._arr)

    bad_samples_prog = Program(
        [
            RaisingSeg(),  # type: ignore[list-item]
            BadMatrixSeg(np.zeros(6)),  # type: ignore[list-item]
            BadMatrixSeg(np.empty((0, 6))),  # type: ignore[list-item]
            BadMatrixSeg(np.full((1, 6), np.nan)),  # type: ignore[list-item]
            BadMatrixSeg(np.zeros((1, 5))),  # type: ignore[list-item]
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    report = gate().check_trajectory(bad_samples_prog, executor="servo_j")
    assert not report.passed
    assert any("bad seg" in v.message for v in report.violations)
    assert any("cannot hash program: bad seg" in v.message for v in report.violations)
    assert any("finite non-empty matrix" in v.message for v in report.violations)
    assert any("expected 6 joints, got 5" in v.message for v in report.violations)

    empty_q_prog = Program(
        [
            Segment(
                "movej",
                0.02,
                1.0,
                2.0,
                "empty-q",
                q_start=np.zeros(6),
                q_end=np.zeros(6),
                q_samples=np.empty((0, 6)),
            )
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    empty_q_report = gate().check_trajectory(empty_q_prog, executor="servo_j")
    assert not empty_q_report.passed
    assert ViolationType.INVALID_INPUT in kinds(empty_q_report)

    with pytest.raises(ValueError, match="cannot build shadow joint stream"):
        gate().shadow_joint_stream(bad_samples_prog)

    # Non-positive / infinite / NaN rate fails closed with INVALID_INPUT without crashing,
    # including un-sampled MoveJ/MoveL segments with displacement that resample on demand.
    unsampled_movej = Program(
        [Segment("movej", 0.5, 1.0, 2.0, "move", q_start=np.zeros(6), q_end=np.array([0.2, 0, 0, 0, 0, 0]))],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    unsampled_movel = Program(
        [
            Segment(
                "movej",
                0.02,
                1.0,
                2.0,
                "start",
                q_start=np.zeros(6),
                q_end=np.zeros(6),
                q_samples=np.zeros((1, 6)),
                samples_count=1,
            ),
            Segment(
                "movel",
                0.5,
                0.1,
                0.2,
                "line",
                pose_start=np.array([0.3, 0.0, 0.3]),
                pose_end=np.array([0.35, 0.0, 0.3]),
            ),
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    for prog_case in (program(), unsampled_movej, unsampled_movel):
        for bad_rate in (0.0, -50.0, math.inf, -math.inf, math.nan):
            bad_prog = replace(prog_case, rate=bad_rate)
            bad_rate_report = gate().check_trajectory(bad_prog, executor="servo_j")
            assert not bad_rate_report.passed
            assert ViolationType.INVALID_INPUT in kinds(bad_rate_report)
            assert any("rate must be finite and positive" in v.message for v in bad_rate_report.violations)
            with pytest.raises(ValueError, match="rate must be finite and positive"):
                gate().shadow_joint_stream(bad_prog)
            with pytest.raises(ValueError, match="program rate must be finite and positive"):
                program_sha256(bad_prog)

    # MoveJ+MoveL with kin=None and require_kinematics=False fails closed (no valid FK -> current_q stays None)
    cfg_no_kin = load_runtime_config("xarm6")
    cfg_no_kin = replace(cfg_no_kin, safety=replace(cfg_no_kin.safety, require_kinematics=False))
    q0 = np.zeros(6)
    movej_then_movel = Program(
        [
            Segment("movej", 0.02, 1.0, 2.0, "start", q_start=q0, q_end=q0, q_samples=q0[None, :], samples_count=1),
            Segment(
                "movel",
                0.02,
                0.1,
                0.2,
                "line",
                pose_start=np.array([0.3, 0.0, 0.3]),
                pose_end=np.array([0.31, 0.0, 0.3]),
                samples_count=1,
            ),
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    no_kin_report = gate(config=cfg_no_kin, kin=None).check_trajectory(movej_then_movel, executor="servo_j")
    assert not no_kin_report.passed
    assert any("FK returned invalid xyz" in v.message for v in no_kin_report.violations)
    assert any("MoveL requires a preceding joint state" in v.message for v in no_kin_report.violations)

    # Zero-span gripper: exact closed_gap_m passes, offset fails
    cfg_zero_span = load_runtime_config("xarm6")
    assert cfg_zero_span.gripper is not None
    cfg_zero_span = replace(
        cfg_zero_span,
        gripper=replace(
            cfg_zero_span.gripper,
            adapter="vacuum",
            drive_joint="",
            all_joint_names=(),
            open_gap_m=0.0,
            closed_gap_m=0.0,
        ),
    )
    start = Segment("movej", 0.02, 1.0, 2.0, "start", q_start=q0, q_end=q0, q_samples=q0[None, :], samples_count=1)
    grip_ok = Segment("gripper", 0.02, 1.0, 1.0, "suction", gap_start=0.0, gap_end=0.0, samples_count=1)
    grip_bad = Segment("gripper", 0.02, 1.0, 1.0, "suction", gap_start=0.01, gap_end=0.01, samples_count=1)
    assert (
        gate(config=cfg_zero_span)
        .check_trajectory(Program([start, grip_ok], rate=50.0, robot_key="xarm6_1305"), executor="servo_j")
        .passed
    )
    bad_grip_report = gate(config=cfg_zero_span).check_trajectory(
        Program([start, grip_bad], rate=50.0, robot_key="xarm6_1305"), executor="servo_j"
    )
    assert ViolationType.INVALID_INPUT in kinds(bad_grip_report)

    # Collision backend exposing ONLY .check() runs fallback path and reports full-distance-fallback
    class CheckOnlyCollision:
        def __init__(self):
            self.calls = 0

        def check(self, q, *, stage, gripper_drive=None):
            self.calls += 1
            return CollisionResult(False, 1.0, "link1", "link3")

    check_only = CheckOnlyCollision()
    fb_report = gate(collision=check_only).check_trajectory(program(), executor="servo_j")
    assert fb_report.passed and check_only.calls == 3
    collision_check = next(check for check in fb_report.checks if check.name == "collision")
    assert collision_check.details["query_mode"] == "full-distance-fallback"


def test_stationary_seed_projection_early_returns():
    q0 = np.full(6, 0.1)
    solved = q0 + 5e-4

    # Non-stationary seed (q_end != q_start) must not project
    moving_seed = _stationary_seed_program(q0)
    moving_seed.segments[0] = replace(moving_seed.segments[0], q_end=q0 + 0.01)
    timeline_moving, violations_moving = gate(kin=Kin(inverse=solved))._build_timeline(moving_seed)
    assert not violations_moving and timeline_moving is not None
    assert np.allclose(timeline_moving.q_rad[:3], q0, atol=0.0)

    # MoveJ followed by another MoveJ must not project
    two_movej = Program(
        [
            Segment(
                "movej",
                0.04,
                1.0,
                1.0,
                "seed",
                q_start=q0,
                q_end=q0,
                q_samples=np.repeat(q0[None, :], 2, axis=0),
                samples_count=2,
            ),
            Segment(
                "movej",
                0.02,
                1.0,
                1.0,
                "next",
                q_start=q0,
                q_end=q0,
                q_samples=q0[None, :],
                samples_count=1,
            ),
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    timeline_jj, violations_jj = gate(kin=Kin(inverse=solved))._build_timeline(two_movej)
    assert not violations_jj and timeline_jj is not None
    assert np.allclose(timeline_jj.q_rad[:3], q0, atol=0.0)

    # Inverse raising RuntimeError during projection leaves start_q unprojected
    calls = {"n": 0}

    class FailFirstInverseKin(Kin):
        def inverse(self, pose, seed):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("projection failed")
            return np.asarray(seed, dtype=np.float64)

    timeline_fail, violations_fail = gate(kin=FailFirstInverseKin())._build_timeline(_stationary_seed_program(q0))
    assert not violations_fail and timeline_fail is not None
    assert np.allclose(timeline_fail.q_rad[:3], q0, atol=0.0)


@pytest.mark.parametrize(("variant", "open_m"), [("robotiq_2f_85", 0.085), ("robotiq_2f_140", 0.140)])
def test_safety_gate_maps_robotiq_gap_segments_to_drive_rad(variant: str, open_m: float) -> None:
    from pathlib import Path

    from ufactory.grippers.robotiq import robotiq_gap_m_to_sim_drive
    from ufactory.robots.assembly import compose_robot_urdf

    class _RecordingCollision:
        def __init__(self) -> None:
            self.drives: list[float] = []

        def check(self, q_rad: np.ndarray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
            del q_rad, stage
            if gripper_drive is not None:
                self.drives.append(float(gripper_drive))
            return CollisionResult(colliding=False, min_distance_m=0.05)

    config = load_runtime_config("xarm6", gripper=variant)
    collision = _RecordingCollision()
    urdf_path = Path(compose_robot_urdf("xarm6", variant))
    robotiq_gate = create_safety_gate(
        config,
        kinematics=Kin(xyz=(0.30, 0.00, 0.25)),
        collision=collision,
        calibration_sha256="b" * 64,
        scene_sha256="c" * 64,
        urdf_path=urdf_path,
    )
    home = np.asarray(config.arm.default_qpos_rad, dtype=np.float64)
    prog = Program(
        rate=50.0,
        segments=[
            Segment("movej", 0.1, 0.5, 1.0, q_start=home, q_end=home, label="start"),
            Segment("gripper", 0.1, 0.0, 0.0, gap_start=open_m, gap_end=0.022, label="grip"),
        ],
    )
    report = robotiq_gate.check_trajectory(prog, executor="servo_j")
    assert report.passed, report.violations
    expected_close = robotiq_gap_m_to_sim_drive(variant, 0.022)
    assert collision.drives[-1] == pytest.approx(expected_close, abs=1e-6)


def test_safety_gate_isolates_inplace_ik_mutation_and_rejects_bad_q_start_or_rate() -> None:
    # 1. In-place seed mutating / buffer-reusing inverse cannot hide ~0.998 rad MoveL round-trip jump.
    class _InPlaceMutatingKin(Kin):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def inverse(self, pose, seed):
            del pose
            self.calls += 1
            seed[0] = 1.0 if self.calls == 1 else 0.002
            return seed

    base_prog = program()
    movel_prog = Program(
        [
            *base_prog.segments,
            Segment(
                "movel",
                0.04,
                0.1,
                0.2,
                "cartesian_jump",
                pose_start=np.array([0.3, 0.0, 0.3]),
                pose_end=np.array([0.3, 0.0, 0.3]),
                pose_samples=np.array([[0.3, 0.0, 0.3], [0.3, 0.0, 0.3]], dtype=np.float64),
                samples_count=2,
            ),
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    jump_report = gate(kin=_InPlaceMutatingKin()).check_trajectory(movel_prog, executor="servo_j")
    assert not jump_report.passed
    assert ViolationType.IK_DISCONTINUITY in {v.type for v in jump_report.violations}

    # 2. Malformed explicit q_start on first MoveJ must report INVALID_INPUT rather than being silently dropped.
    for bad_q_start in (np.zeros(3, dtype=np.float64), np.full(6, np.nan, dtype=np.float64)):
        bad_start_prog = Program(
            [replace(base_prog.segments[0], q_start=bad_q_start)],
            rate=50.0,
            robot_key="xarm6_1305",
        )
        rep = gate().check_trajectory(bad_start_prog, executor="servo_j")
        assert not rep.passed
        assert ViolationType.INVALID_INPUT in {v.type for v in rep.violations}

    # 3. Non-numeric rate (None / "bad") must produce INVALID_INPUT report rather than raising TypeError/ValueError.
    for bad_rate in (None, "bad"):
        rep = gate().check_trajectory(replace(base_prog, rate=bad_rate), executor="servo_j")  # type: ignore[arg-type]
        assert not rep.passed
        assert ViolationType.INVALID_INPUT in {v.type for v in rep.violations}
        with pytest.raises(ValueError, match="program rate must be finite and positive"):
            program_sha256(replace(base_prog, rate=bad_rate))  # type: ignore[arg-type]


def test_safety_gate_rejects_movel_segments_under_servo_j_executor() -> None:
    mixed = program(samples=np.zeros((1, 6)))
    mixed.segments.append(
        Segment(
            "movel",
            0.02,
            0.1,
            0.2,
            "line",
            pose_samples=np.array([[0.3, 0.0, 0.3]], dtype=np.float64),
            samples_count=1,
        )
    )
    joint_report = gate().check_trajectory(mixed, executor="servo_j")
    assert not joint_report.passed
    assert any(
        v.type is ViolationType.INVALID_INPUT and "servo_j executor does not allow MoveL" in v.message
        for v in joint_report.violations
    )
    cart_report = gate().check_trajectory(mixed, executor="servo_cartesian")
    assert cart_report.passed, cart_report.violations

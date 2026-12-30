from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from ufactory.config import load_runtime_config
from ufactory.robots.paths import robot_urdf
from ufactory.safety import ArmState, CollisionResult, FaultClass
from ufactory.trajectory.execution import ExecutionBindings, execute_real
from ufactory.trajectory.segments import Program, Segment
from ufactory.trajectory.trajectory_check import create_safety_gate


class FakeKinematics:
    def forward(self, q_rad: np.ndarray) -> np.ndarray:
        return np.asarray((0.3, 0.0, 0.3))

    def inverse(self, pose: np.ndarray, seed_q_rad: np.ndarray) -> np.ndarray:
        return np.asarray(seed_q_rad)


class ClearCollision:
    def check(self, q_rad, *, stage, gripper_drive=None):
        return CollisionResult(False, 1.0, "link1", "link3")

    def check_all(self, q_rad, *, stage, gripper_drive=None):
        return (self.check(q_rad, stage=stage, gripper_drive=gripper_drive),)


class FakeClock:
    def __init__(self, wait_lateness_ns=()):
        self.now = 0
        self.wait_lateness_ns = deque(wait_lateness_ns)

    def monotonic_ns(self) -> int:
        return self.now

    def wait_until_ns(self, deadline_ns: int) -> None:
        self.now = max(self.now, deadline_ns)
        if self.wait_lateness_ns:
            self.now += self.wait_lateness_ns.popleft()


class FakeTransport:
    def __init__(self, clock: FakeClock, *, send_codes=(), stale=False):
        self.clock = clock
        self.send_codes = deque(send_codes)
        self.stale = stale
        self.state_code = 2
        self.send_times: list[int] = []
        self.targets: list[np.ndarray] = []
        self.pause_calls = 0
        self.stop_calls = 0
        self.disconnect_calls = 0

    def read_state(self) -> ArmState:
        stamp = self.clock.now - 100_000_000 if self.stale else self.clock.now
        return ArmState(
            q_rad=np.zeros(6),
            monotonic_ns=stamp,
            ready=self.state_code in (1, 2),
            state_code=self.state_code,
            serial_number="XI130506XXXXXX",
            robot_key="xarm6_1305",
        )

    def send_joint_target(self, q_rad: np.ndarray) -> int:
        self.send_times.append(self.clock.now)
        self.targets.append(np.asarray(q_rad).copy())
        return self.send_codes.popleft() if self.send_codes else 0

    def send_cartesian_target(self, pose: np.ndarray) -> int:
        raise AssertionError("joint-only timing fixture")

    def pause(self) -> int:
        self.pause_calls += 1
        self.state_code = 3
        return 0

    def stop(self) -> int:
        self.stop_calls += 1
        self.state_code = 4
        return 0

    def disconnect(self) -> None:
        self.disconnect_calls += 1


def _approved(samples: int = 4):
    config = load_runtime_config("xarm6")
    q0 = np.zeros(6)
    rows = np.stack([q0 + (index + 1) * 0.0005 for index in range(samples)])
    program = Program(
        [
            Segment(
                "movej",
                samples / 50.0,
                1.0,
                12.0,
                "approach",
                q_start=q0,
                q_end=rows[-1],
                q_samples=rows,
                samples_count=samples,
            )
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    urdf = robot_urdf(config.robot.key, config.robot.urdf)
    gate = create_safety_gate(
        config,
        kinematics=FakeKinematics(),
        collision=ClearCollision(),
        calibration_sha256="a" * 64,
        scene_sha256="b" * 64,
        urdf_path=urdf,
    )
    report = gate.check_trajectory(program, executor="servo_j")
    assert report.passed
    approved = gate.approve(program, report, expected_serial_number="XI130506XXXXXX")
    bindings = ExecutionBindings(
        robot_key="xarm6_1305",
        serial_number="XI130506XXXXXX",
        config_sha256=report.config_sha256,
        urdf_sha256=report.urdf_sha256,
        calibration_sha256=report.calibration_sha256,
        scene_sha256=report.scene_sha256,
    )
    return approved, bindings


def test_minor_lateness_resets_deadline_and_never_catches_up():
    approved, bindings = _approved(3)
    dt = 20_000_000
    clock = FakeClock((dt * 3 // 10, 0, 0))
    transport = FakeTransport(clock)
    result = execute_real(approved, transport=transport, bindings=bindings, confirm_real=True, clock=clock)
    assert result.completed
    assert result.minor_lateness_count == 1
    assert transport.send_times == [0, 26_000_000, 46_000_000]


def test_three_minor_misses_pause_without_auto_resume():
    approved, bindings = _approved(4)
    dt = 20_000_000
    clock = FakeClock((dt * 3 // 10,) * 3)
    transport = FakeTransport(clock)
    result = execute_real(approved, transport=transport, bindings=bindings, confirm_real=True, clock=clock)
    assert not result.completed
    assert result.fault is not None and result.fault.fault_class is FaultClass.PAUSE
    assert transport.pause_calls == 1
    assert transport.stop_calls == 0


def test_one_full_period_miss_stops():
    approved, bindings = _approved(2)
    clock = FakeClock((20_000_001,))
    transport = FakeTransport(clock)
    result = execute_real(approved, transport=transport, bindings=bindings, confirm_real=True, clock=clock)
    assert result.fault is not None and result.fault.fault_class is FaultClass.STOP
    assert transport.stop_calls == 1


def test_not_ready_retries_the_same_target_within_deadline():
    approved, bindings = _approved(1)
    clock = FakeClock()
    transport = FakeTransport(clock, send_codes=(9, 9, 0))
    result = execute_real(
        approved,
        transport=transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock,
        not_ready_codes=frozenset((9,)),
    )
    assert result.completed
    assert len(transport.targets) == 3
    assert all(np.array_equal(transport.targets[0], target) for target in transport.targets[1:])


def test_not_ready_deadline_and_stale_feedback_have_expected_faults():
    approved, bindings = _approved(1)
    clock = FakeClock()
    transport = FakeTransport(clock, send_codes=(9,) * 30)
    result = execute_real(
        approved,
        transport=transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock,
        not_ready_codes=frozenset((9,)),
    )
    assert result.fault is not None and result.fault.fault_class is FaultClass.PAUSE

    clock = FakeClock()
    stale_transport = FakeTransport(clock, stale=True)
    stale = execute_real(
        approved,
        transport=stale_transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock,
    )
    assert stale.fault is not None and stale.fault.fault_class is FaultClass.STOP


def test_real_execution_requires_explicit_confirmation():
    approved, bindings = _approved(1)
    with pytest.raises(RuntimeError, match="confirm-real"):
        execute_real(
            approved,
            transport=FakeTransport(FakeClock()),
            bindings=bindings,
            confirm_real=False,
        )


def test_on_tick_receives_segment_and_tick_index():
    approved, bindings = _approved(3)
    clock = FakeClock()
    transport = FakeTransport(clock)
    seen: list[tuple[str, int]] = []

    def on_tick(segment, tick_idx: int) -> None:
        seen.append((segment.label or segment.kind, tick_idx))

    result = execute_real(
        approved,
        transport=transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock,
        on_tick=on_tick,
    )
    assert result.completed
    assert seen == [("approach", 0), ("approach", 1), ("approach", 2)]


def test_on_tick_exception_becomes_stop_fault():
    approved, bindings = _approved(2)
    clock = FakeClock()
    transport = FakeTransport(clock)

    def on_tick(segment, tick_idx: int) -> None:
        raise RuntimeError("mirror boom")

    result = execute_real(
        approved,
        transport=transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock,
        on_tick=on_tick,
    )
    assert not result.completed
    assert result.fault is not None
    assert result.fault.fault_class is FaultClass.STOP
    assert "on_tick failed" in result.fault.message
    assert transport.stop_calls == 1
    assert result.sent_samples == 1


def test_state_5_deceleration_stop_triggers_not_ready_stop_fault():
    approved, bindings = _approved(3)
    clock = FakeClock()
    transport = FakeTransport(clock)

    def drop_to_state_5(_segment, tick_idx: int) -> None:
        if tick_idx == 0:
            transport.state_code = 5

    result = execute_real(
        approved,
        transport=transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock,
        on_tick=drop_to_state_5,
    )
    assert not result.completed
    assert result.fault is not None
    assert result.fault.fault_class is FaultClass.STOP
    assert "ready=False" in result.fault.message
    assert transport.stop_calls == 1


def test_send_exception_stops_and_preserves_cause():
    approved, bindings = _approved(3)
    clock = FakeClock()

    class SendFailTransport(FakeTransport):
        def send_joint_target(self, q_rad: np.ndarray) -> int:
            super().send_joint_target(q_rad)
            if len(self.send_times) == 2:
                raise TimeoutError("servo write timed out")
            return 0

    transport = SendFailTransport(clock)
    result = execute_real(approved, transport=transport, bindings=bindings, confirm_real=True, clock=clock)
    assert not result.completed
    assert result.sent_samples == 1
    assert len(transport.send_times) == 2
    assert transport.stop_calls == 1
    assert transport.pause_calls == 0
    assert result.fault is not None
    assert result.fault.fault_class is FaultClass.STOP
    assert result.fault.sample_index == 1
    assert result.fault.state_confirmed is True
    assert isinstance(result.fault.cause, TimeoutError)


def test_feedback_read_exception_triggers_stop_and_reports_fault():
    approved, bindings = _approved(3)
    clock = FakeClock()

    class FeedbackTimeoutTransport(FakeTransport):
        def read_state(self) -> ArmState:
            if self.send_times and not (self.stop_calls or self.pause_calls):
                raise TimeoutError("feedback sample unavailable")
            return super().read_state()

    transport = FeedbackTimeoutTransport(clock)
    result = execute_real(approved, transport=transport, bindings=bindings, confirm_real=True, clock=clock)
    assert not result.completed
    assert result.sent_samples == 1
    assert len(transport.send_times) == 1
    assert transport.stop_calls == 1
    assert transport.pause_calls == 0
    assert result.fault is not None
    assert result.fault.fault_class is FaultClass.STOP
    assert result.fault.sample_index == 0
    assert result.fault.state_confirmed is True
    assert isinstance(result.fault.cause, TimeoutError)


def test_stop_confirmation_failure_marks_state_unconfirmed_and_warns():
    approved, bindings = _approved(3)
    clock = FakeClock()

    class UnconfirmedStopTransport(FakeTransport):
        def read_state(self) -> ArmState:
            if self.send_times:
                raise OSError("controller link lost")
            return super().read_state()

        def stop(self) -> int:
            self.stop_calls += 1
            raise OSError("stop rpc failed")

    transport = UnconfirmedStopTransport(clock)
    result = execute_real(approved, transport=transport, bindings=bindings, confirm_real=True, clock=clock)
    assert not result.completed
    assert result.fault is not None
    assert result.fault.state_confirmed is False
    assert isinstance(result.fault.cause, OSError)
    assert transport.stop_calls == 1
    assert transport.disconnect_calls == 1
    assert any("unconfirmed" in warning.lower() for warning in result.warnings)


def test_initial_read_state_exception_stops_and_preserves_cause():
    approved, bindings = _approved(2)

    clock_confirmed = FakeClock()

    class InitialReadConfirmTimeoutTransport(FakeTransport):
        def __init__(self, clock: FakeClock):
            super().__init__(clock)
            self._reads = 0

        def read_state(self) -> ArmState:
            self._reads += 1
            if self._reads == 1:
                raise TimeoutError("initial state read timed out")
            return super().read_state()

    confirmed_transport = InitialReadConfirmTimeoutTransport(clock_confirmed)
    confirmed_result = execute_real(
        approved,
        transport=confirmed_transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock_confirmed,
    )
    assert not confirmed_result.completed
    assert confirmed_result.sent_samples == 0
    assert len(confirmed_transport.send_times) == 0
    assert confirmed_transport.stop_calls == 1
    assert confirmed_transport.disconnect_calls == 0
    assert confirmed_result.fault is not None
    assert confirmed_result.fault.fault_class is FaultClass.STOP
    assert confirmed_result.fault.sample_index == 0
    assert confirmed_result.fault.state_confirmed is True
    assert isinstance(confirmed_result.fault.cause, TimeoutError)

    clock_unconfirmed = FakeClock()

    class InitialReadAlwaysTimeoutTransport(FakeTransport):
        def read_state(self) -> ArmState:
            raise TimeoutError("persistent read timeout")

    unconfirmed_transport = InitialReadAlwaysTimeoutTransport(clock_unconfirmed)
    unconfirmed_result = execute_real(
        approved,
        transport=unconfirmed_transport,
        bindings=bindings,
        confirm_real=True,
        clock=clock_unconfirmed,
    )
    assert not unconfirmed_result.completed
    assert unconfirmed_result.sent_samples == 0
    assert unconfirmed_transport.stop_calls == 1
    assert unconfirmed_transport.disconnect_calls == 1
    assert unconfirmed_result.fault is not None
    assert unconfirmed_result.fault.fault_class is FaultClass.STOP
    assert unconfirmed_result.fault.sample_index == 0
    assert unconfirmed_result.fault.state_confirmed is False
    assert isinstance(unconfirmed_result.fault.cause, TimeoutError)
    assert any("unconfirmed" in warning.lower() for warning in unconfirmed_result.warnings)


def test_execute_real_honors_custom_safety_policy_timing_thresholds():
    config = load_runtime_config(
        "xarm6",
        overrides={
            "safety.minor_lateness_ratio": 0.10,
            "safety.minor_lateness_limit_per_s": 1,
            "safety.feedback_stale_periods": 1.0,
        },
    )
    q0 = np.zeros(6)
    rows = np.stack([q0 + (index + 1) * 0.0005 for index in range(3)])
    program = Program(
        [
            Segment(
                "movej",
                3 / 50.0,
                1.0,
                12.0,
                "approach",
                q_start=q0,
                q_end=rows[-1],
                q_samples=rows,
                samples_count=3,
            )
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    urdf = robot_urdf(config.robot.key, config.robot.urdf)
    gate = create_safety_gate(
        config,
        kinematics=FakeKinematics(),
        collision=ClearCollision(),
        calibration_sha256="a" * 64,
        scene_sha256="b" * 64,
        urdf_path=urdf,
    )
    report = gate.check_trajectory(program, executor="servo_j")
    assert report.passed
    approved = gate.approve(program, report, expected_serial_number="XI130506XXXXXX")
    bindings = ExecutionBindings(
        robot_key="xarm6_1305",
        serial_number="XI130506XXXXXX",
        config_sha256=report.config_sha256,
        urdf_sha256=report.urdf_sha256,
        calibration_sha256=report.calibration_sha256,
        scene_sha256=report.scene_sha256,
    )

    # 3 ms > 10% of 20 ms (2 ms) with limit=1 must immediately PAUSE on the first minor miss.
    clock_late = FakeClock((3_000_000,))
    tr_late = FakeTransport(clock_late)
    res_late = execute_real(approved, transport=tr_late, bindings=bindings, confirm_real=True, clock=clock_late)
    assert not res_late.completed
    assert res_late.minor_lateness_count == 1
    assert res_late.fault is not None and res_late.fault.fault_class is FaultClass.PAUSE

    # 21 ms > 1.0 * 20 ms must trigger stale-feedback STOP; 19 ms passes.
    for age_ms, should_pass in ((19, True), (21, False)):
        clock_age = FakeClock()

        class _AgedTransport(FakeTransport):
            def read_state(self, _age_ms: int = age_ms) -> ArmState:
                st = super().read_state()
                if self.targets:
                    return ArmState(
                        q_rad=st.q_rad,
                        monotonic_ns=st.monotonic_ns - _age_ms * 1_000_000,
                        ready=st.ready,
                        error_code=st.error_code,
                        state_code=st.state_code,
                        serial_number=st.serial_number,
                        robot_key=st.robot_key,
                    )
                return st

        tr_age = _AgedTransport(clock_age)
        res_age = execute_real(approved, transport=tr_age, bindings=bindings, confirm_real=True, clock=clock_age)
        assert res_age.completed is should_pass
        if not should_pass:
            assert res_age.fault is not None and res_age.fault.fault_class is FaultClass.STOP
            assert "stale" in res_age.fault.message


@pytest.mark.parametrize("bad_case", ["nan_initial", "short_initial", "future_initial", "short_mid"])
def test_execute_real_rejects_invalid_initial_and_mismatched_shape_feedback(bad_case: str):
    approved, bindings = _approved(2)
    clock = FakeClock()

    class _BadFeedbackTransport(FakeTransport):
        def read_state(self) -> ArmState:
            st = super().read_state()
            if bad_case == "nan_initial" and not self.targets:
                return ArmState(
                    q_rad=np.full(6, np.nan),
                    monotonic_ns=st.monotonic_ns,
                    ready=st.ready,
                    state_code=st.state_code,
                    serial_number=st.serial_number,
                    robot_key=st.robot_key,
                )
            if bad_case == "short_initial" and not self.targets:
                return ArmState(
                    q_rad=np.zeros(5),
                    monotonic_ns=st.monotonic_ns,
                    ready=st.ready,
                    state_code=st.state_code,
                    serial_number=st.serial_number,
                    robot_key=st.robot_key,
                )
            if bad_case == "future_initial" and not self.targets:
                return ArmState(
                    q_rad=st.q_rad,
                    monotonic_ns=st.monotonic_ns + 1_000_000,
                    ready=st.ready,
                    state_code=st.state_code,
                    serial_number=st.serial_number,
                    robot_key=st.robot_key,
                )
            if bad_case == "short_mid" and self.targets:
                return ArmState(
                    q_rad=np.zeros(5),
                    monotonic_ns=st.monotonic_ns,
                    ready=st.ready,
                    state_code=st.state_code,
                    serial_number=st.serial_number,
                    robot_key=st.robot_key,
                )
            return st

    tr = _BadFeedbackTransport(clock)
    res = execute_real(approved, transport=tr, bindings=bindings, confirm_real=True, clock=clock)
    assert not res.completed
    assert res.fault is not None and res.fault.fault_class is FaultClass.STOP
    assert tr.stop_calls == 1
    if bad_case.endswith("_initial"):
        assert res.sent_samples == 0
        assert len(tr.targets) == 0
    else:
        assert res.sent_samples == 1


def test_execute_real_rejects_mismatched_executor_and_missing_gripper_sender():
    from ufactory.safety.approved import issue_approved_program
    from ufactory.safety.gate import program_sha256
    from ufactory.safety.models import TrajectoryCheckReport
    from ufactory.trajectory.execution import ExecutionRejected

    approved, bindings = _approved(1)

    # 1. Even a forged servo_j approval containing MoveL must be rejected before any send.
    mixed = Program(
        [
            *approved.program.segments,
            Segment("movel", 0.02, 0.1, 0.2, "line", pose_samples=np.array([[0.3, 0.0, 0.3]])),
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    mixed_report = TrajectoryCheckReport(
        format_version=1,
        passed=True,
        program_sha256=program_sha256(mixed),
        robot_key=bindings.robot_key,
        executor="servo_j",
        config_sha256=bindings.config_sha256,
        urdf_sha256=bindings.urdf_sha256,
        calibration_sha256=bindings.calibration_sha256,
        scene_sha256=bindings.scene_sha256,
        checks=(),
        violations=(),
    )
    forged_mixed = issue_approved_program(
        mixed,
        mixed_report,
        bindings.serial_number,
        safety_policy=approved.safety_policy,
        expected_dof=6,
    )
    tr_mixed = FakeTransport(FakeClock())
    with pytest.raises(ExecutionRejected, match="servo_j approval cannot execute Cartesian"):
        execute_real(forged_mixed, transport=tr_mixed, bindings=bindings, confirm_real=True, clock=tr_mixed.clock)
    assert len(tr_mixed.targets) == 0

    # 2. Program containing gripper commands requires an explicit gripper_sender.
    with_gripper = Program(
        [
            *approved.program.segments,
            Segment("gripper", 0.02, 0.1, 0.5, "grip", gap_start=0.08, gap_end=0.04, samples_count=1),
        ],
        rate=50.0,
        robot_key="xarm6_1305",
    )
    grip_report = TrajectoryCheckReport(
        format_version=1,
        passed=True,
        program_sha256=program_sha256(with_gripper),
        robot_key=bindings.robot_key,
        executor="servo_j",
        config_sha256=bindings.config_sha256,
        urdf_sha256=bindings.urdf_sha256,
        calibration_sha256=bindings.calibration_sha256,
        scene_sha256=bindings.scene_sha256,
        checks=(),
        violations=(),
    )
    approved_grip = issue_approved_program(
        with_gripper,
        grip_report,
        bindings.serial_number,
        safety_policy=approved.safety_policy,
        expected_dof=6,
    )
    tr_grip = FakeTransport(FakeClock())
    with pytest.raises(ExecutionRejected, match="gripper_sender"):
        execute_real(
            approved_grip,
            transport=tr_grip,
            bindings=bindings,
            confirm_real=True,
            clock=tr_grip.clock,
            gripper_sender=None,
        )
    assert len(tr_grip.targets) == 0

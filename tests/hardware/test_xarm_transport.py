"""Unit tests for ufactory.hardware.transport.XArmTransport."""

from __future__ import annotations

import numpy as np
import pytest

from ufactory.hardware.transport import XArmTransport

G2_TCP_OFFSET = (0.0, 0.0, 173.5, 0.0, 0.0, 0.0)


@pytest.fixture(autouse=True)
def _no_xarm_settle_sleep(monkeypatch):
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)


class _FakeArm:
    def __init__(self, q: np.ndarray, *, xyz_mm: np.ndarray | None = None, initial_approx: int = 0):
        self.q = np.asarray(q, dtype=np.float64).copy()
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = 2
        self.mode = 0
        self.axis = int(self.q.size)
        self.approx_state = int(initial_approx)
        self.calls: list[tuple] = []
        self.xyz_mm = (
            np.asarray(xyz_mm, dtype=np.float64).copy()
            if xyz_mm is not None
            else np.asarray([100.0, 0.0, 100.0], dtype=np.float64)
        )
        self.rpy_rad = np.asarray([np.pi, 0.0, 0.0], dtype=np.float64)

    def get_servo_angle(self, is_radian=True):
        del is_radian
        return 0, self.q.tolist()

    def get_position(self, is_radian=True):
        del is_radian
        return 0, [*self.xyz_mm.tolist(), *self.rpy_rad.tolist()]

    def get_state(self):
        return 0, self.state

    def get_allow_approx_motion(self) -> tuple[int, int]:
        return 0, self.approx_state

    def set_allow_approx_motion(self, on_off: bool) -> int:
        self.approx_state = 1 if on_off else 0
        self.calls.append(("set_allow_approx_motion", bool(on_off)))
        return 0

    def set_servo_angle(self, angle, speed, mvacc, wait=True, is_radian=True):
        del is_radian
        self.calls.append(("set_servo_angle", list(angle), float(speed), float(mvacc), bool(wait)))
        self.q = np.asarray(angle, dtype=np.float64)
        return 0

    def set_position(self, *pose, speed=100.0, mvacc=500.0, wait=True, is_radian=True):
        del is_radian
        self.calls.append(("set_position", list(pose), float(speed), float(mvacc), bool(wait)))
        self.xyz_mm = np.asarray(pose[:3], dtype=np.float64)
        self.rpy_rad = np.asarray(pose[3:6], dtype=np.float64)
        return 0

    def motion_enable(self, enable=True):
        self.calls.append(("motion_enable", bool(enable)))
        return 0

    def set_mode(self, mode):
        self.mode = int(mode)
        self.calls.append(("set_mode", int(mode)))
        return 0

    def set_state(self, state):
        requested = int(state)
        self.state = 2 if requested == 0 else requested
        self.calls.append(("set_state", requested))
        return 0

    def disconnect(self):
        self.connected = False


class _RecordingCartesianArm(_FakeArm):
    def set_servo_cartesian(self, mvpose, speed, mvacc, mvtime, is_radian=True):
        del speed, mvacc, mvtime, is_radian
        self.calls.append(("set_servo_cartesian", list(mvpose)))
        return 0


def test_xarm_transport_approx_motion_methods() -> None:
    arm = _FakeArm(np.zeros(6), initial_approx=0)
    transport = XArmTransport(arm, robot_key="uf850", serial_number="FX851005XXXXXX")
    assert transport.get_allow_approx_motion() == (0, 0)
    assert transport.is_approx_motion is False
    assert transport.set_allow_approx_motion(True) == 0
    assert transport.get_allow_approx_motion() == (0, 1)
    assert transport.is_approx_motion is True
    with pytest.raises(TypeError, match="bool"):
        transport.set_allow_approx_motion(1)  # type: ignore[arg-type]


def test_preposition_joints_uses_blocking_set_servo_angle_not_servo_stream():
    start = np.asarray([0.1, -0.2, 0.0, 0.0, 0.3, 0.0])
    target = np.asarray([0.0, -0.5, 0.0, 0.0, 0.5, 0.0])
    arm = _FakeArm(start)
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    err = transport.preposition_joints(target, speed_rad_s=0.2, mvacc_rad_s2=1.5, tolerance_rad=0.02)
    assert err <= 0.02
    assert any(call[0] == "set_servo_angle" for call in arm.calls)
    assert not any(call[0] == "set_servo_angle_j" for call in arm.calls)
    assert np.allclose(arm.q, target)


def test_preposition_cartesian_uses_blocking_set_position_gripper_down():
    arm = _FakeArm(np.zeros(6), xyz_mm=np.asarray([100.0, 50.0, 80.0]))
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    target = np.asarray([0.30, 0.00, 0.30])
    xyz_err, rpy_err = transport.preposition_cartesian(target, speed_mm_s=80.0, mvacc_mm_s2=400.0)
    assert xyz_err <= 2.0
    assert rpy_err <= 0.05
    assert any(call[0] == "set_position" for call in arm.calls)
    assert np.allclose(arm.xyz_mm, target * 1000.0)
    assert np.allclose(arm.rpy_rad, [np.pi, 0.0, 0.0])


def test_preposition_cartesian_wraps_plus_minus_pi_roll_branch_cut():
    arm = _FakeArm(np.zeros(6), xyz_mm=np.asarray([100.0, 50.0, 80.0]))
    orig_set_position = arm.set_position

    def set_position_reporting_minus_pi(*pose, **kwargs):
        rc = orig_set_position(*pose, **kwargs)
        # Firmware atan2 commonly reports roll=-pi for a commanded +pi gripper-down pose.
        arm.rpy_rad = np.asarray([-np.pi, 0.0, 0.0], dtype=np.float64)
        return rc

    arm.set_position = set_position_reporting_minus_pi
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    xyz_err, rpy_err = transport.preposition_cartesian(np.asarray([0.30, 0.00, 0.30]))
    assert xyz_err == pytest.approx(0.0, abs=1e-9)
    assert rpy_err == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("initial_state", [4, 5])
def test_leave_software_stop_clears_state_4_and_5_without_clean_error(initial_state: int):
    arm = _FakeArm(np.zeros(6))
    arm.state = initial_state
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    assert transport.read_state().ready is False
    transport.leave_software_stop()
    assert arm.state == 2
    assert transport.read_state().ready is True
    assert ("set_state", 0) in arm.calls
    assert not any(call[0] == "clean_error" for call in arm.calls)


@pytest.mark.parametrize(("state_code", "expected_ready"), [(1, True), (2, True), (3, False), (4, False), (5, False)])
def test_read_state_ready_whitelist_excludes_state_5_decel_stop(state_code: int, expected_ready: bool):
    arm = _FakeArm(np.zeros(6))
    arm.state = state_code
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    assert transport.read_state().ready is expected_ready


def test_read_state_truncates_padded_seven_vector_to_axis():
    arm = _FakeArm(np.zeros(6))
    arm.q = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 9.9])
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    state = transport.read_state()
    assert state.q_rad.shape == (6,)
    assert np.allclose(state.q_rad, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


def test_send_cartesian_target_zero_offset_is_unchanged():
    arm = _RecordingCartesianArm(np.zeros(6))
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    assert transport.send_cartesian_target(np.asarray([0.30, 0.05, 0.25])) == 0
    sent = arm.calls[-1][1]
    assert sent[:3] == pytest.approx([300.0, 50.0, 250.0])
    assert abs(sent[3]) == pytest.approx(np.pi)
    assert sent[4:] == pytest.approx([0.0, 0.0], abs=1e-12)


def test_send_cartesian_target_applies_tcp_offset_gripper_down():
    arm = _RecordingCartesianArm(np.zeros(6))
    transport = XArmTransport(
        arm,
        robot_key="xarm6_1305",
        serial_number="XI130506XXXXXX",
        tcp_offset=G2_TCP_OFFSET,
    )
    transport.send_cartesian_target(np.asarray([0.30, 0.05, 0.25]))
    sent = arm.calls[-1][1]
    # Gripper-down flips the tool z axis, so the TCP is 173.5 mm below the flange.
    assert sent[:3] == pytest.approx([300.0, 50.0, 250.0 - 173.5])
    assert abs(sent[3]) == pytest.approx(np.pi)


def test_send_cartesian_target_matches_pose_flange_to_tcp_with_rotated_offset():
    from ufactory.kinematics.tcp_offset import pose_flange_to_tcp

    offset = (10.0, -5.0, 120.0, 0.0, 0.0, np.pi / 2.0)
    rpy = (np.pi, 0.1, -0.3)
    arm = _RecordingCartesianArm(np.zeros(6))
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX", tcp_offset=offset)
    transport.send_cartesian_target(np.asarray([0.30, 0.05, 0.25, *rpy]))
    expected = pose_flange_to_tcp([300.0, 50.0, 250.0, *rpy], offset)
    assert arm.calls[-1][1] == pytest.approx(expected.tolist())


def test_transport_rejects_invalid_tcp_offset():
    with pytest.raises(ValueError, match="tcp_offset"):
        XArmTransport(_FakeArm(np.zeros(6)), robot_key="xarm6_1305", serial_number="X" * 14, tcp_offset=[0.0, 1.0])


def test_preposition_cartesian_commands_and_checks_tcp_pose():
    arm = _FakeArm(np.zeros(6), xyz_mm=np.asarray([100.0, 50.0, 80.0]))
    transport = XArmTransport(
        arm,
        robot_key="xarm6_1305",
        serial_number="XI130506XXXXXX",
        tcp_offset=G2_TCP_OFFSET,
    )
    xyz_err, rpy_err = transport.preposition_cartesian(np.asarray([0.30, 0.00, 0.30]))
    assert xyz_err == pytest.approx(0.0, abs=1e-9)
    assert rpy_err == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(arm.xyz_mm, [300.0, 0.0, 300.0 - 173.5])


def test_prime_joint_stream_stops_on_get_state_timeout_or_non_ready():
    q = np.zeros(6, dtype=np.float64)

    class _PrimeArm(_FakeArm):
        def __init__(self, *, raise_timeout: bool = False, reported_state: int = 2):
            super().__init__(q)
            self.mode = 1
            self.raise_timeout = raise_timeout
            self.reported_state = reported_state
            self.servo_j_calls = 0

        def set_servo_angle_j(self, angles, speed, mvacc, mvtime, is_radian=True):
            del angles, speed, mvacc, mvtime, is_radian
            self.servo_j_calls += 1
            return 0

        def get_state(self):
            if self.raise_timeout:
                raise TimeoutError("get_state timed out after servoj prime")
            return 0, self.reported_state

    arm_timeout = _PrimeArm(raise_timeout=True)
    transport_timeout = XArmTransport(arm_timeout, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    with pytest.raises(TimeoutError, match="get_state timed out"):
        transport_timeout.prime_joint_stream(q)
    assert arm_timeout.servo_j_calls == 1
    assert ("set_state", 4) in arm_timeout.calls

    arm_timeout_no_stop = _PrimeArm(raise_timeout=True)
    transport_no_stop = XArmTransport(arm_timeout_no_stop, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    with pytest.raises(TimeoutError, match="get_state timed out"):
        transport_no_stop.prime_joint_stream(q, stop_on_error=False)
    assert arm_timeout_no_stop.servo_j_calls == 1
    assert ("set_state", 4) not in arm_timeout_no_stop.calls

    arm_not_ready = _PrimeArm(reported_state=5)
    transport_not_ready = XArmTransport(arm_not_ready, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    with pytest.raises(RuntimeError, match="left ready state"):
        transport_not_ready.prime_joint_stream(q)
    assert arm_not_ready.servo_j_calls == 1
    assert ("set_state", 4) in arm_not_ready.calls

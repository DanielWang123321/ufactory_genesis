"""CPU regressions for manipulation preposition and SDK simulation helpers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.config import load_runtime_config
from ufactory.hardware.transport import XArmTransport
from ufactory.manipulation.commands import (
    ensure_cartesian_program_start as _ensure_cartesian_program_start,
)
from ufactory.manipulation.commands import (
    ensure_program_start as _ensure_program_start,
)
from ufactory.manipulation.commands import (
    plan_preposition_program as _plan_preposition_program,
)
from ufactory.manipulation.commands import (
    prepare_real_gripper_sender as _prepare_real_gripper_sender,
)
from ufactory.manipulation.commands import (
    sdk_sim_feedback as _sdk_sim_feedback,
)
from ufactory.manipulation.commands import (
    validate_robot_identity as _validate_robot_identity,
)
from ufactory.trajectory.segments import Program, Segment


@pytest.fixture(autouse=True)
def _no_xarm_settle_sleep(monkeypatch):
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)


class _FakeArm:
    def __init__(self, q: np.ndarray, *, xyz_mm: np.ndarray | None = None):
        self.q = np.asarray(q, dtype=np.float64).copy()
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = 2
        self.mode = 0
        self.axis = int(self.q.size)
        self.calls: list[tuple] = []
        # Default far from Cartesian home so preposition tests exercise set_position.
        self.xyz_mm = (
            np.asarray(xyz_mm, dtype=np.float64).copy()
            if xyz_mm is not None
            else np.asarray([100.0, 0.0, 100.0], dtype=np.float64)
        )
        self.rpy_rad = np.asarray([np.pi, 0.0, 0.0], dtype=np.float64)

    def get_servo_angle(self, is_radian=True):
        return 0, self.q.tolist()

    def get_position(self, is_radian=True):
        return 0, [*self.xyz_mm.tolist(), *self.rpy_rad.tolist()]

    def get_state(self):
        return 0, self.state

    def set_servo_angle(self, angle, speed, mvacc, wait=True, is_radian=True):
        self.calls.append(("set_servo_angle", list(angle), float(speed), float(mvacc), bool(wait)))
        self.q = np.asarray(angle, dtype=np.float64)
        return 0

    def set_position(self, *pose, speed=100.0, mvacc=500.0, wait=True, is_radian=True):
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


class _FakeSdkSimArm(_FakeArm):
    def __init__(self, physical_q: np.ndarray, *, tcp_offset=(0.0, 0.0, 173.5, 0.0, 0.0, 0.0)):
        super().__init__(physical_q)
        self.physical_q = np.asarray(physical_q, dtype=np.float64).copy()
        self.virtual_q = self.physical_q.copy()
        self.simulation_enabled = False
        self.tcp_offset = list(tcp_offset)

    @property
    def is_simulation_robot(self):
        return self.simulation_enabled

    def set_simulation_robot(self, enabled):
        self.simulation_enabled = bool(enabled)
        self.calls.append(("set_simulation_robot", self.simulation_enabled))
        return 0

    def get_servo_angle(self, is_radian=True):
        q = self.virtual_q if self.simulation_enabled else self.physical_q
        return 0, q.tolist()

    def set_servo_angle(self, angle, speed, mvacc, wait=True, is_radian=True):
        assert self.simulation_enabled
        self.calls.append(("set_servo_angle", list(angle), float(speed), float(mvacc), bool(wait)))
        self.virtual_q = np.asarray(angle, dtype=np.float64)
        return 0

    def set_servo_angle_j(self, angles, speed, mvacc, mvtime, is_radian=True):
        assert self.simulation_enabled
        self.calls.append(("set_servo_angle_j", list(angles)))
        self.virtual_q = np.asarray(angles, dtype=np.float64)
        return 0

    def set_servo_cartesian(self, mvpose, speed, mvacc, mvtime, is_radian=True):
        assert self.simulation_enabled
        self.calls.append(("set_servo_cartesian", list(mvpose)))
        return 0

    def set_state(self, state):
        requested = int(state)
        self.state = 2 if requested == 0 else requested
        self.calls.append(("set_state", requested))
        return 0


def test_ensure_program_start_requires_confirm_when_far_from_default():
    start = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = np.asarray([0.0, -0.5, 0.0, 0.0, 0.5, 0.0])
    transport = XArmTransport(_FakeArm(start), robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    with pytest.raises(RuntimeError, match="--confirm-real"):
        _ensure_program_start(transport, target, allow_preposition=False)


def test_ensure_program_start_prepositions_when_allowed():
    start = np.asarray([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    target = np.asarray([0.0, -0.5, 0.0, 0.0, 0.5, 0.0])
    arm = _FakeArm(start)
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    reached = _ensure_program_start(transport, target, allow_preposition=True)
    assert np.allclose(reached, target)
    assert any(call[0] == "set_servo_angle" for call in arm.calls)


def test_ensure_cartesian_program_start_requires_confirm_when_far():
    transport = XArmTransport(_FakeArm(np.zeros(6)), robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    with pytest.raises(RuntimeError, match="--confirm-real"):
        _ensure_cartesian_program_start(
            transport,
            np.asarray([0.30, 0.00, 0.30]),
            allow_preposition=False,
        )


def test_ensure_cartesian_program_start_prepositions_when_allowed():
    arm = _FakeArm(np.zeros(6), xyz_mm=np.asarray([100.0, 0.0, 100.0]))
    transport = XArmTransport(arm, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    target = np.asarray([0.30, 0.00, 0.30])
    _ensure_cartesian_program_start(transport, target, allow_preposition=True)
    assert any(call[0] == "set_position" for call in arm.calls)
    assert np.allclose(arm.xyz_mm, target * 1000.0)


def test_sdk_sim_feedback_prepositions_only_virtual_robot(monkeypatch):
    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", lambda _seconds: None)
    physical_start = np.asarray([0.3, -0.2, 0.1, 0.0, 0.2, -0.1])
    virtual_start = np.asarray([0.0, -0.5, 0.0, 0.0, 0.5, 0.0])
    virtual_end = virtual_start + np.asarray([0.01, 0.0, 0.0, 0.0, 0.0, 0.0])
    segment = Segment(
        kind="movej",
        duration=0.02,
        v_max=1.0,
        a_max=2.0,
        label="move",
        q_start=virtual_start,
        q_end=virtual_end,
        q_samples=np.stack((virtual_start, virtual_end)),
        samples_count=2,
    )
    program = Program([segment], rate=50.0, robot_key="xarm6_1305")
    config = load_runtime_config("xarm6")
    arm = _FakeSdkSimArm(physical_start)

    feedback = _sdk_sim_feedback(arm, program, config, virtual_start)

    assert np.allclose(feedback, np.stack((virtual_start, virtual_start, virtual_end)))
    assert np.allclose(arm.physical_q, physical_start)
    assert ("set_simulation_robot", True) in arm.calls
    assert ("set_simulation_robot", False) in arm.calls
    assert not arm.simulation_enabled
    assert next(call for call in arm.calls if call[0] == "set_servo_angle")[1] == pytest.approx(virtual_start)
    assert any(call[0] == "set_servo_angle_j" for call in arm.calls)
    sim_index = arm.calls.index(("set_simulation_robot", True))
    virtual_move_index = next(i for i, call in enumerate(arm.calls) if call[0] == "set_servo_angle")
    disable_index = arm.calls.index(("set_simulation_robot", False))
    assert sim_index < virtual_move_index < disable_index


def test_sdk_sim_feedback_disables_simulation_after_replay_failure(monkeypatch):
    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", lambda _seconds: None)
    start = np.zeros(6, dtype=np.float64)
    segment = Segment(
        kind="movej",
        duration=0.02,
        v_max=1.0,
        a_max=2.0,
        label="move",
        q_start=start,
        q_end=start,
        q_samples=start[None, :],
        samples_count=1,
    )
    arm = _FakeSdkSimArm(np.ones(6, dtype=np.float64))
    arm.set_servo_angle_j = lambda **_kwargs: 9

    with pytest.raises(RuntimeError, match="SDK simulation command failed with code 9"):
        _sdk_sim_feedback(
            arm,
            Program([segment], rate=50.0, robot_key="xarm6_1305"),
            load_runtime_config("xarm6"),
            start,
        )

    assert not arm.simulation_enabled
    assert ("set_simulation_robot", False) in arm.calls


G2_TCP_OFFSET = (0.0, 0.0, 173.5, 0.0, 0.0, 0.0)


def test_ensure_cartesian_program_start_compares_tcp_feedback():
    # Controller reports the TCP pose; the flange is at z=300 mm when TCP z=126.5 mm.
    arm = _FakeArm(np.zeros(6), xyz_mm=np.asarray([300.0, 0.0, 126.5]))
    transport = XArmTransport(
        arm,
        robot_key="xarm6_1305",
        serial_number="XI130506XXXXXX",
        tcp_offset=G2_TCP_OFFSET,
    )
    _ensure_cartesian_program_start(transport, np.asarray([0.30, 0.00, 0.30]), allow_preposition=False)
    assert not any(call[0] == "set_position" for call in arm.calls)


def _movel_program(start_q: np.ndarray, xyz_m: np.ndarray) -> Program:
    movej = Segment(
        kind="movej",
        duration=0.02,
        v_max=1.0,
        a_max=2.0,
        label="start",
        q_start=start_q,
        q_end=start_q,
        q_samples=start_q[None, :],
        samples_count=1,
    )
    movel = Segment(
        kind="movel",
        duration=0.02,
        v_max=0.1,
        a_max=1.0,
        label="line",
        pose_start=xyz_m,
        pose_end=xyz_m,
    )
    return Program([movej, movel], rate=50.0, robot_key="xarm6_1305")


@pytest.mark.parametrize("explicit_offset", [True, False])
def test_sdk_sim_feedback_converts_movel_targets_to_tcp(monkeypatch, explicit_offset):
    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", lambda _seconds: None)
    monkeypatch.setattr("ufactory.kinematics.tcp_offset.time.sleep", lambda _seconds: None)
    start = np.asarray([0.0, -0.5, 0.0, 0.0, 0.5, 0.0])
    xyz = np.asarray([0.30, 0.05, 0.25])
    program = _movel_program(start, xyz)
    arm = _FakeSdkSimArm(start, tcp_offset=G2_TCP_OFFSET)
    kwargs = {"tcp_offset": np.asarray(G2_TCP_OFFSET)} if explicit_offset else {}

    _sdk_sim_feedback(arm, program, load_runtime_config("xarm6"), start, **kwargs)

    cartesian = [call[1] for call in arm.calls if call[0] == "set_servo_cartesian"]
    assert cartesian
    for pose in cartesian:
        assert pose[:3] == pytest.approx([300.0, 50.0, 250.0 - 173.5])
        assert abs(pose[3]) == pytest.approx(np.pi)
    assert not arm.simulation_enabled


def test_validate_robot_identity_refuses_another_six_axis_model():
    config = load_runtime_config("xarm6")
    arm = SimpleNamespace(axis=6, device_type=9, error_code=0)  # Lite6 controller

    with pytest.raises(RuntimeError, match="controller reports lite6"):
        _validate_robot_identity(arm, config, "LI1006XXXXXXXX")


def test_validate_robot_identity_accepts_matching_model():
    config = load_runtime_config("lite6")
    arm = SimpleNamespace(axis=6, device_type=9, error_code=0)

    _validate_robot_identity(arm, config, "LI1006XXXXXXXX")


def test_ensure_cartesian_program_start_checks_orientation_error_too():
    arm = _FakeArm(np.zeros(6), xyz_mm=np.asarray([300.0, 0.0, 126.5]))
    arm.rpy_rad = np.asarray([np.pi, 0.25, 0.0], dtype=np.float64)
    transport = XArmTransport(
        arm,
        robot_key="xarm6_1305",
        serial_number="XI130506XXXXXX",
        tcp_offset=G2_TCP_OFFSET,
    )
    target = np.asarray([0.30, 0.00, 0.30])
    with pytest.raises(RuntimeError, match="--confirm-real"):
        _ensure_cartesian_program_start(transport, target, allow_preposition=False)
    assert not any(call[0] == "set_position" for call in arm.calls)

    _ensure_cartesian_program_start(transport, target, allow_preposition=True)
    assert any(call[0] == "set_position" for call in arm.calls)
    assert np.allclose(arm.rpy_rad, [np.pi, 0.0, 0.0])


def test_ensure_program_start_and_cartesian_reject_drift_after_preposition():
    measured_q = np.zeros(6, dtype=np.float64)
    drifted_q = measured_q + 0.05
    arm_j = _FakeArm(drifted_q)
    transport_j = XArmTransport(arm_j, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    with pytest.raises(RuntimeError, match="arm drifted .* after preposition trajectory check"):
        _ensure_program_start(
            transport_j,
            measured_q,
            allow_preposition=True,
            expected_current_q=measured_q,
            max_drift_rad=0.01,
        )
    assert not any(call[0] == "set_servo_angle" for call in arm_j.calls)

    arm_c = _FakeArm(drifted_q, xyz_mm=np.asarray([100.0, 0.0, 100.0]))
    transport_c = XArmTransport(arm_c, robot_key="xarm6_1305", serial_number="XI130506XXXXXX")
    with pytest.raises(RuntimeError, match="arm drifted .* after preposition trajectory check"):
        _ensure_cartesian_program_start(
            transport_c,
            np.asarray([0.30, 0.00, 0.30]),
            allow_preposition=True,
            expected_current_q=measured_q,
            max_drift_rad=0.01,
        )
    assert not any(call[0] == "set_position" for call in arm_c.calls)


def test_plan_preposition_program_servo_j_and_cartesian():
    from ufactory.kinematics.orientation import GRIPPER_DOWN_QUAT_XYZW

    cfg = load_runtime_config("xarm6")
    q_home = np.asarray([0.0, -0.5, 0.0, 0.0, 0.5, 0.0], dtype=np.float64)
    dummy_prog = Program([], rate=50.0, robot_key=cfg.robot.key)
    home_xyz = np.asarray([0.30, 0.00, 0.30], dtype=np.float64)

    # servo_j within tolerance
    t_at_home = XArmTransport(_FakeArm(q_home + 0.005), robot_key=cfg.robot.key, serial_number="XI130506XXXXXX")
    plan_ok = _plan_preposition_program(
        t_at_home,
        config=cfg,
        kinematics=None,
        main_program=dummy_prog,
        executor="servo_j",
        q_home=q_home,
        home_xyz_m=home_xyz,
    )
    assert plan_ok.required is False
    assert plan_ok.program is None
    np.testing.assert_allclose(plan_ok.target_q, q_home)

    # servo_j missing q_home
    with pytest.raises(RuntimeError, match="requires q_home"):
        _plan_preposition_program(
            t_at_home,
            config=cfg,
            kinematics=None,
            main_program=dummy_prog,
            executor="servo_j",
            q_home=None,
            home_xyz_m=home_xyz,
        )

    # servo_j far from q_home
    q_far = q_home + np.asarray([0.2, -0.1, 0.05, 0.0, 0.0, 0.0], dtype=np.float64)
    t_far = XArmTransport(_FakeArm(q_far), robot_key=cfg.robot.key, serial_number="XI130506XXXXXX")
    plan_j = _plan_preposition_program(
        t_far,
        config=cfg,
        kinematics=None,
        main_program=dummy_prog,
        executor="servo_j",
        q_home=q_home,
        home_xyz_m=home_xyz,
    )
    assert plan_j.required is True
    assert plan_j.program is not None
    assert [seg.label for seg in plan_j.program.segments] == ["preposition"]
    np.testing.assert_allclose(plan_j.program.segments[0].q_start, q_far)
    np.testing.assert_allclose(plan_j.program.segments[0].q_end, q_home)

    # servo_cartesian already at home
    arm_cart_home = _FakeArm(q_home, xyz_mm=home_xyz * 1000.0)
    t_cart_home = XArmTransport(arm_cart_home, robot_key=cfg.robot.key, serial_number="XI130506XXXXXX")
    plan_c_ok = _plan_preposition_program(
        t_cart_home,
        config=cfg,
        kinematics=SimpleNamespace(forward=lambda _q: np.asarray([*home_xyz, *GRIPPER_DOWN_QUAT_XYZW])),
        main_program=dummy_prog,
        executor="servo_cartesian",
        q_home=q_home,
        home_xyz_m=home_xyz,
    )
    assert plan_c_ok.required is False
    assert plan_c_ok.program is None

    # servo_cartesian far in xyz and tilted orientation
    angle = 0.4
    tilted_quat = np.asarray([np.cos(angle / 2), np.sin(angle / 2), 0.0, 0.0], dtype=np.float64)
    arm_cart_far = _FakeArm(q_far, xyz_mm=np.asarray([100.0, 50.0, 120.0]))
    t_cart_far = XArmTransport(arm_cart_far, robot_key=cfg.robot.key, serial_number="XI130506XXXXXX")
    plan_c = _plan_preposition_program(
        t_cart_far,
        config=cfg,
        kinematics=SimpleNamespace(forward=lambda _q: np.asarray([0.10, 0.05, 0.12, *tilted_quat])),
        main_program=dummy_prog,
        executor="servo_cartesian",
        q_home=q_home,
        home_xyz_m=home_xyz,
    )
    assert plan_c.required is True
    assert plan_c.program is not None
    assert [seg.label for seg in plan_c.program.segments] == ["preposition_seed", "preposition"]
    poses = plan_c.program.segments[1].pose_samples
    assert poses is not None and poses.ndim == 2 and poses.shape[1] == 7
    np.testing.assert_allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1.0, atol=1e-9)
    for idx in range(1, len(poses)):
        assert float(np.dot(poses[idx, 3:7], poses[idx - 1, 3:7])) >= 0.0
    np.testing.assert_allclose(poses[-1, :3], home_xyz, atol=1e-9)
    dot_end = abs(float(np.dot(poses[-1, 3:7], np.asarray(GRIPPER_DOWN_QUAT_XYZW))))
    assert dot_end == pytest.approx(1.0, abs=1e-9)


def test_prepare_real_gripper_sender_stops_transport_on_failure_and_tracks_drive(monkeypatch):
    gripper_cfg = SimpleNamespace(open_drive=0.8)
    stops: list[str] = []
    sent: list[float] = []

    class _Transport:
        def __init__(self, *, fail_stop: bool = False):
            self.fail_stop = fail_stop

        def stop(self) -> int:
            stops.append("stop")
            if self.fail_stop:
                raise OSError("stop failed")
            return 0

    def _adapter(*, prepare_result: int | Exception = 0):
        def _prepare(_arm):
            if isinstance(prepare_result, Exception):
                raise prepare_result
            return prepare_result

        return SimpleNamespace(
            capabilities=SimpleNamespace(real_command=True),
            prepare_real=_prepare,
            gap_to_drive=lambda gap: float(gap) * 10.0,
            send_real_gap=lambda _arm, gap: sent.append(float(gap)) or 0,
        )

    # Non-zero return stops transport and raises RuntimeError
    monkeypatch.setattr(
        "ufactory.manipulation.commands.create_gripper_adapter", lambda *_a, **_kw: _adapter(prepare_result=7)
    )
    with pytest.raises(RuntimeError, match="controller stopped"):
        _prepare_real_gripper_sender(object(), _Transport(), gripper_cfg)
    assert stops == ["stop"]

    # Exception during prepare_real stops transport (even if stop raises) and preserves original exception
    stops.clear()
    monkeypatch.setattr(
        "ufactory.manipulation.commands.create_gripper_adapter",
        lambda *_a, **_kw: _adapter(prepare_result=TimeoutError("gripper timeout")),
    )
    with pytest.raises(TimeoutError, match="gripper timeout"):
        _prepare_real_gripper_sender(object(), _Transport(fail_stop=True), gripper_cfg)
    assert stops == ["stop"]

    # Successful prepare returns drive tracker and sender callback
    monkeypatch.setattr(
        "ufactory.manipulation.commands.create_gripper_adapter", lambda *_a, **_kw: _adapter(prepare_result=0)
    )
    drive, sender = _prepare_real_gripper_sender(object(), _Transport(), gripper_cfg)
    assert drive == [0.8]
    assert sender is not None
    assert sender(0.03) == 0
    assert drive == [pytest.approx(0.3)]
    assert sent == [pytest.approx(0.03)]


def test_sdk_sim_feedback_restores_approx_motion_and_reports_cleanup_failures(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr("ufactory.manipulation.commands.time.monotonic", lambda: clock[0])

    def _fake_sleep(_s: float) -> None:
        clock[0] += 0.5

    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", _fake_sleep)
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", _fake_sleep)

    start = np.zeros(6, dtype=np.float64)
    segment = Segment(
        kind="movej",
        duration=0.02,
        v_max=1.0,
        a_max=2.0,
        label="move",
        q_start=start,
        q_end=start,
        q_samples=start[None, :],
        samples_count=1,
    )
    prog = Program([segment], rate=50.0, robot_key="xarm6_1305")
    cfg = load_runtime_config("xarm6")

    # 1. Missing get/set_allow_approx_motion with allow_approx_motion=True fails closed
    with pytest.raises(RuntimeError, match="allow_approx_motion"):
        _sdk_sim_feedback(_FakeSdkSimArm(start), prog, cfg, start, allow_approx_motion=True)

    # 2. Restores original allow_approx_motion=False in finally
    class _ApproxSdkSimArm(_FakeSdkSimArm):
        def __init__(self, q):
            super().__init__(q)
            self.approx = False

        def get_allow_approx_motion(self):
            return 0, int(self.approx)

        def set_allow_approx_motion(self, on_off):
            self.approx = bool(on_off)
            self.calls.append(("set_allow_approx_motion", self.approx))
            return 0

    approx_arm = _ApproxSdkSimArm(start)
    _sdk_sim_feedback(approx_arm, prog, cfg, start, allow_approx_motion=True)
    assert ("set_allow_approx_motion", True) in approx_arm.calls
    assert ("set_allow_approx_motion", False) in approx_arm.calls
    assert approx_arm.approx is False

    # 2b. Restores original allow_approx_motion=False when replay fails
    approx_arm_fail = _ApproxSdkSimArm(start)
    approx_arm_fail.set_servo_angle_j = lambda **_kwargs: 9
    with pytest.raises(RuntimeError, match="code 9"):
        _sdk_sim_feedback(approx_arm_fail, prog, cfg, start, allow_approx_motion=True)
    assert approx_arm_fail.approx is False
    assert not approx_arm_fail.simulation_enabled

    # 3. Cleanup failures aggregate pause failure, disable failure, and stuck simulation flag
    class _BrokenCleanupArm(_FakeSdkSimArm):
        def set_state(self, state):
            if int(state) == 3:
                return 11
            return super().set_state(state)

        def set_simulation_robot(self, enabled):
            if not enabled:
                return 12
            return super().set_simulation_robot(enabled)

    broken_arm = _BrokenCleanupArm(start)
    with pytest.raises(RuntimeError, match="SDK simulation cleanup failed") as exc_info:
        _sdk_sim_feedback(broken_arm, prog, cfg, start)
    msg = str(exc_info.value)
    assert "pause failed with code 11" in msg
    assert "disable mode failed with code 12" in msg
    assert "simulation mode is active" in msg


@pytest.mark.parametrize(
    (
        "joint_speed",
        "joint_acc",
        "expected_j_speed",
        "expected_j_acc",
        "cart_speed",
        "cart_acc",
        "expected_c_speed",
        "expected_c_acc",
    ),
    [
        (0.10, 0.40, 0.10, 0.40, 0.04, 0.20, 40.0, 200.0),
        (0.35, 2.00, 0.35, 2.00, 0.10, 0.50, 100.0, 500.0),
        (1.20, 6.00, 0.35, 2.00, 0.25, 1.50, 100.0, 500.0),
    ],
)
def test_preposition_plan_propagates_effective_limits_to_preposition(
    joint_speed: float,
    joint_acc: float,
    expected_j_speed: float,
    expected_j_acc: float,
    cart_speed: float,
    cart_acc: float,
    expected_c_speed: float,
    expected_c_acc: float,
) -> None:
    from ufactory.kinematics.orientation import GRIPPER_DOWN_QUAT_XYZW

    cfg = load_runtime_config(
        "xarm6",
        overrides={
            "motion.joint_speed_rad_s": joint_speed,
            "motion.joint_acceleration_rad_s2": joint_acc,
            "motion.cartesian_speed_m_s": cart_speed,
            "motion.cartesian_acceleration_m_s2": cart_acc,
        },
    )
    dummy_prog = Program([], rate=50.0, robot_key=cfg.robot.key)
    q_start = np.zeros(6, dtype=np.float64)
    q_goal = np.full(6, 0.08, dtype=np.float64)
    home_xyz = np.asarray([0.32, 0.0, 0.30], dtype=np.float64)

    arm_j = _FakeArm(q_start)
    transport_j = XArmTransport(arm_j, robot_key=cfg.robot.key, serial_number="XI130506XXXXXX")
    plan_j = _plan_preposition_program(
        transport_j,
        config=cfg,
        kinematics=None,
        main_program=dummy_prog,
        executor="servo_j",
        q_home=q_goal,
        home_xyz_m=home_xyz,
    )
    assert plan_j.required is True
    assert plan_j.program is not None
    assert plan_j.joint_speed_rad_s == pytest.approx(expected_j_speed)
    assert plan_j.joint_mvacc_rad_s2 == pytest.approx(expected_j_acc)
    assert plan_j.program.segments[0].v_max == pytest.approx(expected_j_speed)
    assert plan_j.program.segments[0].a_max == pytest.approx(expected_j_acc)
    _ensure_program_start(transport_j, q_goal, allow_preposition=True, preposition_plan=plan_j)
    servo_call = next(call for call in arm_j.calls if call[0] == "set_servo_angle")
    assert servo_call[2] == pytest.approx(expected_j_speed)
    assert servo_call[3] == pytest.approx(expected_j_acc)

    arm_c = _FakeArm(q_start, xyz_mm=np.asarray([200.0, 0.0, 200.0]))
    transport_c = XArmTransport(arm_c, robot_key=cfg.robot.key, serial_number="XI130506XXXXXX")
    kin = SimpleNamespace(forward=lambda _q: np.asarray([0.20, 0.0, 0.20, *GRIPPER_DOWN_QUAT_XYZW]))
    plan_c = _plan_preposition_program(
        transport_c,
        config=cfg,
        kinematics=kin,
        main_program=dummy_prog,
        executor="servo_cartesian",
        q_home=q_goal,
        home_xyz_m=home_xyz,
    )
    assert plan_c.required is True
    assert plan_c.program is not None
    assert plan_c.cartesian_speed_mm_s == pytest.approx(expected_c_speed)
    assert plan_c.cartesian_mvacc_mm_s2 == pytest.approx(expected_c_acc)
    assert plan_c.program.segments[-1].v_max * 1000.0 == pytest.approx(expected_c_speed)
    assert plan_c.program.segments[-1].a_max * 1000.0 == pytest.approx(expected_c_acc)
    _ensure_cartesian_program_start(transport_c, home_xyz, allow_preposition=True, preposition_plan=plan_c)
    pos_call = next(call for call in arm_c.calls if call[0] == "set_position")
    assert pos_call[2] == pytest.approx(expected_c_speed)
    assert pos_call[3] == pytest.approx(expected_c_acc)


def test_cartesian_7col_pose_matches_across_transport_and_sdk_sim(monkeypatch) -> None:
    from ufactory.kinematics.orientation import matrix_to_rpy, quat_xyzw_to_rotation
    from ufactory.kinematics.tcp_offset import flange_target_to_tcp_pose

    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", lambda _s: None)
    cfg = load_runtime_config("xarm6")
    tcp_offset = np.asarray([0.0, 0.0, 173.5, 0.0, 0.0, 0.0], dtype=np.float64)
    # 90 deg yaw about gripper-down orientation as [x, y, z, w]
    rot_q = np.asarray([0.70710678, 0.70710678, 0.0, 0.0], dtype=np.float64)
    pose7 = np.asarray([0.31, -0.04, 0.28, *rot_q], dtype=np.float64)

    expected_tcp = flange_target_to_tcp_pose(pose7, tcp_offset)
    rpy_from_q = matrix_to_rpy(quat_xyzw_to_rotation(rot_q))
    pose6 = np.asarray([0.31, -0.04, 0.28, *rpy_from_q], dtype=np.float64)
    np.testing.assert_allclose(expected_tcp, flange_target_to_tcp_pose(pose6, tcp_offset), atol=1e-9)

    # 1. XArmTransport.send_cartesian_target accepts 7-column xyz+xyzw and sends identical pose
    sent_transport: list[list[float]] = []
    arm = _FakeArm(np.zeros(6, dtype=np.float64))
    arm.set_servo_cartesian = lambda *, mvpose, **_kw: sent_transport.append(list(mvpose)) or 0
    transport = XArmTransport(arm, robot_key=cfg.robot.key, serial_number="XI130506XXXXXX", tcp_offset=tcp_offset)
    assert transport.send_cartesian_target(pose7) == 0
    np.testing.assert_allclose(sent_transport[0], expected_tcp, atol=1e-9)

    with pytest.raises(ValueError, match="3 \\(xyz\\), 6 \\(xyz\\+rpy\\), or 7"):
        transport.send_cartesian_target(np.zeros(5, dtype=np.float64))
    with pytest.raises(ValueError, match="non-zero norm"):
        transport.send_cartesian_target(np.asarray([0.3, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0], dtype=np.float64))

    # 2. sdk_sim_feedback converts 7-column MoveL samples identically
    sent_sdk_sim: list[list[float]] = []

    class _CartSdkArm:
        def __init__(self) -> None:
            self.q = np.zeros(6, dtype=np.float64)
            self.is_simulation_robot = False
            self.mode = 0
            self.state = 2
            self.error_code = 0
            self.warn_code = 0

        def motion_enable(self, enable: bool = True) -> int:
            del enable
            return 0

        def set_simulation_robot(self, on_off: bool) -> int:
            self.is_simulation_robot = bool(on_off)
            return 0

        def set_mode(self, mode: int) -> int:
            self.mode = int(mode)
            return 0

        def set_state(self, state: int) -> int:
            self.state = int(state)
            return 0

        def get_state(self) -> tuple[int, int]:
            return 0, 2

        def set_servo_angle(self, *, angle, **_kw) -> int:
            self.q = np.asarray(angle, dtype=np.float64)
            return 0

        def get_servo_angle(self, is_radian: bool = True) -> tuple[int, list[float]]:
            del is_radian
            return 0, self.q.tolist()

        def set_servo_cartesian(self, *, mvpose, **_kw) -> int:
            sent_sdk_sim.append(list(mvpose))
            return 0

    prog = Program(
        [
            Segment(
                kind="movel",
                duration=0.02,
                v_max=0.1,
                a_max=0.2,
                label="tilt",
                pose_start=pose7[:3],
                pose_end=pose7[:3],
                pose_samples=pose7[None, :],
                samples_count=1,
            )
        ],
        rate=50.0,
        robot_key=cfg.robot.key,
    )
    _sdk_sim_feedback(_CartSdkArm(), prog, cfg, np.zeros(6, dtype=np.float64), tcp_offset=tcp_offset)
    assert len(sent_sdk_sim) == 1
    np.testing.assert_allclose(sent_sdk_sim[0], expected_tcp, atol=1e-9)

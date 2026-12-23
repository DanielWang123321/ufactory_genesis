"""Unit tests for ufactory.hardware.xarm (mocked XArmAPI).

The helpers only use the xArm Python SDK shared by every UFACTORY arm, so the motion
cases are model-agnostic; per-model behaviour is limited to controller identification.
"""

from __future__ import annotations

import pytest

from ufactory.hardware.xarm import (
    MODE_POSITION,
    MODE_SERVO,
    READY_SETTLE_S,
    REPORT_STATE_DECEL_STOP,
    REPORT_STATE_IN_MOTION,
    REPORT_STATE_PAUSED,
    REPORT_STATE_SLEEPING,
    REPORT_STATE_STOPPING,
    STATE_MOTION,
    are_motors_enabled,
    assert_motion_ready,
    controller_robot_name,
    prepare_arm_for_motion,
    prime_servo_angle_j,
    verify_controller_robot,
)
from ufactory.robots.registry import get_robot_profile

# (axis, device_type) read from the five supported controllers (firmware v2.8.x).
CONTROLLER_IDENTITIES = {
    "xarm5_1305": (5, 5),
    "xarm6_1305": (6, 6),
    "xarm7_1305": (7, 7),
    "lite6": (6, 9),
    "uf850": (6, 12),
}


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)


def test_prepare_arm_for_motion_happy_path_waits_fixed_settle_and_queries_get_state_once(monkeypatch, make_arm):
    slept: list[float] = []
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda s: slept.append(float(s)))
    arm = make_arm(state=REPORT_STATE_SLEEPING)

    prepare_arm_for_motion(arm, mode=MODE_POSITION)

    arm.clean_warn.assert_not_called()
    arm.clean_error.assert_not_called()
    arm.motion_enable.assert_called_once_with(enable=True)
    arm.set_mode.assert_called_once_with(MODE_POSITION)
    arm.set_state.assert_called_once_with(STATE_MOTION)
    assert slept == [READY_SETTLE_S]
    arm.get_state.assert_called_once_with()


@pytest.mark.parametrize("initial_state", [REPORT_STATE_STOPPING, REPORT_STATE_DECEL_STOP, REPORT_STATE_PAUSED])
def test_prepare_arm_for_motion_transitions_from_initial_stop_states_when_error_free(make_arm, initial_state):
    arm = make_arm(state=initial_state)

    def _enter_ready(req_state: int) -> int:
        if req_state == STATE_MOTION:
            arm.state = REPORT_STATE_SLEEPING
            arm.get_state.return_value = (0, REPORT_STATE_SLEEPING)
        return 0

    arm.set_state.side_effect = _enter_ready
    prepare_arm_for_motion(arm, mode=MODE_SERVO)

    arm.clean_error.assert_not_called()
    arm.set_mode.assert_called_once_with(MODE_SERVO)
    arm.set_state.assert_called_once_with(STATE_MOTION)


def test_prepare_arm_for_motion_skips_motion_enable_when_all_joints_already_enabled(make_arm):
    arm = make_arm(state=REPORT_STATE_STOPPING, axis=6)
    arm.motor_enable_states = [1, 1, 1, 1, 1, 1, 0, 0]
    arm.motor_brake_states = [1, 1, 1, 1, 1, 1, 0, 0]
    arm.get_state.return_value = (0, REPORT_STATE_SLEEPING)

    assert are_motors_enabled(arm) is True
    prepare_arm_for_motion(arm, mode=MODE_POSITION)

    arm.motion_enable.assert_not_called()
    arm.set_mode.assert_called_once_with(MODE_POSITION)
    arm.set_state.assert_called_once_with(STATE_MOTION)


@pytest.mark.parametrize(
    ("enable", "brake"),
    [
        ([1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0, 0]),
        ([1, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0, 0, 0]),
        ([-1] * 8, [-1] * 8),
    ],
)
def test_prepare_arm_for_motion_enables_when_any_joint_or_brake_not_enabled(make_arm, enable, brake):
    arm = make_arm(state=REPORT_STATE_SLEEPING, axis=6)
    arm.motor_enable_states = enable
    arm.motor_brake_states = brake

    assert are_motors_enabled(arm) is False
    prepare_arm_for_motion(arm, mode=MODE_POSITION)
    arm.motion_enable.assert_called_once_with(enable=True)


def test_prepare_arm_for_motion_rejects_error_without_cleaning(make_arm):
    arm = make_arm(state=REPORT_STATE_STOPPING, error_code=2)

    with pytest.raises(RuntimeError, match="active error"):
        prepare_arm_for_motion(arm)
    arm.motion_enable.assert_not_called()
    arm.clean_error.assert_not_called()


@pytest.mark.parametrize("stuck_state", [0, REPORT_STATE_PAUSED, REPORT_STATE_STOPPING, REPORT_STATE_DECEL_STOP])
def test_prepare_arm_for_motion_fails_when_get_state_is_not_stationary_ready(make_arm, stuck_state):
    arm = make_arm(state=stuck_state)
    arm.get_state.return_value = (0, stuck_state)

    with pytest.raises(RuntimeError, match="did not enter ready state 2"):
        prepare_arm_for_motion(arm)
    arm.clean_error.assert_not_called()


def test_prepare_arm_for_motion_stops_on_set_mode_failure(make_arm):
    arm = make_arm(state=REPORT_STATE_SLEEPING)
    arm.set_mode.return_value = 1
    with pytest.raises(RuntimeError, match="without automatic recovery"):
        prepare_arm_for_motion(arm)
    assert arm.set_mode.call_count == 1
    arm.set_state.assert_called_once_with(REPORT_STATE_STOPPING)


@pytest.mark.parametrize("bad_state", [0, REPORT_STATE_PAUSED, REPORT_STATE_STOPPING, REPORT_STATE_DECEL_STOP])
def test_assert_motion_ready_rejects_non_ready_states(make_arm, bad_state):
    arm = make_arm(state=bad_state)
    with pytest.raises(RuntimeError, match="not ready"):
        assert_motion_ready(arm)


@pytest.mark.parametrize("ready_state", [REPORT_STATE_IN_MOTION, REPORT_STATE_SLEEPING])
def test_assert_motion_ready_accepts_motion_and_sleeping(make_arm, ready_state):
    assert_motion_ready(make_arm(state=ready_state))


def test_assert_motion_ready_rejects_error(make_arm):
    arm = make_arm(state=REPORT_STATE_SLEEPING, error_code=5)
    with pytest.raises(RuntimeError, match="active error"):
        assert_motion_ready(arm)


def test_prime_servo_angle_j_retries_until_accepted(make_arm):
    arm = make_arm(mode=MODE_SERVO)
    arm.set_servo_angle_j.side_effect = [9, 9, 0]

    prime_servo_angle_j(arm, [0.1] * 6, speed=0.0, mvacc=0.0, retries=5, retry_s=0.0)

    assert arm.set_servo_angle_j.call_count == 3
    assert arm.set_servo_angle_j.call_args.kwargs == {
        "angles": [0.1] * 6,
        "speed": 0.0,
        "mvacc": 0.0,
        "mvtime": 0,
        "is_radian": True,
    }


def test_prime_servo_angle_j_raises_after_retries(make_arm):
    arm = make_arm(mode=MODE_SERVO)
    arm.set_servo_angle_j.return_value = 9

    with pytest.raises(RuntimeError, match="after 3 attempts, last code=9"):
        prime_servo_angle_j(arm, [0.0] * 6, speed=0.0, mvacc=0.0, retries=3, retry_s=0.0)
    assert arm.set_servo_angle_j.call_count == 3


@pytest.mark.parametrize("robot_key", sorted(CONTROLLER_IDENTITIES))
def test_verify_controller_robot_accepts_matching_model(make_arm, robot_key):
    axis, device_type = CONTROLLER_IDENTITIES[robot_key]
    arm = make_arm(axis=axis, device_type=device_type)
    expected = get_robot_profile(robot_key).robot_name

    assert controller_robot_name(arm) == expected
    assert verify_controller_robot(arm, robot_key) == expected


@pytest.mark.parametrize(
    ("robot_key", "connected"),
    [("xarm6_1305", "lite6"), ("xarm6_1305", "uf850"), ("lite6", "xarm6_1305"), ("uf850", "lite6")],
)
def test_verify_controller_robot_refuses_another_six_axis_model(make_arm, robot_key, connected):
    axis, device_type = CONTROLLER_IDENTITIES[connected]
    arm = make_arm(axis=axis, device_type=device_type)

    with pytest.raises(RuntimeError, match=f"controller reports {get_robot_profile(connected).robot_name} "):
        verify_controller_robot(arm, robot_key)


def test_verify_controller_robot_refuses_axis_mismatch_without_device_type(make_arm):
    arm = make_arm(axis=5)

    with pytest.raises(RuntimeError, match="controller reports 5 axes"):
        verify_controller_robot(arm, "xarm6_1305")


@pytest.mark.parametrize(("axis", "device_type"), [(None, None), (6, 99)])
def test_verify_controller_robot_trusts_declared_model_when_unidentified(make_arm, capsys, axis, device_type):
    arm = make_arm(axis=axis, device_type=device_type)

    assert controller_robot_name(arm) is None
    assert verify_controller_robot(arm, "xarm6_1305") is None
    assert "trusting the declared robot xarm6" in capsys.readouterr().out


def test_prepare_arm_for_motion_stops_when_get_state_raises_timeout(make_arm):
    from unittest.mock import call

    arm = make_arm(state=REPORT_STATE_SLEEPING)
    arm.get_state.side_effect = TimeoutError("get_state timed out")

    with pytest.raises(TimeoutError, match="get_state timed out"):
        prepare_arm_for_motion(arm, mode=MODE_SERVO)

    assert arm.set_state.call_args_list == [call(STATE_MOTION), call(REPORT_STATE_STOPPING)]


def test_disable_modbus_baud_autocheck_sets_wrapper_and_inner():
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from ufactory.hardware.xarm import disable_modbus_baud_autocheck

    inner = SimpleNamespace(_baud_checkset=True)
    arm = SimpleNamespace(set_baud_checkset_enable=MagicMock(), _arm=inner)
    disable_modbus_baud_autocheck(arm)
    arm.set_baud_checkset_enable.assert_called_once_with(False)
    assert inner._baud_checkset is False

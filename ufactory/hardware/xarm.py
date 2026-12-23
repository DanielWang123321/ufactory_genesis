"""xArm Python SDK helpers shared by every UFACTORY arm (xArm5/6/7, Lite6, UF850).

Motion preparation (state / mode per API docs) and controller model identification.
"""

from __future__ import annotations

import numbers
import time
from typing import Any

from ufactory.robots.registry import get_robot_profile, robot_name_for_controller

# set_mode values
MODE_POSITION = 0  # set_servo_angle, set_position
MODE_SERVO = 1  # set_servo_angle_j, set_servo_cartesian

# set_state parameter values
STATE_MOTION = 0

# get_state() / arm.state reported values (xArm protocol, distinct from set_state params:
# set_state(0)->motion, set_state(3)->3, set_state(4)->4, set_state(6)->5)
REPORT_STATE_IN_MOTION = 1
REPORT_STATE_SLEEPING = 2  # stationary ready state after set_state(0)
REPORT_STATE_PAUSED = 3
REPORT_STATE_STOPPING = 4  # high-deceleration emergency/fast stop
REPORT_STATE_DECEL_STOP = 5  # smooth deceleration / mode-or-parameter-reset stop
REPORT_READY_STATES = (REPORT_STATE_IN_MOTION, REPORT_STATE_SLEEPING)

# Fixed post-set_state(0) settle time: covers firmware transition (<18 ms) and port-30002 report refresh (~150 ms).
READY_SETTLE_S = 0.5
SERVO_PRIME_RETRIES = 10
SERVO_PRIME_RETRY_S = 0.02
SERVO_CMD_RETRY_S = 0.01
# xArm UxbusState.STATE_NOT_READY (controller not ready for move_servoj)
STATE_NOT_READY_SDK = 9


def format_arm_status(arm: Any) -> str:
    """Human-readable arm status for error messages."""
    parts = [
        f"state={arm.state}",
        f"mode={arm.mode}",
        f"error_code={arm.error_code}",
        f"warn_code={arm.warn_code}",
    ]
    code, reported = arm.get_state()
    if code == 0:
        parts.append(f"get_state()={reported}")
    return ", ".join(parts)


def _reported_int(arm: Any, name: str) -> int | None:
    """Positive integer SDK attribute (``axis`` / ``device_type``), else ``None``."""
    value = getattr(arm, name, None)
    if isinstance(value, numbers.Integral) and not isinstance(value, bool) and int(value) > 0:
        return int(value)
    return None


def controller_robot_name(arm: Any) -> str | None:
    """Robot name the controller reports (``axis`` + ``device_type``); ``None`` if unreadable or unknown."""
    axis = _reported_int(arm, "axis")
    device_type = _reported_int(arm, "device_type")
    if axis is None or device_type is None:
        return None
    return robot_name_for_controller(axis, device_type)


def verify_controller_robot(arm: Any, robot_key: str) -> str | None:
    """Refuse a controller that reports a different robot model than ``robot_key``.

    Returns the verified robot name. When the controller model cannot be read or is not a
    known model, prints a warning and returns ``None``: the caller's declared robot is trusted.
    Raises ``RuntimeError`` on a definite mismatch; call it before any controller command.
    """
    profile = get_robot_profile(robot_key)
    axis = _reported_int(arm, "axis")
    device_type = _reported_int(arm, "device_type")
    if axis is not None and axis != profile.dof:
        raise RuntimeError(
            f"controller reports {axis} axes (device_type={device_type}) but robot {profile.robot_name} "
            f"has {profile.dof}; refusing to continue"
        )
    detected = controller_robot_name(arm)
    if detected is None:
        print(
            f"[WARN] cannot identify the controller model (axis={axis}, device_type={device_type}); "
            f"trusting the declared robot {profile.robot_name}"
        )
        return None
    if detected != profile.robot_name:
        raise RuntimeError(
            f"controller reports {detected} (axis={axis}, device_type={device_type}) "
            f"but the requested robot is {profile.robot_name}; refusing to continue"
        )
    return detected


def assert_no_controller_error(arm: Any) -> None:
    """Refuse an arm with an active controller error without clearing faults."""
    if int(getattr(arm, "error_code", 0) or 0) != 0:
        raise RuntimeError(
            f"Arm has active error ({format_arm_status(arm)}). Inspect and recover manually in UFACTORY Studio."
        )


def disable_modbus_baud_autocheck(arm: Any) -> None:
    """Disable xArm SDK automatic RS485 baud switching so reads never write registers or clear errors."""
    setter = getattr(arm, "set_baud_checkset_enable", None)
    if callable(setter):
        setter(False)
    inner = getattr(arm, "_arm", None)
    if inner is not None:
        inner_setter = getattr(inner, "set_baud_checkset_enable", None)
        if callable(inner_setter):
            inner_setter(False)
        elif hasattr(inner, "_baud_checkset"):
            inner._baud_checkset = False


def assert_motion_ready(arm: Any) -> None:
    """Runtime / post-enable check: no active error and reported state in (1, 2)."""
    assert_no_controller_error(arm)
    if int(getattr(arm, "state", -1)) not in REPORT_READY_STATES:
        raise RuntimeError(
            f"Arm not ready for motion ({format_arm_status(arm)}). "
            "Inspect the controller state and recover manually in UFACTORY Studio."
        )


def are_motors_enabled(arm: Any, *, dof: int | None = None) -> bool:
    """True when all ``dof`` joint motors are enabled and their brakes are released."""
    count = dof if dof is not None else _reported_int(arm, "axis")
    if count is None or count <= 0:
        return False
    enable = getattr(arm, "motor_enable_states", None)
    brake = getattr(arm, "motor_brake_states", None)
    if not isinstance(enable, (list, tuple)) or not isinstance(brake, (list, tuple)):
        return False
    if len(enable) < count or len(brake) < count:
        return False
    return all(
        isinstance(e, numbers.Integral) and isinstance(b, numbers.Integral) and int(e) == 1 and int(b) == 1
        for e, b in zip(enable[:count], brake[:count], strict=True)
    )


def verify_stationary_ready(arm: Any, *, settle_s: float = READY_SETTLE_S) -> None:
    """Wait a fixed ``settle_s`` (0.5 s) after ``set_state(0)`` and verify ``get_state() == (0, 2)`` once."""
    if settle_s > 0.0:
        time.sleep(settle_s)
    assert_no_controller_error(arm)
    code, reported = arm.get_state()
    if int(code) != 0 or int(reported) != REPORT_STATE_SLEEPING:
        raise RuntimeError(
            f"controller did not enter ready state {REPORT_STATE_SLEEPING} after set_state(0) "
            f"(get_state()=({code}, {reported}), {format_arm_status(arm)}); "
            "inspect it manually in UFACTORY Studio"
        )


def prepare_arm_for_motion(
    arm: Any,
    *,
    mode: int = MODE_POSITION,
    dof: int | None = None,
    settle_s: float = READY_SETTLE_S,
) -> None:
    """Prepare a fault-free arm for motion without clearing faults or rejecting initial stop states.

    1. Confirm ``error_code == 0`` (never calls ``clean_error`` / ``clean_warn``).
    2. Call ``motion_enable(enable=True)`` only when joint motors/brakes are not already all enabled.
    3. Execute ``set_mode(mode)`` and ``set_state(0)``.
    4. Wait a fixed ``0.5 s`` and verify ``get_state() == (0, 2)`` in a single query.
    """
    assert_no_controller_error(arm)
    operations: list[tuple[str, Any]] = []
    if not are_motors_enabled(arm, dof=dof):
        operations.append(("motion_enable", lambda: arm.motion_enable(enable=True)))
    operations.extend(
        (
            (f"set_mode({mode})", lambda: arm.set_mode(mode)),
            ("set_state(0)", lambda: arm.set_state(STATE_MOTION)),
        )
    )
    stopped = False
    try:
        for label, operation in operations:
            code = int(operation())
            if code != 0:
                stopped = True
                arm.set_state(REPORT_STATE_STOPPING)
                raise RuntimeError(f"{label} returned {code}; controller stopped without automatic recovery")
        verify_stationary_ready(arm, settle_s=settle_s)
    except Exception:
        if not stopped:
            try:
                arm.set_state(REPORT_STATE_STOPPING)
            except Exception:
                pass
        raise


def prime_servo_angle_j(
    arm: Any,
    angles: list[float],
    *,
    speed: float,
    mvacc: float,
    retries: int = SERVO_PRIME_RETRIES,
    retry_s: float = SERVO_PRIME_RETRY_S,
) -> None:
    """Send initial ``set_servo_angle_j`` until controller accepts servoj stream.

    The SDK ``speed``/``mvacc`` fields are reserved for this servo-refresh API;
    host-side target deltas are the real velocity/acceleration limit.
    """
    last_code = -1
    for _ in range(retries):
        last_code = arm.set_servo_angle_j(
            angles=angles,
            speed=speed,
            mvacc=mvacc,
            mvtime=0,
            is_radian=True,
        )
        if last_code == 0:
            return
        time.sleep(retry_s)
    raise RuntimeError(
        f"prime set_servo_angle_j failed after {retries} attempts, last code={last_code} ({format_arm_status(arm)})"
    )

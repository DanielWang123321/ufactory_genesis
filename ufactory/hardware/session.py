"""Real xArm connection helpers for static torque verification.

Unit policy (real-robot motion):
  - joint angles q: rad
  - joint speed: rad/s
  - joint acceleration (mvacc, if used): rad/s^2
Aligns with XArmAPI(is_radian=True) and set_servo_angle(..., is_radian=True).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from ufactory.hardware.xarm import (
    MODE_POSITION,
    format_arm_status,
    prepare_arm_for_motion,
    verify_controller_robot,
)
from ufactory.kinematics.tcp_offset import read_tcp_offset
from ufactory.robots.registry import get_robot_profile
from ufactory.robots.runtime import DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S
from ufactory.types import FloatArray

DEFAULT_GRAVITY_DIRECTION = [0.0, 0.0, -1.0]
MOVE_STRATEGY_AXIS_SEQUENTIAL = "axis-sequential"
MOVE_STRATEGY_DIRECT = "direct"
MOVE_STRATEGIES = (MOVE_STRATEGY_AXIS_SEQUENTIAL, MOVE_STRATEGY_DIRECT)

VEL_TOL_RAD_S = 0.01
SETTLE_TIMEOUT_S = 5.0
SETTLE_POLL_S = 0.1
SIMULATION_SWITCH_TIMEOUT_S = 10.0
DEFAULT_MAX_START_DRIFT_RAD: float = math.radians(1.0)


def _check_config_code(label: str, code: Any) -> None:
    """Raise when a controller configuration command is rejected."""
    if code is not None and int(code) != 0:
        raise RuntimeError(f"{label} failed with code {code}")


@dataclass(frozen=True)
class ControllerSettings:
    """Tool and dynamics settings a controller-simulation check must leave unchanged."""

    tcp_load: tuple[float, ...] | None  # (mass kg, CoM x, y, z mm)
    gravity_direction: tuple[float, ...] | None
    report_tau_or_i: int | None
    self_collision_detection: bool | None


def _float_tuple(value: Any) -> tuple[float, ...] | None:
    try:
        return tuple(float(v) for v in np.asarray(value, dtype=np.float64).reshape(-1))
    except (TypeError, ValueError):
        return None


def read_controller_settings(arm: Any) -> ControllerSettings:
    """Read tool/dynamics settings from the SDK report stream and one query, without writing anything."""
    tcp_load = getattr(arm, "tcp_load", None)
    try:
        flat_load = None if tcp_load is None else _float_tuple([tcp_load[0], *tcp_load[1]])
    except (TypeError, IndexError):
        flat_load = None
    report = arm.get_report_tau_or_i() if callable(getattr(arm, "get_report_tau_or_i", None)) else None
    report_value = int(report[1]) if isinstance(report, tuple) and len(report) == 2 and int(report[0]) == 0 else None
    params = getattr(arm, "self_collision_params", None)
    try:
        self_collision = None if params is None else bool(int(params[0]))
    except (TypeError, IndexError, ValueError):
        self_collision = None
    return ControllerSettings(
        tcp_load=flat_load,
        gravity_direction=_float_tuple(getattr(arm, "gravity_direction", None)),
        report_tau_or_i=report_value,
        self_collision_detection=self_collision,
    )


def controller_settings_changes(before: ControllerSettings, after: ControllerSettings) -> list[str]:
    """Describe every setting that differs (or became unreadable) between two snapshots."""
    changes: list[str] = []
    for name in ("tcp_load", "gravity_direction"):
        old, new = getattr(before, name), getattr(after, name)
        if old is None:
            continue
        if new is None or len(new) != len(old) or not np.allclose(new, old, atol=1e-3):
            changes.append(f"{name}: {list(old)} -> {None if new is None else list(new)}")
    for name in ("report_tau_or_i", "self_collision_detection"):
        old, new = getattr(before, name), getattr(after, name)
        if old is not None and new != old:
            changes.append(f"{name}: {old} -> {new}")
    return changes


def _sdk_fk_z_mm(arm: Any, angles: list[float]) -> tuple[float | None, str | None, int | None]:
    """Query SDK forward kinematics and return finite EE ``z`` (mm) or an error tag."""
    fk_raw = arm.get_forward_kinematics(
        angles=angles,
        input_is_radian=True,
        return_is_radian=True,
    )
    if (
        not isinstance(fk_raw, tuple)
        or len(fk_raw) != 2
        or not isinstance(fk_raw[0], (int, np.integer))
        or isinstance(fk_raw[0], bool)
    ):
        return None, "invalid_response", None
    code, sdk_pose = int(fk_raw[0]), fk_raw[1]
    if code != 0:
        return None, "sdk_code", code
    try:
        z_mm = float(sdk_pose[2])
    except (TypeError, IndexError, ValueError):
        return None, "invalid_response", None
    if not math.isfinite(z_mm):
        return None, "non_finite", None
    return z_mm, None, None


def sdk_path_z_reasons(
    session: Any,
    start_q: Sequence[float] | npt.NDArray[Any],
    target_q: Sequence[float] | npt.NDArray[Any],
    *,
    z_min_mm: float,
    steps: int = 10,
) -> list[str]:
    """Check interpolated joint path against controller SDK forward-kinematics EE height."""
    start = np.asarray(start_q, dtype=np.float64).reshape(-1)
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if (
        start.shape != target.shape
        or start.size == 0
        or not bool(np.all(np.isfinite(start)))
        or not bool(np.all(np.isfinite(target)))
    ):
        return ["path endpoint invalid or contains NaN or infinity"]
    reasons: list[str] = []
    for i in range(steps + 1):
        alpha = i / steps
        q = (1.0 - alpha) * start + alpha * target
        z_mm, err_kind, code = _sdk_fk_z_mm(session.arm, q.tolist())
        if err_kind == "invalid_response":
            return [f"SDK FK returned invalid response at path step {i}"]
        if err_kind == "sdk_code":
            reasons.append(f"SDK FK failed at path step {i}: code={code}")
            break
        if err_kind == "non_finite" or z_mm is None:
            reasons.append(f"SDK FK returned non-finite EE z at path step {i}")
            break
        if not (z_mm >= z_min_mm):
            reasons.append(f"SDK path step {i}: EE z {z_mm:.2f} mm < z_min {z_min_mm:.2f} mm")
            break
    return reasons


def read_session_q_for_path(session: Any, dof: int) -> tuple[FloatArray | None, str | None]:
    """Read joint angles for path preflight, failing closed with a reason on malformed or non-finite values."""
    try:
        raw = session.get_joint_states()
    except Exception as exc:
        return None, f"get_joint_states failed: {type(exc).__name__}: {exc}"
    if not isinstance(raw, tuple) or len(raw) != 3:
        return None, f"invalid get_joint_states response: {type(raw).__name__}"
    try:
        q = _validate_joint_vector(raw[0], dof=dof, exact_length=True, label="joint feedback")
    except RuntimeError as exc:
        return None, str(exc)
    return q, None


def controller_tool_z_issues(
    arm: Any,
    targets: Sequence[tuple[str, Sequence[float] | npt.NDArray[Any]]],
    *,
    timeout_s: float = 2.0,
    poll_s: float = 0.05,
    sdk_version: str | None = None,
) -> list[str]:
    """Return targets whose controller-FK TCP is at or below the mounting surface (z <= 0).

    Only meaningful when the controller ``tcp_offset`` is set: a bare flange returns no issues.
    Reads ``tcp_offset`` via :func:`read_tcp_offset` (waits for report sync and checks controller
    error 1-17 via synchronous RPC on ``xarm-python-sdk < 1.18.15``), returning a blocking issue if
    the offset cannot be trusted.
    """
    try:
        tcp_offset = read_tcp_offset(arm, timeout_s=timeout_s, poll_s=poll_s, sdk_version=sdk_version)
    except RuntimeError as exc:
        return [str(exc)]
    if not any(abs(float(v)) > 1e-6 for v in tcp_offset):
        return []
    reasons: list[str] = []
    seen: set[str] = set()
    for name, q in targets:
        if q is None or isinstance(q, (str, bytes)):
            reasons.append(f"{name}: invalid target q ({type(q).__name__})")
            continue
        try:
            q_arr = np.asarray(q, dtype=np.float64).reshape(-1)
        except (TypeError, ValueError) as exc:
            reasons.append(f"{name}: invalid target q ({exc})")
            continue
        if q_arr.size == 0 or not bool(np.all(np.isfinite(q_arr))):
            reasons.append(f"{name}: target q contains NaN or infinity")
            continue
        key = ",".join(f"{float(v):.6f}" for v in q_arr)
        if key in seen:
            continue
        seen.add(key)
        z_mm, err_kind, code = _sdk_fk_z_mm(arm, q_arr.tolist())
        if err_kind == "invalid_response":
            reasons.append(f"{name}: SDK FK returned invalid response")
        elif err_kind == "sdk_code":
            reasons.append(f"{name}: SDK FK failed (code={code})")
        elif err_kind == "non_finite" or z_mm is None:
            reasons.append(f"{name}: SDK FK returned non-finite EE z")
        elif not (z_mm > 0.0):
            reasons.append(f"{name}: EE z {z_mm:.2f} mm <= 0.00 mm")
    return reasons


@dataclass
class HoldTimeSeriesSample:
    t_s: float
    q: FloatArray
    qvel: FloatArray
    tau: FloatArray
    current: FloatArray
    tau_direct: FloatArray | None = None


@dataclass
class RealRobotSample:
    """Steady-state hold sample from a real UFACTORY arm.

    ``tau`` (from ``get_joint_states(..., effort)``) and ``tau_direct`` (from
    ``get_joints_torque()``) reflect the controller's internal gravity model
    ``G(q)`` during steady static hold. ``current`` records the physical servo
    motor currents (A) sampled alongside ``tau`` so downstream analysis can
    evaluate physical motor torque ``Kt * I`` against the static friction band.
    """

    q: FloatArray
    qvel: FloatArray
    tau: FloatArray
    settled: bool
    tau_median: FloatArray | None = None
    tau_std: FloatArray | None = None
    tau_min: FloatArray | None = None
    tau_max: FloatArray | None = None
    tau_direct: FloatArray | None = None
    tau_direct_std: FloatArray | None = None
    current: FloatArray | None = None
    current_median: FloatArray | None = None
    current_std: FloatArray | None = None
    current_min: FloatArray | None = None
    current_max: FloatArray | None = None
    n_samples: int = 1
    duration_s: float = 0.0


class PreMotionCheckError(RuntimeError):
    """Raised when pre-motion start-state validation fails before any hardware command is sent."""

    def __init__(self, message: str, *, step_index: int | None = None) -> None:
        super().__init__(message)
        self.step_index = step_index


def _validate_joint_vector(
    values: Any,
    *,
    dof: int,
    exact_length: bool,
    label: str,
) -> FloatArray:
    """Validate and copy a joint-space vector of at least (or exact) ``dof`` finite floats."""
    if values is None or isinstance(values, (str, bytes)):
        raise RuntimeError(f"invalid {label}: {type(values).__name__}")
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"invalid {label}: {exc}") from exc
    if exact_length:
        if arr.shape != (dof,):
            raise RuntimeError(f"invalid {label} shape {arr.shape}, expected ({dof},)")
    elif arr.size < dof:
        raise RuntimeError(f"invalid {label} length {arr.size}, expected >= {dof}")
    q = arr[:dof]
    if not bool(np.all(np.isfinite(q))):
        raise RuntimeError(f"invalid {label}: contains NaN or Inf")
    return q.copy()


class RobotMotionError(RuntimeError):
    """Raised when a real robot motion command fails."""

    def __init__(
        self,
        message: str,
        *,
        code: int,
        waypoint_index: int,
        waypoint_count: int,
        target_q: Sequence[float] | npt.NDArray[Any],
        waypoint_q: Sequence[float] | npt.NDArray[Any],
        actual_q: Sequence[float] | npt.NDArray[Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.waypoint_index = waypoint_index
        self.waypoint_count = waypoint_count
        self.target_q = np.asarray(target_q, dtype=np.float64)
        self.waypoint_q = np.asarray(waypoint_q, dtype=np.float64)
        self.actual_q = None if actual_q is None else np.asarray(actual_q, dtype=np.float64)


def build_axis_sequential_waypoints(
    start_q: Sequence[float] | npt.NDArray[Any],
    target_q: Sequence[float] | npt.NDArray[Any],
    *,
    atol: float = 1e-9,
) -> list[FloatArray]:
    """Build waypoints that move J1..Jn one axis at a time."""
    start = np.asarray(start_q, dtype=np.float64).reshape(-1)
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if start.shape != target.shape:
        raise ValueError(f"start_q shape {start.shape} does not match target_q shape {target.shape}")

    current = start.copy()
    waypoints: list[FloatArray] = []
    for idx in range(target.size):
        if abs(float(current[idx] - target[idx])) <= atol:
            continue
        current = current.copy()
        current[idx] = target[idx]
        waypoints.append(current.copy())
    return waypoints


def build_motion_waypoints(
    start_q: Sequence[float] | npt.NDArray[Any],
    target_q: Sequence[float] | npt.NDArray[Any],
    *,
    strategy: str = MOVE_STRATEGY_DIRECT,
) -> list[FloatArray]:
    """Build real-robot motion waypoints for a named movement strategy."""
    target = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if strategy == MOVE_STRATEGY_AXIS_SEQUENTIAL:
        return build_axis_sequential_waypoints(start_q, target)
    if strategy == MOVE_STRATEGY_DIRECT:
        return [target.copy()]
    raise ValueError(f"Unknown move strategy: {strategy}")


class RealRobotSession:
    """Non-simulation session for slow position holds and torque readback on any UFACTORY arm.

    The controller must report the model of ``robot_key``; a different model is refused
    right after connecting, before any command is sent.
    """

    _sim_collision_sim_requested: bool = False
    _sim_collision_sc_requested: bool = False

    def __init__(
        self,
        ip: str,
        *,
        robot_key: str,
        home_qpos: Sequence[float] | None = None,
        is_radian: bool = True,
        motion_mode: int = MODE_POSITION,
    ):
        from xarm.wrapper import XArmAPI

        profile = get_robot_profile(robot_key)
        self.ip = ip
        self.robot_key = profile.key
        self.dof = int(profile.dof)
        self.home_qpos = np.asarray(
            home_qpos if home_qpos is not None else np.zeros(self.dof, dtype=np.float64),
            dtype=np.float64,
        )
        self._motion_mode = motion_mode
        self._sim_collision_sim_requested = False
        self._sim_collision_sc_requested = False
        self.arm = XArmAPI(ip, is_radian=is_radian)
        time.sleep(0.5)
        if not self.arm.connected:
            raise ConnectionError(f"Failed to connect to the controller at {ip}")
        try:
            verify_controller_robot(self.arm, profile.key)
        except RuntimeError:
            self.arm.disconnect()
            raise

    def ensure_ready(self, mode: int | None = None) -> None:
        """Prepare a fault-free controller (skipping redundant enable, 0.5 s settle, single get_state check)."""
        selected_mode = mode if mode is not None else self._motion_mode
        prepare_arm_for_motion(self.arm, mode=selected_mode, dof=self.dof)

    def configure_for_dynamics(self) -> None:
        """Position mode, bare flange, torque reporting in Nm."""
        self._motion_mode = MODE_POSITION
        self.ensure_ready(MODE_POSITION)
        arm = self.arm
        _check_config_code("set_gravity_direction", arm.set_gravity_direction(DEFAULT_GRAVITY_DIRECTION))
        # The controller leaves the ready state (state=5) after a gravity-direction change;
        # set_tcp_load is rejected with code=9 unless the controller is re-enabled first.
        self.ensure_ready(MODE_POSITION)
        _check_config_code("set_tcp_load(0)", arm.set_tcp_load(0, [0, 0, 0]))
        _check_config_code("set_report_tau_or_i(0)", arm.set_report_tau_or_i(0))

    def configure_for_simulation_collision_check(
        self,
        *,
        simulation_timeout_s: float = SIMULATION_SWITCH_TIMEOUT_S,
    ) -> None:
        """Enable the controller, then xArm simulation mode and self-collision detection.

        Self-collision checking is geometric, so the tool and dynamics settings (TCP load,
        gravity direction, torque reporting) are left exactly as the operator configured them.
        """
        self._motion_mode = MODE_POSITION
        self._sim_collision_sim_requested = False
        self._sim_collision_sc_requested = False
        # The SDK suppresses motion_enable once simulation mode is reported, so enable first.
        self.ensure_ready(MODE_POSITION)
        arm = self.arm
        self._sim_collision_sim_requested = True
        _check_config_code("set_simulation_robot(True)", arm.set_simulation_robot(on_off=True))
        self.wait_for_simulation_robot(True, timeout_s=simulation_timeout_s)
        self._sim_collision_sc_requested = True
        _check_config_code("set_self_collision_detection(True)", arm.set_self_collision_detection(True))

    def finish_simulation_collision_check(
        self,
        before: ControllerSettings,
        *,
        simulation_timeout_s: float = SIMULATION_SWITCH_TIMEOUT_S,
        settle_timeout_s: float = 2.0,
        leave_simulation: bool = True,
        restore_self_collision: bool = True,
    ) -> list[str]:
        """Leave simulation mode, restore self-collision detection, and list settings that differ from ``before``."""
        arm = self.arm
        problems: list[str] = []
        if leave_simulation:
            try:
                _check_config_code("set_simulation_robot(False)", arm.set_simulation_robot(on_off=False))
                self.wait_for_simulation_robot(False, timeout_s=simulation_timeout_s)
            except Exception as exc:
                problems.append(f"leaving simulation mode failed: {exc}")
        if restore_self_collision and before.self_collision_detection is False:
            try:
                _check_config_code(
                    "set_self_collision_detection(False)",
                    arm.set_self_collision_detection(False),
                )
            except Exception as exc:
                problems.append(f"restoring self-collision detection failed: {exc}")
        self._sim_collision_sim_requested = False
        self._sim_collision_sc_requested = False
        # Settings arrive on the report stream; allow it to catch up before comparing.
        deadline = time.monotonic() + max(0.0, settle_timeout_s)
        changes = controller_settings_changes(before, read_controller_settings(arm))
        while changes and time.monotonic() < deadline:
            time.sleep(SETTLE_POLL_S)
            changes = controller_settings_changes(before, read_controller_settings(arm))
        return problems + changes

    def wait_for_simulation_robot(
        self,
        enabled: bool,
        *,
        timeout_s: float = SIMULATION_SWITCH_TIMEOUT_S,
        poll_s: float = SETTLE_POLL_S,
    ) -> None:
        """Wait until the report stream confirms the simulation-robot switch.

        The controller does not answer commands for several seconds while switching
        simulation mode on; commands sent in that window time out with code=3.
        """
        deadline = time.monotonic() + max(0.0, timeout_s)
        while bool(getattr(self.arm, "is_simulation_robot", False)) != bool(enabled):
            if time.monotonic() >= deadline:
                self.arm.set_state(4)
                raise RuntimeError(
                    f"simulation robot did not switch to {bool(enabled)} within {timeout_s:.1f} s; "
                    "controller stopped, no motion was sent"
                )
            time.sleep(poll_s)

    def print_config(self) -> None:
        arm = self.arm
        print(f"SDK firmware   : {arm.version}")
        code, reported_state = arm.get_state()
        gs = f"{reported_state}" if code == 0 else f"err({code})"
        print(f"robot state    : {arm.state} (report; 2=ready, 3=pause, 4=estop, 5=decel_stop)  get_state()={gs}")
        print(f"robot mode     : {arm.mode} (report; 0=position)")
        print(f"error/warn     : {arm.error_code} / {arm.warn_code}")
        print(f"tcp_offset     : {list(arm.tcp_offset)}")
        print(f"tcp_load       : {arm.tcp_load}")
        print(f"gravity_dir    : {list(arm.gravity_direction)}")
        code, tau_or_i = arm.get_report_tau_or_i()
        if code == 0:
            print(f"report_tau_or_i: {tau_or_i} (0=torque Nm)")

    def get_joint_states(self) -> tuple[FloatArray, FloatArray, FloatArray]:
        raw = self.arm.get_joint_states(is_radian=True, num=3)
        if not isinstance(raw, tuple) or len(raw) != 2:
            raise RuntimeError(f"invalid get_joint_states response: {type(raw).__name__}")
        code, states = raw
        if not isinstance(code, (int, np.integer)) or isinstance(code, bool):
            raise RuntimeError(f"invalid get_joint_states code: {code!r}")
        if int(code) != 0:
            raise RuntimeError(f"get_joint_states failed with code {code}")
        if not isinstance(states, (tuple, list)) or len(states) != 3:
            raise RuntimeError(f"invalid get_joint_states payload: {type(states).__name__}")
        pos = _validate_joint_vector(states[0], dof=self.dof, exact_length=False, label="joint positions")
        vel = _validate_joint_vector(states[1], dof=self.dof, exact_length=False, label="joint velocities")
        effort = _validate_joint_vector(states[2], dof=self.dof, exact_length=False, label="joint efforts")
        return pos, vel, effort

    def get_joints_torque(self) -> FloatArray | None:
        """Read direct joint torque API when available.

        Some firmware/SDK combinations expose both ``get_joint_states(...,
        effort)`` and ``get_joints_torque()``.  The validation report records
        both so bias in one channel is visible instead of hidden.
        """
        getter = getattr(self.arm, "get_joints_torque", None)
        if getter is None:
            return None
        code, tau = getter()
        if code != 0:
            return None
        return np.asarray(tau[: self.dof], dtype=np.float64)

    def get_joint_currents(self) -> FloatArray:
        """Read per-joint servo current (A) from the SDK report stream."""
        return np.asarray(self.arm.currents[: self.dof], dtype=np.float64)

    def get_joint_currents_optional(self) -> FloatArray | None:
        """Read per-joint servo current (A) when the SDK report stream exposes valid floats."""
        raw = getattr(self.arm, "currents", None)
        if raw is None or isinstance(raw, (str, bytes)):
            return None
        try:
            sliced = raw[: self.dof]
            arr = np.asarray(sliced, dtype=np.float64).reshape(-1)
        except Exception:
            return None
        if arr.shape != (self.dof,) or not np.isfinite(arr).all():
            return None
        return arr

    def wait_until_settled(
        self,
        *,
        vel_tol: float = VEL_TOL_RAD_S,
        timeout_s: float = SETTLE_TIMEOUT_S,
        poll_s: float = SETTLE_POLL_S,
    ) -> RealRobotSample:
        deadline = time.monotonic() + timeout_s
        last_sample: RealRobotSample | None = None
        while time.monotonic() < deadline:
            q, qvel, tau = self.get_joint_states()
            last_sample = RealRobotSample(q=q, qvel=qvel, tau=tau, settled=False)
            if float(np.abs(qvel).max()) <= vel_tol:
                last_sample.settled = True
                return last_sample
            time.sleep(poll_s)
        if last_sample is None:
            raise RuntimeError("No joint state samples received")
        return last_sample

    def collect_hold_samples(
        self,
        *,
        duration_s: float = 3.0,
        poll_s: float = SETTLE_POLL_S,
        vel_tol: float = VEL_TOL_RAD_S,
    ) -> RealRobotSample:
        """Collect multiple steady-state samples and return robust statistics."""
        deadline = time.monotonic() + max(0.0, duration_s)
        qs: list[FloatArray] = []
        qvels: list[FloatArray] = []
        efforts: list[FloatArray] = []
        direct_torques: list[FloatArray] = []
        currents: list[FloatArray] = []

        while True:
            q, qvel, tau = self.get_joint_states()
            qs.append(q)
            qvels.append(qvel)
            efforts.append(tau)
            tau_direct = self.get_joints_torque()
            if tau_direct is not None:
                direct_torques.append(tau_direct)
            cur = self.get_joint_currents_optional()
            if cur is not None:
                currents.append(cur)

            if time.monotonic() >= deadline:
                break
            time.sleep(poll_s)

        q_arr = np.vstack(qs)
        qvel_arr = np.vstack(qvels)
        tau_arr = np.vstack(efforts)
        settled = bool(float(np.abs(qvel_arr).max()) <= vel_tol)
        tau_direct_mean = tau_direct_std = None
        if direct_torques:
            direct_arr = np.vstack(direct_torques)
            tau_direct_mean = direct_arr.mean(axis=0)
            tau_direct_std = direct_arr.std(axis=0)
        current_mean = current_median = current_std = current_min = current_max = None
        if currents:
            cur_arr = np.vstack(currents)
            current_mean = cur_arr.mean(axis=0)
            current_median = np.median(cur_arr, axis=0)
            current_std = cur_arr.std(axis=0)
            current_min = cur_arr.min(axis=0)
            current_max = cur_arr.max(axis=0)

        return RealRobotSample(
            q=q_arr.mean(axis=0),
            qvel=qvel_arr.mean(axis=0),
            tau=tau_arr.mean(axis=0),
            settled=settled,
            tau_median=np.median(tau_arr, axis=0),
            tau_std=tau_arr.std(axis=0),
            tau_min=tau_arr.min(axis=0),
            tau_max=tau_arr.max(axis=0),
            tau_direct=tau_direct_mean,
            tau_direct_std=tau_direct_std,
            current=current_mean,
            current_median=current_median,
            current_std=current_std,
            current_min=current_min,
            current_max=current_max,
            n_samples=len(efforts),
            duration_s=duration_s,
        )

    def collect_hold_timeseries(
        self,
        *,
        duration_s: float = 60.0,
        poll_s: float = SETTLE_POLL_S,
    ) -> list[HoldTimeSeriesSample]:
        """Poll torque/current while holding position; ``t_s=0`` at first sample."""
        start = time.monotonic()
        deadline = start + max(0.0, duration_s)
        samples: list[HoldTimeSeriesSample] = []
        while True:
            t_s = time.monotonic() - start
            q, qvel, tau = self.get_joint_states()
            current = self.get_joint_currents()
            tau_direct = self.get_joints_torque()
            samples.append(
                HoldTimeSeriesSample(
                    t_s=t_s,
                    q=q,
                    qvel=qvel,
                    tau=tau,
                    current=current,
                    tau_direct=tau_direct,
                )
            )
            if time.monotonic() >= deadline:
                break
            time.sleep(poll_s)
        return samples

    def observe_at_hold(
        self,
        q: Sequence[float] | npt.NDArray[Any],
        *,
        speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        post_move_wait_s: float = 1.5,
        duration_s: float = 60.0,
        poll_s: float = SETTLE_POLL_S,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> list[HoldTimeSeriesSample]:
        """Move to ``q``, wait, settle, then record a hold time series."""
        move_kwargs: dict[str, Any] = {
            "speed_rad_s": speed_rad_s,
            "wait": True,
            "move_strategy": move_strategy,
        }
        if expected_start_q is not None:
            move_kwargs["expected_start_q"] = expected_start_q
            move_kwargs["max_start_drift_rad"] = max_start_drift_rad
        self.move_to(q, **move_kwargs)
        time.sleep(post_move_wait_s)
        self.wait_until_settled(poll_s=poll_s)
        return self.collect_hold_timeseries(duration_s=duration_s, poll_s=poll_s)

    def move_to(
        self,
        q: Sequence[float] | npt.NDArray[Any],
        *,
        speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        wait: bool = True,
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> int:
        try:
            target = _validate_joint_vector(q, dof=self.dof, exact_length=True, label="target joint command")
        except RuntimeError as exc:
            raise PreMotionCheckError(str(exc)) from exc
        try:
            q_start_raw, _, _ = self.get_joint_states()
            q_start = _validate_joint_vector(
                q_start_raw,
                dof=self.dof,
                exact_length=True,
                label="secondary joint feedback",
            )
        except Exception as exc:
            raise PreMotionCheckError(f"secondary joint feedback invalid before motion: {exc}") from exc
        if expected_start_q is not None:
            try:
                expected = _validate_joint_vector(
                    expected_start_q,
                    dof=self.dof,
                    exact_length=True,
                    label="expected start joint pose",
                )
            except RuntimeError as exc:
                raise PreMotionCheckError(str(exc)) from exc
            limit = float(max_start_drift_rad)
            if not (math.isfinite(limit) and limit >= 0.0):
                raise ValueError("max_start_drift_rad must be finite and >= 0")
            drift = float(np.max(np.abs(q_start - expected)))
            if not (drift <= limit):
                raise PreMotionCheckError(
                    f"arm drifted before motion start: max joint drift {math.degrees(drift):.2f} deg "
                    f"({drift:.4f} rad) exceeds limit {math.degrees(limit):.2f} deg ({limit:.4f} rad)"
                )
        waypoints = build_motion_waypoints(q_start, target, strategy=move_strategy)
        if not waypoints:
            return 0

        for i, waypoint in enumerate(waypoints, start=1):
            self.ensure_ready(MODE_POSITION)
            print(
                f"    waypoint {i}/{len(waypoints)} [{move_strategy}] "
                f"speed={float(speed_rad_s):.4f} rad/s "
                f"q=[{', '.join(f'{v:.4f}' for v in waypoint)}]"
            )
            code = self.arm.set_servo_angle(
                angle=waypoint.tolist(),
                speed=float(speed_rad_s),
                mvtime=0,
                wait=wait,
                is_radian=True,
                radius=None,
            )
            if code != 0:
                try:
                    q_now, _, _ = self.get_joint_states()
                except Exception:
                    q_now = None
                actual = "unknown" if q_now is None else list(np.asarray(q_now, dtype=np.float64))
                raise RobotMotionError(
                    f"set_servo_angle failed code={code} waypoint {i}/{len(waypoints)} "
                    f"move_strategy={move_strategy} target_q={target.tolist()} "
                    f"waypoint_q={waypoint.tolist()} actual_q={actual} {format_arm_status(self.arm)}",
                    code=code,
                    waypoint_index=i,
                    waypoint_count=len(waypoints),
                    target_q=target,
                    waypoint_q=waypoint,
                    actual_q=q_now,
                )
        return 0

    def sample_at_hold(
        self,
        q: Sequence[float] | npt.NDArray[Any],
        *,
        speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        post_move_wait_s: float = 1.5,
        sample_duration_s: float = 3.0,
        sample_poll_s: float = SETTLE_POLL_S,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> RealRobotSample:
        move_kwargs: dict[str, Any] = {
            "speed_rad_s": speed_rad_s,
            "wait": True,
            "move_strategy": move_strategy,
        }
        if expected_start_q is not None:
            move_kwargs["expected_start_q"] = expected_start_q
            move_kwargs["max_start_drift_rad"] = max_start_drift_rad
        self.move_to(q, **move_kwargs)
        time.sleep(post_move_wait_s)
        settled_sample = self.wait_until_settled()
        stats = self.collect_hold_samples(duration_s=sample_duration_s, poll_s=sample_poll_s)
        stats.settled = bool(settled_sample.settled and stats.settled)
        return stats

    def return_home(
        self,
        *,
        speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S,
        move_strategy: str = MOVE_STRATEGY_DIRECT,
        expected_start_q: Sequence[float] | npt.NDArray[Any] | None = None,
        max_start_drift_rad: float = DEFAULT_MAX_START_DRIFT_RAD,
    ) -> None:
        move_kwargs: dict[str, Any] = {
            "speed_rad_s": speed_rad_s,
            "wait": True,
            "move_strategy": move_strategy,
        }
        if expected_start_q is not None:
            move_kwargs["expected_start_q"] = expected_start_q
            move_kwargs["max_start_drift_rad"] = max_start_drift_rad
        self.move_to(self.home_qpos, **move_kwargs)
        time.sleep(1.0)

    def disconnect(self) -> None:
        self.arm.disconnect()

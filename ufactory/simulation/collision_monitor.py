"""Genesis closed-loop C31 collision monitor and optional joint rebound.

Monitors simulated arm motion after each ``scene.step()`` by converting Genesis
actuator torque ``get_dofs_control_force(arm_dof_idx)`` into equivalent motor
current ``I = tau_ctrl / Kt`` and checking against :class:`ArmController`
inverse dynamics via :meth:`ArmController.check_collision_feedback`.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from ufactory.control import (
    C31_MIN_JOINT_SPEED_RAD_S,
    DEFAULT_COLLISION_SENSITIVITY,
    ERROR_INVALID_MODE,
    ERROR_NONE,
    MAX_COLLISION_SENSITIVITY,
    MIN_COLLISION_SENSITIVITY,
    STATE_READY,
    STATE_STOP,
    ArmController,
    CollisionCheckResult,
)
from ufactory.simulation.joint_servo import JointServoDrive, reset_arm_servo, step_arm_servo
from ufactory.types import FloatArray

logger = logging.getLogger(__name__)


def _to_1d_f64(value: Any) -> FloatArray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value, dtype=np.float64).reshape(-1)


def _format_dof_command(robot: Any, q_target: FloatArray, arm_dof_idx: Sequence[int]) -> torch.Tensor:
    device = getattr(robot, "device", None)
    if device is None:
        pos_probe = robot.get_dofs_position(arm_dof_idx)
        device = getattr(pos_probe, "device", "cpu")
        dtype = getattr(pos_probe, "dtype", torch.float32)
    else:
        pos_probe = robot.get_dofs_position(arm_dof_idx)
        dtype = getattr(pos_probe, "dtype", torch.float32)
    n_envs = int(getattr(robot, "n_envs", 0))
    tensor = torch.as_tensor(q_target, device=device, dtype=dtype).reshape(-1)
    if n_envs > 0 or (hasattr(pos_probe, "ndim") and int(pos_probe.ndim) == 2):
        return tensor.unsqueeze(0)
    return tensor


class CollisionMonitorError(RuntimeError):
    """Raised when closed-loop simulation triggers C31 collision detection."""

    def __init__(
        self,
        result: CollisionCheckResult,
        *,
        phase: str = "",
        tick: int = 0,
        substep: int | None = None,
        substeps_per_tick: int | None = None,
        substep_dt_s: float | None = None,
        last_actuator_output: Any = None,
        on_trigger_error: Exception | None = None,
    ) -> None:
        self.result = result
        self.error_code = int(result.error_code)
        self.phase = str(phase)
        self.tick = int(tick)
        self.substep = None if substep is None else int(substep)
        self.substeps_per_tick = None if substeps_per_tick is None else int(substeps_per_tick)
        self.substep_dt_s = None if substep_dt_s is None else float(substep_dt_s)
        self.last_actuator_output = last_actuator_output
        self.on_trigger_error = on_trigger_error
        prefix = f"[{self.phase} tick={self.tick}] " if self.phase else ""
        super().__init__(f"{prefix}{result.message}")


def build_halted_collision_result(
    arm_controller: Any | None,
    arm_collision_monitor: ArmCollisionMonitor | None = None,
) -> CollisionCheckResult:
    """Return the active latched C31 event or a synthetic non-collision halt result."""

    if arm_collision_monitor is not None:
        return arm_collision_monitor._latched_halted_result()
    if arm_controller is None:
        raise ValueError("arm_controller or arm_collision_monitor is required")
    if bool(getattr(arm_controller, "has_latched_collision", False)):
        latched = getattr(arm_controller, "latched_collision", None)
        if isinstance(latched, CollisionCheckResult) and latched.triggered:
            return latched
        last = getattr(arm_controller, "last_collision_check", None)
        if isinstance(last, CollisionCheckResult) and last.triggered:
            return last
    return _non_collision_halted_result(arm_controller)


def hold_arm_stopped(
    robot: Any,
    arm_dof_idx: Sequence[int],
    *,
    arm_servo: JointServoDrive | None = None,
    arm_controller: Any | None = None,
    arm_collision_monitor: ArmCollisionMonitor | None = None,
) -> None:
    """Clear servo windup and command the simulated arm to hold its current position."""

    if arm_collision_monitor is not None:
        arm_collision_monitor.hold_stopped(arm_servo=arm_servo)
        return
    if (
        not arm_dof_idx
        or not callable(getattr(robot, "get_dofs_position", None))
        or not callable(getattr(robot, "control_dofs_position", None))
    ):
        return
    q_now = _to_1d_f64(robot.get_dofs_position(arm_dof_idx))
    if arm_servo is not None:
        reset_arm_servo(arm_servo, q_now, arm_controller=arm_controller)
    robot.control_dofs_position(_format_dof_command(robot, q_now, arm_dof_idx), arm_dof_idx)


def _non_collision_halted_result(ctrl: Any) -> CollisionCheckResult:
    dof = int(getattr(ctrl, "dof", 6))
    err_raw = int(getattr(ctrl, "error_code", ERROR_NONE))
    err = err_raw if err_raw != ERROR_NONE else ERROR_INVALID_MODE
    detector = getattr(ctrl, "collision_detector", None)
    credits = np.zeros(dof, dtype=np.float64) if detector is None else np.asarray(detector.credits, dtype=np.float64)
    zeros = np.zeros(dof, dtype=np.float64)
    return CollisionCheckResult(
        triggered=False,
        error_code=err,
        sensitivity=int(getattr(ctrl, "collision_sensitivity", 0)),
        tau_theory_nm=zeros,
        tau_measured_nm=zeros.copy(),
        tau_diff_nm=zeros.copy(),
        credits=credits,
        trigger_joint=None,
        rebound_joint=None,
        rebound_direction=0.0,
        max_tau_diff_joint=0,
        max_credit_joint=0,
        active_levels=(0,) * dof,
        message=(
            f"{getattr(ctrl, 'robot_key', 'arm')} controller halted "
            f"(state={getattr(ctrl, 'state', STATE_STOP)}, error_code={err_raw}); "
            "call clean_error() before resuming"
        ),
    )


def collision_result_to_event_dict(
    result: CollisionCheckResult,
    *,
    rebound_enabled: bool = False,
    phase: str = "",
    tick: int = 0,
    time_s: float | None = None,
    substep: int | None = None,
) -> dict[str, Any]:
    """Convert a :class:`CollisionCheckResult` into a JSON-serializable summary dictionary."""

    payload: dict[str, Any] = {
        "triggered": bool(result.triggered),
        "error_code": int(result.error_code) if result.triggered else ERROR_NONE,
        "sensitivity": int(result.sensitivity),
        "rebound_enabled": bool(rebound_enabled),
        "phase": str(phase),
        "tick": int(tick),
        "trigger_joint": None if result.trigger_joint is None else int(result.trigger_joint),
        "rebound_joint": None if result.rebound_joint is None else int(result.rebound_joint),
        "rebound_direction": float(result.rebound_direction),
        "max_tau_diff_joint": int(result.max_tau_diff_joint),
        "max_credit_joint": int(result.max_credit_joint),
        "tau_theory_nm": [float(v) for v in result.tau_theory_nm],
        "tau_measured_nm": [float(v) for v in result.tau_measured_nm],
        "tau_diff_nm": [float(v) for v in result.tau_diff_nm],
        "credits": [float(v) for v in result.credits],
        "active_levels": [int(v) for v in result.active_levels],
        "message": str(result.message),
    }
    if time_s is not None:
        payload["time_s"] = float(time_s)
    if substep is not None:
        payload["substep"] = int(substep)
    return payload


@dataclass(frozen=True)
class ArmCollisionMonitorConfig:
    """Configuration for closed-loop Genesis C31 current-dynamics monitoring."""

    sensitivity: int = DEFAULT_COLLISION_SENSITIVITY
    rebound_enabled: bool = False
    rebound_angle_rad: float = 0.05
    rebound_duration_s: float = 0.1
    include_friction: bool | None = None
    qdd_lpf_tau_s: float = 0.0
    min_speed_rad_s: float = C31_MIN_JOINT_SPEED_RAD_S

    def __post_init__(self) -> None:
        if isinstance(self.sensitivity, bool) or not isinstance(self.sensitivity, (int, np.integer)):
            raise TypeError("sensitivity must be an integer in [0, 5]")
        sens = int(self.sensitivity)
        if not (MIN_COLLISION_SENSITIVITY <= sens <= MAX_COLLISION_SENSITIVITY):
            raise ValueError(
                f"sensitivity must lie in [{MIN_COLLISION_SENSITIVITY}, {MAX_COLLISION_SENSITIVITY}], got {sens}"
            )
        object.__setattr__(self, "sensitivity", sens)

        if not isinstance(self.rebound_enabled, bool):
            raise TypeError("rebound_enabled must be a bool")
        for name, allow_zero in (
            ("rebound_angle_rad", False),
            ("rebound_duration_s", False),
            ("qdd_lpf_tau_s", True),
            ("min_speed_rad_s", True),
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
                raise TypeError(f"{name} must be a real number")
            fv = float(val)
            if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
                raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}")
            object.__setattr__(self, name, fv)

        if self.include_friction is not None and not isinstance(self.include_friction, bool):
            raise TypeError("include_friction must be bool or None")


def _resolve_include_friction(
    robot: Any,
    arm_dof_idx: Sequence[int],
    arm_controller: ArmController,
    explicit: bool | None,
) -> bool:
    if explicit is not None:
        return bool(explicit)
    get_fl = getattr(robot, "get_dofs_frictionloss", None)
    if callable(get_fl):
        try:
            fl = _to_1d_f64(get_fl(arm_dof_idx))
            if fl.shape == (arm_controller.dof,) and np.all(np.isfinite(fl)):
                return bool(np.any(np.abs(fl) > 1e-6))
        except Exception:
            pass
    assert arm_controller.dynamics is not None
    return bool(np.any(np.abs(arm_controller.dynamics.frictionloss) > 1e-6))


class ArmCollisionMonitor:
    """Closed-loop Genesis collision monitor delegating C31 math to :class:`ArmController`."""

    def __init__(
        self,
        robot: Any,
        arm_dof_idx: Sequence[int],
        arm_controller: ArmController,
        config: ArmCollisionMonitorConfig | None = None,
    ) -> None:
        if arm_controller.dynamics is None:
            raise ValueError("ArmCollisionMonitor requires ArmController with configured dynamics")
        if bool(getattr(arm_controller, "has_hardware_arm", False)) or (
            getattr(arm_controller, "_hardware_arm", None) is not None
        ):
            raise ValueError(
                "ArmCollisionMonitor is simulation-only and cannot attach to an ArmController bound to hardware_arm"
            )
        dof_indices = [int(i) for i in arm_dof_idx]
        if len(dof_indices) != arm_controller.dof:
            raise ValueError(
                f"arm_dof_idx length ({len(dof_indices)}) must match ArmController dof ({arm_controller.dof})"
            )

        self._robot = robot
        self._arm_dof_idx = dof_indices
        self._arm_controller = arm_controller
        self._config = config or ArmCollisionMonitorConfig()
        self._include_friction = _resolve_include_friction(
            robot, dof_indices, arm_controller, self._config.include_friction
        )

        code_s = arm_controller.set_collision_sensitivity(self._config.sensitivity)
        if code_s != 0:
            raise RuntimeError(f"failed to apply collision sensitivity {self._config.sensitivity} (code={code_s})")
        code_r = arm_controller.set_collision_rebound(self._config.rebound_enabled)
        if code_r != 0:
            raise RuntimeError(f"failed to apply collision rebound {self._config.rebound_enabled} (code={code_r})")
        arm_controller.collision_detector.set_min_speed(self._config.min_speed_rad_s)

        self._prev_qd: FloatArray | None = None
        self._qdd_filt: FloatArray = np.zeros(arm_controller.dof, dtype=np.float64)
        self._triggered_result: CollisionCheckResult | None = None
        self._rebounded_result: CollisionCheckResult | None = None

    @property
    def arm_controller(self) -> ArmController:
        return self._arm_controller

    @property
    def config(self) -> ArmCollisionMonitorConfig:
        return self._config

    @property
    def include_friction(self) -> bool:
        return self._include_friction

    @property
    def triggered_result(self) -> CollisionCheckResult | None:
        return self._active_collision_result()

    @property
    def rebound_enabled(self) -> bool:
        return bool(self._arm_controller.collision_rebound)

    def _active_collision_result(self) -> CollisionCheckResult | None:
        ctrl = self._arm_controller
        ctrl_latched = getattr(ctrl, "latched_collision", None)
        if ctrl_latched is None:
            ctrl_latched = ctrl.last_collision_check
        if (
            not ctrl.has_latched_collision
            or self._triggered_result is None
            or self._triggered_result is not ctrl_latched
        ):
            self._triggered_result = None
            return None
        return self._triggered_result

    def _latched_halted_result(self) -> CollisionCheckResult:
        active = self._active_collision_result()
        if active is not None:
            return active
        ctrl = self._arm_controller
        if ctrl.has_latched_collision:
            ctrl_latched = getattr(ctrl, "latched_collision", None)
            if isinstance(ctrl_latched, CollisionCheckResult) and ctrl_latched.triggered:
                return ctrl_latched
            if ctrl.last_collision_check is not None:
                return ctrl.last_collision_check
        return _non_collision_halted_result(ctrl)

    def reset(self, *, initial_qd: Sequence[float] | FloatArray | None = None) -> None:
        """Reset velocity history, acceleration filter, and controller C31 integrators."""

        if initial_qd is None:
            self._prev_qd = None
        else:
            arr = _to_1d_f64(initial_qd)
            if arr.shape != (self._arm_controller.dof,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"initial_qd must contain {self._arm_controller.dof} finite values")
            self._prev_qd = arr.copy()
        self._qdd_filt.fill(0.0)
        self._triggered_result = None
        ctrl_latched = getattr(self._arm_controller, "latched_collision", None)
        if not (
            self._arm_controller.has_latched_collision
            and ctrl_latched is not None
            and self._rebounded_result is ctrl_latched
        ):
            self._rebounded_result = None
        self._arm_controller.collision_detector.reset()

    def observe_step(
        self,
        *,
        dt_s: float,
    ) -> CollisionCheckResult:
        """Read post-step Genesis state/control torque and run one C31 check."""

        if isinstance(dt_s, bool) or not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")

        q = _to_1d_f64(self._robot.get_dofs_position(self._arm_dof_idx))
        qd = _to_1d_f64(self._robot.get_dofs_velocity(self._arm_dof_idx))
        tau_ctrl = _to_1d_f64(self._robot.get_dofs_control_force(self._arm_dof_idx))

        if self._prev_qd is None:
            qdd = np.zeros(self._arm_controller.dof, dtype=np.float64)
        else:
            raw_qdd = (qd - self._prev_qd) / float(dt_s)
            if self._config.qdd_lpf_tau_s > 0.0:
                alpha = float(dt_s) / (self._config.qdd_lpf_tau_s + float(dt_s))
                self._qdd_filt = self._qdd_filt + alpha * (raw_qdd - self._qdd_filt)
                qdd = self._qdd_filt.copy()
            else:
                qdd = raw_qdd
        self._prev_qd = qd.copy()

        was_latched_before = bool(self._arm_controller.has_latched_collision)
        dynamics = self._arm_controller.dynamics
        assert dynamics is not None
        if dynamics.kt_output_nm_per_a is not None:
            currents_a = dynamics.torques_to_currents(tau_ctrl)
            result = self._arm_controller.check_collision_feedback(
                q,
                qd,
                currents_a=currents_a,
                qdd_rad_s2=qdd,
                dt_s=float(dt_s),
                include_friction=self._include_friction,
            )
        else:
            result = self._arm_controller.check_collision_feedback(
                q,
                qd,
                tau_measured_nm=tau_ctrl,
                qdd_rad_s2=qdd,
                dt_s=float(dt_s),
                include_friction=self._include_friction,
            )

        if result.triggered and not was_latched_before:
            self._triggered_result = result
        return result

    def observe_and_raise(
        self,
        scene: Any,
        *,
        dt_s: float,
        arm_servo: JointServoDrive | None = None,
        arm_feedforward: bool = False,
        phase: str = "",
        tick: int = 0,
        substep: int | None = None,
        substeps_per_tick: int | None = None,
        substep_dt_s: float | None = None,
        on_trigger: Callable[[CollisionCheckResult], None] | None = None,
    ) -> CollisionCheckResult:
        """Observe one post-step tick and execute stop/rebound + raise ``CollisionMonitorError`` on trigger."""

        if self._arm_controller.error_code != ERROR_NONE or self._arm_controller.state != STATE_READY:
            self.hold_stopped(arm_servo=arm_servo)
            raise CollisionMonitorError(
                self._latched_halted_result(),
                phase=phase,
                tick=tick,
                substep=substep,
                substeps_per_tick=substeps_per_tick,
                substep_dt_s=substep_dt_s,
            )

        result = self.observe_step(dt_s=dt_s)
        if result.triggered:
            trigger_callback_error: Exception | None = None
            if on_trigger is not None:
                try:
                    on_trigger(result)
                except Exception as exc:
                    trigger_callback_error = exc
                    logger.warning(
                        "ArmCollisionMonitor on_trigger callback failed; continuing safety stop/rebound for C31: %s",
                        exc,
                        exc_info=True,
                    )
            if self.rebound_enabled:
                self.execute_rebound(
                    scene,
                    dt_s=dt_s,
                    result=result,
                    arm_servo=arm_servo,
                    arm_feedforward=arm_feedforward,
                )
            else:
                self.hold_stopped(arm_servo=arm_servo)
            raise CollisionMonitorError(
                result,
                phase=phase,
                tick=tick,
                substep=substep,
                substeps_per_tick=substeps_per_tick,
                substep_dt_s=substep_dt_s,
                on_trigger_error=trigger_callback_error,
            )
        return result

    def hold_stopped(
        self,
        q_hold: Sequence[float] | FloatArray | None = None,
        *,
        arm_servo: JointServoDrive | None = None,
    ) -> FloatArray:
        """Clear servo windup and command the arm to hold ``q_hold`` (or current position)."""

        q_target = (
            _to_1d_f64(self._robot.get_dofs_position(self._arm_dof_idx))
            if q_hold is None
            else np.asarray(q_hold, dtype=np.float64).reshape(-1).copy()
        )
        if arm_servo is not None:
            reset_arm_servo(arm_servo, q_target, arm_controller=self._arm_controller)
        self._robot.control_dofs_position(
            _format_dof_command(self._robot, q_target, self._arm_dof_idx), self._arm_dof_idx
        )
        return q_target

    def execute_rebound(
        self,
        scene: Any,
        *,
        dt_s: float,
        result: CollisionCheckResult | None = None,
        arm_servo: JointServoDrive | None = None,
        arm_feedforward: bool = False,
    ) -> FloatArray:
        """Retreat ``rebound_joint`` along ``rebound_direction`` to unload contact, then hold stopped."""

        if isinstance(dt_s, bool) or not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")

        q_now = _to_1d_f64(self._robot.get_dofs_position(self._arm_dof_idx))
        if not self.rebound_enabled:
            return self.hold_stopped(q_now, arm_servo=arm_servo)
        if not self._arm_controller.has_latched_collision:
            self._triggered_result = None
            return self.hold_stopped(q_now, arm_servo=arm_servo)
        active_result = self._active_collision_result()
        ctrl_rebounded = bool(getattr(self._arm_controller, "latched_collision_rebounded", False))
        if (
            active_result is None
            or (result is not None and result is not active_result)
            or self._rebounded_result is active_result
            or ctrl_rebounded
            or not active_result.triggered
            or active_result.rebound_joint is None
            or active_result.rebound_direction == 0.0
        ):
            return self.hold_stopped(q_now, arm_servo=arm_servo)
        mark_rebounded = getattr(self._arm_controller, "mark_latched_collision_rebounded", None)
        if callable(mark_rebounded) and not bool(mark_rebounded(active_result)):
            self._rebounded_result = active_result
            return self.hold_stopped(q_now, arm_servo=arm_servo)
        self._rebounded_result = active_result

        j = int(active_result.rebound_joint)
        direction = float(active_result.rebound_direction)
        chain = self._arm_controller.chain
        q_target = q_now.copy()
        q_target[j] = float(
            np.clip(
                q_now[j] + direction * self._config.rebound_angle_rad,
                float(chain.lower[j]),
                float(chain.upper[j]),
            )
        )

        # Reset integral windup built up against the obstacle before backing off.
        if arm_servo is not None:
            reset_arm_servo(arm_servo, q_now, arm_controller=self._arm_controller)

        n_steps = max(1, int(round(self._config.rebound_duration_s / float(dt_s))))
        total_dur = float(n_steps) * float(dt_s)
        rebound_qd = (q_target - q_now) / total_dur

        for step_idx in range(1, n_steps + 1):
            alpha = float(step_idx) / float(n_steps)
            q_cmd = q_now + alpha * (q_target - q_now)
            if arm_servo is not None:
                step_arm_servo(
                    self._robot,
                    self._arm_dof_idx,
                    _format_dof_command(self._robot, q_cmd, self._arm_dof_idx),
                    dt_s=float(dt_s),
                    arm_servo=arm_servo,
                    target_qd=rebound_qd,
                    arm_controller=self._arm_controller,
                    enable_feedforward=arm_feedforward,
                )
            else:
                self._robot.control_dofs_position(
                    _format_dof_command(self._robot, q_cmd, self._arm_dof_idx),
                    self._arm_dof_idx,
                )
            scene.step()

        return self.hold_stopped(q_target, arm_servo=arm_servo)

    def collision_event_dict(
        self,
        result: CollisionCheckResult,
        *,
        phase: str = "",
        tick: int = 0,
        time_s: float | None = None,
        substep: int | None = None,
    ) -> dict[str, Any]:
        """Convert a :class:`CollisionCheckResult` into a JSON-serializable summary dictionary."""

        return collision_result_to_event_dict(
            result,
            rebound_enabled=self.rebound_enabled,
            phase=phase,
            tick=tick,
            time_s=time_s,
            substep=substep,
        )


__all__ = [
    "ArmCollisionMonitor",
    "ArmCollisionMonitorConfig",
    "CollisionMonitorError",
    "build_halted_collision_result",
    "collision_result_to_event_dict",
    "hold_arm_stopped",
]

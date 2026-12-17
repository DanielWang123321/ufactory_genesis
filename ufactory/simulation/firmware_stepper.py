"""Shared decoupled firmware-rate stepper for arm servo + autonomous end-effector actuators.

The arm trajectory/policy stream (default 50 Hz) is linearly interpolated onto
official UFACTORY firmware servo ticks (250 Hz without F/T sensor, 200 Hz with
F/T sensor), while end-effector actuators receive one-shot setpoint commands at
state transitions and step autonomously at each firmware tick.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ufactory.control import ERROR_NONE, STATE_READY

if TYPE_CHECKING:
    import torch

    from ufactory.simulation.collision_monitor import CollisionMonitorError
    from ufactory.simulation.joint_servo import JointServoDrive


def step_single_arm_firmware_subticks(
    scene: Any,
    robot: Any,
    arm_dof_idx: Sequence[int],
    *,
    q_prev: np.ndarray | Sequence[float] | None,
    q_target: np.ndarray | Sequence[float] | None,
    target_qd: np.ndarray | Sequence[float] | None = None,
    n_phys: int = 1,
    sim_dt: float,
    arm_servo: JointServoDrive | None = None,
    arm_controller: Any | None = None,
    arm_feedforward: bool = False,
    arm_step: Callable[[np.ndarray, np.ndarray | None, float], Any] | None = None,
    actuator_step: Callable[[float], Any] | None = None,
    post_step: Callable[[float], None] | None = None,
    scene_step: Callable[[], None] | None = None,
    arm_collision_monitor: Any | None = None,
    phase: str = "",
    tick: int = 0,
    on_collision_trigger: Callable[[Any, int, int, Any], None] | None = None,
) -> Any:
    """Advance one high-level control tick over ``n_phys`` single-arm firmware sub-ticks."""

    step_dt = float(sim_dt)
    if not math.isfinite(step_dt) or step_dt <= 0.0:
        raise ValueError("sim_dt must be finite and positive")
    steps = max(1, int(n_phys))
    q_tgt_arr = None if q_target is None else np.asarray(q_target, dtype=np.float64)
    q_prev_arr = q_tgt_arr if q_prev is None or q_tgt_arr is None else np.asarray(q_prev, dtype=np.float64)
    qd_arr = None if target_qd is None else np.asarray(target_qd, dtype=np.float64)
    step_fn = scene.step if scene_step is None else scene_step
    last_actuator_output: Any = None

    effective_ctrl = (
        arm_controller if arm_controller is not None else getattr(arm_collision_monitor, "arm_controller", None)
    )
    step_arm_servo_fn: Callable[..., Any] | None = None
    if arm_step is None and q_tgt_arr is not None:
        from ufactory.simulation.joint_servo import step_arm_servo

        step_arm_servo_fn = step_arm_servo
    collision_monitor_error_cls: type[CollisionMonitorError] | None = None
    if arm_collision_monitor is not None:
        from ufactory.simulation.collision_monitor import CollisionMonitorError as _CollisionMonitorError

        collision_monitor_error_cls = _CollisionMonitorError

    for sub_idx in range(1, steps + 1):
        if effective_ctrl is not None:
            err_code = int(getattr(effective_ctrl, "error_code", ERROR_NONE))
            ctrl_state = int(getattr(effective_ctrl, "state", STATE_READY))
            if err_code != ERROR_NONE or ctrl_state != STATE_READY:
                from ufactory.simulation.collision_monitor import (
                    CollisionMonitorError as _HaltedCollisionError,
                )
                from ufactory.simulation.collision_monitor import (
                    build_halted_collision_result,
                    hold_arm_stopped,
                )

                hold_arm_stopped(
                    robot,
                    arm_dof_idx,
                    arm_servo=arm_servo,
                    arm_controller=effective_ctrl,
                    arm_collision_monitor=arm_collision_monitor,
                )
                halted_res = build_halted_collision_result(effective_ctrl, arm_collision_monitor)
                raise _HaltedCollisionError(
                    halted_res,
                    phase=phase,
                    tick=tick,
                    substep=sub_idx - 1,
                    substeps_per_tick=steps,
                    substep_dt_s=step_dt,
                    last_actuator_output=last_actuator_output,
                )
        if q_tgt_arr is not None:
            assert q_prev_arr is not None
            if steps == 1:
                q_sub = q_tgt_arr
            else:
                alpha = float(sub_idx) / float(steps)
                q_sub = q_prev_arr + alpha * (q_tgt_arr - q_prev_arr)
            if arm_step is not None:
                arm_step(q_sub, qd_arr, step_dt)
            else:
                assert step_arm_servo_fn is not None
                step_arm_servo_fn(
                    robot,
                    arm_dof_idx,
                    q_sub,
                    dt_s=step_dt,
                    arm_servo=arm_servo,
                    target_qd=qd_arr,
                    arm_controller=arm_controller,
                    enable_feedforward=arm_feedforward,
                )
        if actuator_step is not None:
            last_actuator_output = actuator_step(step_dt)
        step_fn()
        if post_step is not None:
            post_step(step_dt)
        if arm_collision_monitor is not None:
            assert collision_monitor_error_cls is not None
            observe_kwargs: dict[str, Any] = {
                "dt_s": step_dt,
                "arm_servo": arm_servo,
                "arm_feedforward": arm_feedforward,
                "phase": phase,
                "tick": tick,
                "substep": sub_idx,
                "substeps_per_tick": steps,
                "substep_dt_s": step_dt,
            }
            if on_collision_trigger is not None:

                def _on_trigger(
                    res: Any,
                    _sub: int = sub_idx,
                    _steps: int = steps,
                    _out: Any = last_actuator_output,
                    _cb: Callable[[Any, int, int, Any], None] = on_collision_trigger,
                ) -> None:
                    _cb(res, _sub, _steps, _out)

                observe_kwargs["on_trigger"] = _on_trigger
            try:
                arm_collision_monitor.observe_and_raise(
                    scene,
                    **observe_kwargs,
                )
            except collision_monitor_error_cls as exc:
                if exc.substep is None:
                    exc.substep = sub_idx
                if exc.substeps_per_tick is None:
                    exc.substeps_per_tick = steps
                if exc.substep_dt_s is None:
                    exc.substep_dt_s = step_dt
                exc.last_actuator_output = last_actuator_output
                raise
    return last_actuator_output


def step_batched_arm_firmware_subticks(
    scene: Any,
    robot: Any,
    arm_dof_idx: Sequence[int],
    *,
    q_prev: torch.Tensor,
    q_target: torch.Tensor,
    target_qd: torch.Tensor | None = None,
    n_phys: int = 1,
    sim_dt: float,
    arm_servo: JointServoDrive | None = None,
    actuator_step: Callable[[float], Any] | None = None,
    update_visualizer: bool = True,
) -> Any:
    """Advance one batched RL control step over ``n_phys`` firmware sub-ticks."""

    step_dt = float(sim_dt)
    if not math.isfinite(step_dt) or step_dt <= 0.0:
        raise ValueError("sim_dt must be finite and positive")
    steps = max(1, int(n_phys))
    last_actuator_output: Any = None
    import torch

    for sub_idx in range(1, steps + 1):
        q_sub = q_target if steps == 1 else torch.lerp(q_prev, q_target, float(sub_idx) / float(steps))
        if arm_servo is not None:
            q_meas = robot.get_dofs_position(arm_dof_idx)
            qd_meas = robot.get_dofs_velocity(arm_dof_idx)
            out = arm_servo.step(q_sub, q_meas, qd_meas, dt_s=step_dt, target_qd=target_qd)
            arm_servo.apply(robot, arm_dof_idx, out)
        else:
            robot.control_dofs_position(q_sub, arm_dof_idx)
        if actuator_step is not None:
            last_actuator_output = actuator_step(step_dt)
        if update_visualizer and sub_idx == steps:
            scene.step()
        else:
            scene.step(update_visualizer=False)
    return last_actuator_output


__all__ = [
    "step_batched_arm_firmware_subticks",
    "step_single_arm_firmware_subticks",
]

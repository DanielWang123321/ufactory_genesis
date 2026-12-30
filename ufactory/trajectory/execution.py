"""Approved-only simulation and real execution application services."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Literal, TypeVar

import numpy as np

from ufactory.safety import ApprovedProgram, ArmState, ArmTransport, Clock, FaultClass, SafetyViolation, SystemClock
from ufactory.safety.gate import program_sha256
from ufactory.trajectory.segments import Program, Segment
from ufactory.types import FloatArray


@dataclass(frozen=True)
class ExecutionBindings:
    """Current runtime identities compared against the approval report."""

    robot_key: str
    serial_number: str
    config_sha256: str
    urdf_sha256: str
    calibration_sha256: str
    scene_sha256: str


@dataclass(frozen=True)
class ExecutionFault:
    fault_class: FaultClass
    message: str
    sample_index: int
    state_confirmed: bool
    cause: BaseException | None = None


@dataclass(frozen=True)
class ExecutionReport:
    completed: bool
    sent_samples: int
    minor_lateness_count: int
    max_lateness_ns: int
    fault: ExecutionFault | None = None
    warnings: tuple[str, ...] = ()


class ExecutionRejected(RuntimeError):
    """Approval, identity, or explicit confirmation was invalid."""


RuntimeMonitor = Callable[[FloatArray, str], SafetyViolation | None]
TickCallback = Callable[[Segment, int], None]


@dataclass(frozen=True)
class _Command:
    kind: Literal["joint", "cartesian", "gripper"]
    target: FloatArray
    stage: str
    segment: Segment
    tick_idx: int


def _commands(approved: ApprovedProgram) -> tuple[_Command, ...]:
    commands: list[_Command] = []
    for segment in approved.program.segments:
        samples, _ = segment.samples(approved.program.rate)
        stage = segment.label or segment.kind
        if segment.kind == "movej":
            kind: Literal["joint", "cartesian", "gripper"] = "joint"
        elif segment.kind == "movel":
            kind = "cartesian"
        else:
            kind = "gripper"
        for tick_idx, row in enumerate(samples):
            commands.append(_Command(kind, row.copy(), stage, segment, tick_idx))
    return tuple(commands)


def _validate_bindings(approved: ApprovedProgram, bindings: ExecutionBindings) -> None:
    report = approved.report
    current = {
        "program": program_sha256(approved.program),
        "robot": bindings.robot_key,
        "serial": bindings.serial_number,
        "config": bindings.config_sha256,
        "urdf": bindings.urdf_sha256,
        "calibration": bindings.calibration_sha256,
        "scene": bindings.scene_sha256,
    }
    expected = {
        "program": report.program_sha256,
        "robot": report.robot_key,
        "serial": approved.expected_serial_number,
        "config": report.config_sha256,
        "urdf": report.urdf_sha256,
        "calibration": report.calibration_sha256,
        "scene": report.scene_sha256,
    }
    changed = [name for name in expected if current[name] != expected[name]]
    if changed:
        raise ExecutionRejected(f"approval binding mismatch: {', '.join(changed)}")


def _confirm_fault_state(
    transport: ArmTransport,
    clock: Clock,
    fault_class: FaultClass,
    *,
    timeout_ns: int = 1_000_000_000,
) -> bool:
    expected_state = 3 if fault_class is FaultClass.PAUSE else 4
    try:
        rc = transport.pause() if fault_class is FaultClass.PAUSE else transport.stop()
    except Exception:
        return False
    if rc != 0:
        return False
    deadline = clock.monotonic_ns() + timeout_ns
    while clock.monotonic_ns() < deadline:
        try:
            state = transport.read_state()
        except Exception:
            state = None
        if state is not None and state.state_code == expected_state:
            return True
        clock.wait_until_ns(min(deadline, clock.monotonic_ns() + 10_000_000))
    return False


def _fault_report(
    transport: ArmTransport,
    clock: Clock,
    fault_class: FaultClass,
    message: str,
    *,
    sample_index: int,
    sent_samples: int,
    minor_lateness_count: int,
    max_lateness_ns: int,
    cause: BaseException | None = None,
) -> ExecutionReport:
    confirmed = _confirm_fault_state(transport, clock, fault_class)
    warnings: list[str] = []
    if not confirmed:
        try:
            transport.disconnect()
        except Exception:
            pass
        warnings.append(
            "controller did not confirm pause/stop within 1 s (stop/pause state unconfirmed); "
            "use the physical E-stop and inspect UFACTORY Studio"
        )
    return ExecutionReport(
        completed=False,
        sent_samples=sent_samples,
        minor_lateness_count=minor_lateness_count,
        max_lateness_ns=max_lateness_ns,
        fault=ExecutionFault(fault_class, message, sample_index, confirmed, cause=cause),
        warnings=tuple(warnings),
    )


def stop_with_fault_report(
    transport: ArmTransport,
    message: str,
    *,
    sample_index: int = 0,
    sent_samples: int = 0,
    cause: BaseException | None = None,
    clock: Clock | None = None,
) -> ExecutionReport:
    """Request a real-arm STOP and return a structured uncompleted ExecutionReport."""

    return _fault_report(
        transport,
        clock or SystemClock(),
        FaultClass.STOP,
        message,
        sample_index=sample_index,
        sent_samples=sent_samples,
        minor_lateness_count=0,
        max_lateness_ns=0,
        cause=cause,
    )


def _infer_expected_dof(approved: ApprovedProgram, commands: tuple[_Command, ...]) -> int | None:
    if approved.expected_dof is not None:
        return int(approved.expected_dof)
    for command in commands:
        if command.kind == "joint":
            return int(command.target.reshape(-1).size)
    return None


def _validate_command_contract(
    approved: ApprovedProgram,
    commands: tuple[_Command, ...],
    *,
    gripper_sender: Callable[[float], int] | None,
) -> None:
    if approved.report.executor == "servo_j" and any(command.kind == "cartesian" for command in commands):
        raise ExecutionRejected("servo_j approval cannot execute Cartesian (MoveL) commands")
    if any(command.kind == "gripper" for command in commands) and gripper_sender is None:
        raise ExecutionRejected("approved program contains gripper commands but no gripper_sender was provided")
    for command in commands:
        if command.kind != "cartesian":
            continue
        target = np.asarray(command.target, dtype=np.float64).reshape(-1)
        if target.size not in (3, 6, 7):
            raise ExecutionRejected(
                f"unsupported Cartesian target dimension {target.size}; expected 3 (xyz), 6 (xyz+rpy), or 7 (xyz+quat_xyzw)"
            )
        if target.size == 7 and np.all(np.isfinite(target)) and float(np.linalg.norm(target[3:7])) < 1e-12:
            raise ExecutionRejected("Cartesian quaternion target must have nonzero norm")


def _validate_feedback_state(
    state: ArmState,
    *,
    now_ns: int,
    expected_dof: int | None,
    feedback_stale_ns: int,
) -> tuple[FloatArray | None, str | None]:
    feedback_q = np.asarray(state.q_rad, dtype=np.float64).reshape(-1)
    if feedback_q.size == 0 or not np.all(np.isfinite(feedback_q)):
        return None, "feedback contains NaN or infinity"
    if expected_dof is not None and feedback_q.shape != (expected_dof,):
        return (
            None,
            f"feedback joint vector length {feedback_q.size} does not match expected dof {expected_dof}",
        )
    if state.monotonic_ns > now_ns or now_ns - state.monotonic_ns > feedback_stale_ns:
        return None, "feedback is stale or has an invalid timestamp"
    return feedback_q, None


def execute_real(
    approved: ApprovedProgram,
    *,
    transport: ArmTransport,
    bindings: ExecutionBindings,
    confirm_real: bool,
    clock: Clock | None = None,
    runtime_monitor: RuntimeMonitor | None = None,
    gripper_sender: Callable[[float], int] | None = None,
    on_tick: TickCallback | None = None,
    not_ready_codes: frozenset[int] = frozenset((1,)),
    max_joint_feedback_error_rad: float = 0.05,
) -> ExecutionReport:
    """Execute only an unchanged, identity-bound approved program.

    The scheduler never catches up with a burst.  After a minor miss the next
    deadline is reset to ``now + dt``.  No path in this function clears errors,
    warnings, or automatically resumes motion.

    ``on_tick`` runs after a successful send and runtime checks, before the
    period wait. Keep it non-blocking (e.g. ``AsyncMirrorBridge.on_tick``);
    exceptions become a STOP fault.
    """

    if not isinstance(approved, ApprovedProgram):
        raise TypeError("execute_real accepts ApprovedProgram only")
    if not confirm_real:
        raise ExecutionRejected("real motion requires explicit --confirm-real")
    _validate_bindings(approved, bindings)
    commands = _commands(approved)
    _validate_command_contract(approved, commands, gripper_sender=gripper_sender)
    expected_dof = _infer_expected_dof(approved, commands)
    policy = approved.safety_policy
    dt_ns = int(round(1_000_000_000.0 / approved.program.rate))
    minor_threshold_ns = int(round(dt_ns * float(policy.minor_lateness_ratio)))
    minor_limit_per_s = int(policy.minor_lateness_limit_per_s)
    feedback_stale_ns = int(round(dt_ns * float(policy.feedback_stale_periods)))

    timing = clock or SystemClock()
    try:
        initial = transport.read_state()
    except Exception as exc:
        return _fault_report(
            transport,
            timing,
            FaultClass.STOP,
            f"initial state read raised {type(exc).__name__}: {exc}",
            sample_index=0,
            sent_samples=0,
            minor_lateness_count=0,
            max_lateness_ns=0,
            cause=exc,
        )
    if initial.robot_key and initial.robot_key != bindings.robot_key:
        raise ExecutionRejected("transport robot model does not match approval")
    if initial.serial_number and initial.serial_number != bindings.serial_number:
        raise ExecutionRejected("transport serial number does not match approval")
    if initial.error_code != 0:
        raise ExecutionRejected(f"robot has an existing error: {initial.error_code}")
    if not initial.ready:
        raise ExecutionRejected("robot is not ready before motion enable")
    _initial_q, initial_error = _validate_feedback_state(
        initial,
        now_ns=timing.monotonic_ns(),
        expected_dof=expected_dof,
        feedback_stale_ns=feedback_stale_ns,
    )
    if initial_error is not None:
        return _fault_report(
            transport,
            timing,
            FaultClass.STOP,
            f"initial {initial_error}",
            sample_index=0,
            sent_samples=0,
            minor_lateness_count=0,
            max_lateness_ns=0,
        )

    minor_window: deque[int] = deque()
    sent = 0
    minor_total = 0
    max_lateness = 0
    deadline = timing.monotonic_ns() + dt_ns

    for index, command in enumerate(commands):
        if not np.all(np.isfinite(command.target)):
            return _fault_report(
                transport,
                timing,
                FaultClass.STOP,
                "non-finite approved command encountered",
                sample_index=index,
                sent_samples=sent,
                minor_lateness_count=minor_total,
                max_lateness_ns=max_lateness,
            )

        while True:
            try:
                if command.kind == "joint":
                    rc = transport.send_joint_target(command.target)
                elif command.kind == "cartesian":
                    rc = transport.send_cartesian_target(command.target)
                else:
                    assert gripper_sender is not None
                    rc = int(gripper_sender(float(command.target.reshape(-1)[0])))
            except Exception as exc:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.STOP,
                    f"SDK send raised {type(exc).__name__}: {exc}",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                    cause=exc,
                )
            now = timing.monotonic_ns()
            if rc == 0:
                break
            if rc not in not_ready_codes:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.STOP,
                    f"SDK send failed with code {rc}",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                )
            if now >= deadline:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.PAUSE,
                    "not-ready persisted until the current deadline",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                )
            timing.wait_until_ns(min(deadline, now + max(1, dt_ns // 20)))

        sent += 1
        try:
            state = transport.read_state()
        except Exception as exc:
            return _fault_report(
                transport,
                timing,
                FaultClass.STOP,
                f"feedback read raised {type(exc).__name__}: {exc}",
                sample_index=index,
                sent_samples=sent,
                minor_lateness_count=minor_total,
                max_lateness_ns=max_lateness,
                cause=exc,
            )
        now = timing.monotonic_ns()
        feedback_q, feedback_error_msg = _validate_feedback_state(
            state,
            now_ns=now,
            expected_dof=expected_dof,
            feedback_stale_ns=feedback_stale_ns,
        )
        if feedback_error_msg is not None or feedback_q is None:
            return _fault_report(
                transport,
                timing,
                FaultClass.STOP,
                feedback_error_msg or "invalid feedback state",
                sample_index=index,
                sent_samples=sent,
                minor_lateness_count=minor_total,
                max_lateness_ns=max_lateness,
            )
        if state.error_code != 0 or not state.ready:
            return _fault_report(
                transport,
                timing,
                FaultClass.STOP,
                f"robot feedback is not safe (error={state.error_code}, ready={state.ready})",
                sample_index=index,
                sent_samples=sent,
                minor_lateness_count=minor_total,
                max_lateness_ns=max_lateness,
            )
        if command.kind == "joint":
            if feedback_q.shape != command.target.shape:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.STOP,
                    f"joint feedback shape {feedback_q.shape} does not match command shape {command.target.shape}",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                )
            feedback_error = float(np.max(np.abs(feedback_q - command.target), initial=0.0))
            if feedback_error > max_joint_feedback_error_rad:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.STOP,
                    f"joint feedback error {feedback_error:.6g} rad exceeds {max_joint_feedback_error_rad:.6g} rad",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                )
        if runtime_monitor is not None:
            try:
                violation = runtime_monitor(feedback_q, command.stage)
            except Exception as exc:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.STOP,
                    f"runtime_monitor failed: {type(exc).__name__}: {exc}",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                    cause=exc,
                )
            if violation is not None:
                return _fault_report(
                    transport,
                    timing,
                    violation.fault_class,
                    violation.message,
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                )
        if on_tick is not None:
            try:
                on_tick(command.segment, command.tick_idx)
            except Exception as exc:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.STOP,
                    f"on_tick failed: {exc}",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                    cause=exc,
                )

        timing.wait_until_ns(deadline)
        now = timing.monotonic_ns()
        lateness = max(0, now - deadline)
        max_lateness = max(max_lateness, lateness)
        if lateness > dt_ns:
            return _fault_report(
                transport,
                timing,
                FaultClass.STOP,
                "scheduler missed more than one full control period",
                sample_index=index,
                sent_samples=sent,
                minor_lateness_count=minor_total,
                max_lateness_ns=max_lateness,
            )
        if lateness > minor_threshold_ns:
            minor_total += 1
            minor_window.append(now)
            cutoff = now - 1_000_000_000
            while minor_window and minor_window[0] < cutoff:
                minor_window.popleft()
            if len(minor_window) >= minor_limit_per_s:
                return _fault_report(
                    transport,
                    timing,
                    FaultClass.PAUSE,
                    f"{minor_limit_per_s} minor deadline misses occurred within one second",
                    sample_index=index,
                    sent_samples=sent,
                    minor_lateness_count=minor_total,
                    max_lateness_ns=max_lateness,
                )
            deadline = now + dt_ns
        else:
            deadline += dt_ns

    confirmed = _confirm_fault_state(transport, timing, FaultClass.PAUSE)
    warnings = (
        ()
        if confirmed
        else ("normal completion pause was not confirmed; use the physical E-stop and inspect UFACTORY Studio",)
    )
    if not confirmed:
        try:
            transport.disconnect()
        except Exception:
            pass
    return ExecutionReport(
        completed=confirmed,
        sent_samples=sent,
        minor_lateness_count=minor_total,
        max_lateness_ns=max_lateness,
        warnings=warnings,
    )


T = TypeVar("T")


def execute_sim(approved: ApprovedProgram, runner: Callable[[Program], T]) -> T:
    """Run an unchanged approved program through an injected simulator."""

    if not isinstance(approved, ApprovedProgram):
        raise TypeError("execute_sim accepts ApprovedProgram only")
    if program_sha256(approved.program) != approved.report.program_sha256:
        raise ExecutionRejected("program changed after trajectory check")
    return runner(approved.program)

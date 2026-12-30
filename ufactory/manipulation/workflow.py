"""Shared controller workflow for pick-place and packaging manipulation CLIs."""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ufactory.hardware import XArmTransport
from ufactory.kinematics import get_robot_sn, read_tcp_offset
from ufactory.manipulation.commands import (
    PrepositionPlan,
    connect,
    ensure_cartesian_program_start,
    ensure_program_start,
    model_and_hashes,
    plan_preposition_program,
    prepare_real_gripper_sender,
    prime_first_movej_sample,
    print_real_execution_summary,
    print_sdk_sim_failures,
    print_summary,
    print_trajectory_check_complete,
    print_trajectory_check_start,
    print_violation_summary,
    read_q,
    sdk_evidence_path,
    sdk_sim_feedback,
    shutdown_real_gripper,
    validate_robot_identity,
    write_json,
)
from ufactory.manipulation.tcp import check_controller_tcp_offset, resolve_tool_tcp_spec
from ufactory.safety import validate_sdk_simulation
from ufactory.safety.gate import program_sha256
from ufactory.trajectory.execution import ExecutionBindings, execute_real, stop_with_fault_report
from ufactory.trajectory.trajectory_check import create_safety_gate
from ufactory.types import FloatArray

_WORKFLOW_MODES = frozenset({"dry-run", "sdk-sim", "real"})


def real_gripper_error(config: Any, *, task_label: str) -> str | None:
    """Return an operator-facing error when a profile has no real gripper enabled."""

    if config.gripper is None or not config.gripper.real_command:
        return f"{config.robot.key} has no enabled real gripper; full real {task_label} is unsupported for this profile"
    return None


def _default_sdk_evidence_path(report: Path | None, default: Path) -> Path:
    return Path(sdk_evidence_path(report, default=default))


class RealMirrorSession(Protocol):
    """Lifecycle handle for optional ``--visual`` kinematic mirror during real runs."""

    @property
    def on_tick(self) -> Callable[..., Any] | None: ...

    def after_prime(self, program: Any) -> None: ...

    def hold_after_execution(self) -> None: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class CompiledManipulationProgram:
    """Task-specific compiled program and optional joint-space start target."""

    program: Any
    q_home: FloatArray | None = None


@dataclass(frozen=True)
class ManipulationWorkflowRequest:
    """Parameters governing a ``dry-run``, ``sdk-sim``, or ``real`` workflow run."""

    config: Any
    task_label: str
    mode: str
    executor: str
    ip: str | None
    calibration: Path | None
    report: Path | None
    default_sdk_evidence_path: Path
    confirm_real: bool = False
    visual: bool = False
    vacuum_hardware_version: int = 1
    missing_movej_message: str = "approved servo_j program has no MoveJ sample to prime MODE_SERVO"
    sdk_sim_post_sleep_s: float = 0.2
    max_start_drift_rad: float = 0.01


@dataclass(frozen=True)
class ManipulationWorkflowHooks:
    """Task builders and injectable controller operations for shared safety execution."""

    build_backends: Callable[[Any, Path], tuple[Any, Any]]
    compile_program: Callable[[Any, Any, Path, str | None], CompiledManipulationProgram]
    scene_sha256: Callable[[Any], str]
    home_xyz_m: Callable[[Any], FloatArray]
    start_mirror: Callable[[Any, Any, Path], RealMirrorSession] | None = None
    print_summary: Callable[[Any], None] = print_summary
    connect: Callable[[str], Any] = connect
    get_robot_sn: Callable[[Any], str] = get_robot_sn
    validate_robot_identity: Callable[[Any, Any, str], None] = validate_robot_identity
    model_and_hashes: Callable[[Any, Path | None, str | None], tuple[Path, str, str]] = model_and_hashes
    create_safety_gate: Callable[..., Any] = create_safety_gate
    print_trajectory_check_start: Callable[[Any, Any], None] = print_trajectory_check_start
    print_trajectory_check_complete: Callable[[Any], None] = print_trajectory_check_complete
    print_violation_summary: Callable[[Any, Path | None], None] = print_violation_summary
    write_json: Callable[[Path | None, Any], None] = write_json
    read_tcp_offset: Callable[[Any], FloatArray] = read_tcp_offset
    check_controller_tcp_offset: Callable[..., Any] = check_controller_tcp_offset
    resolve_tool_tcp_spec: Callable[[Any], Any] = resolve_tool_tcp_spec
    transport_factory: Callable[..., Any] = XArmTransport
    plan_preposition_program: Callable[..., PrepositionPlan] = plan_preposition_program
    ensure_program_start: Callable[..., FloatArray] = ensure_program_start
    ensure_cartesian_program_start: Callable[..., None] = ensure_cartesian_program_start
    sdk_sim_feedback: Callable[..., FloatArray] = sdk_sim_feedback
    validate_sdk_simulation: Callable[..., Any] = validate_sdk_simulation
    program_sha256: Callable[[Any], str] = program_sha256
    resolve_sdk_evidence_path: Callable[[Path | None, Path], Path] = _default_sdk_evidence_path
    print_sdk_sim_failures: Callable[[Any, Path | None], None] = print_sdk_sim_failures
    read_q: Callable[[Any, int], FloatArray] = read_q
    prime_first_movej_sample: Callable[..., None] = prime_first_movej_sample
    prepare_real_gripper_sender: Callable[..., tuple[list[float], Callable[[float], int] | None]] = (
        prepare_real_gripper_sender
    )
    execute_real: Callable[..., Any] = execute_real
    shutdown_real_gripper: Callable[..., int] = shutdown_real_gripper
    print_real_execution_summary: Callable[[Any], None] = print_real_execution_summary
    sleep: Callable[[float], None] = time.sleep


def _validate_request(request: ManipulationWorkflowRequest) -> None:
    if request.mode not in _WORKFLOW_MODES:
        raise ValueError(f"unsupported workflow mode: {request.mode}")
    if request.mode == "real":
        if not request.confirm_real:
            raise RuntimeError(f"real {request.task_label} motion requires --confirm-real")
        gripper_err = real_gripper_error(request.config, task_label=request.task_label)
        if gripper_err is not None:
            raise RuntimeError(gripper_err)
    if request.mode in {"sdk-sim", "real"}:
        if not request.ip:
            raise ValueError("--ip or XARM_IP is required for sdk-sim/real")
        if request.calibration is None:
            raise ValueError("--calibration is required for sdk-sim/real")


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def _stop_on_abort(transport: Any, cause: BaseException) -> Any | None:
    """Request and confirm a real-arm STOP during abnormal exit without masking ``cause``."""

    if not callable(getattr(transport, "stop", None)):
        return None
    message = (
        f"real execution aborted ({type(cause).__name__}: {cause})"
        if str(cause)
        else f"real execution aborted ({type(cause).__name__})"
    )
    try:
        return stop_with_fault_report(
            transport,
            message,
            sample_index=0,
            sent_samples=0,
            cause=cause,
        )
    except Exception:
        try:
            transport.stop()
        except Exception:
            pass
        return None


def _run_gripper_shutdown(
    hooks: ManipulationWorkflowHooks,
    arm: Any,
    gripper_config: Any,
    *,
    hardware_version: int,
) -> tuple[int, Exception | None]:
    """Run real end-effector shutdown and return ``(status_code, exception)`` without masking callers."""

    try:
        raw_code = hooks.shutdown_real_gripper(
            arm,
            gripper_config,
            hardware_version=hardware_version,
        )
        return int(raw_code), None
    except Exception as exc:
        return 1, exc


def _report_gripper_shutdown_issue(shutdown_code: int, shutdown_error: Exception | None) -> None:
    if shutdown_error is not None:
        print(
            f"warning=real gripper shutdown raised {type(shutdown_error).__name__}: {shutdown_error}; "
            "end-effector release state unconfirmed"
        )
    elif shutdown_code != 0:
        print(f"warning=real gripper shutdown failed with code {shutdown_code}; end-effector release state unconfirmed")


def _resolve_real_start_pose(
    request: ManipulationWorkflowRequest,
    hooks: ManipulationWorkflowHooks,
    *,
    transport: Any,
    q_home: FloatArray | None,
    preposition_plan: PrepositionPlan | None = None,
) -> FloatArray:
    config = request.config
    allow_preposition = bool(request.confirm_real) and (
        True if preposition_plan is None else bool(preposition_plan.required)
    )
    if request.executor == "servo_j":
        if q_home is None:
            raise RuntimeError("servo_j real workflow requires q_home from compiled program")
        extra_kwargs: dict[str, Any] = {}
        if preposition_plan is not None:
            if _accepts_kwarg(hooks.ensure_program_start, "expected_current_q"):
                extra_kwargs["expected_current_q"] = preposition_plan.measured_q
                extra_kwargs["max_drift_rad"] = request.max_start_drift_rad
            if preposition_plan.joint_speed_rad_s is not None and _accepts_kwarg(
                hooks.ensure_program_start, "speed_rad_s"
            ):
                extra_kwargs["speed_rad_s"] = preposition_plan.joint_speed_rad_s
            if preposition_plan.joint_mvacc_rad_s2 is not None and _accepts_kwarg(
                hooks.ensure_program_start, "mvacc_rad_s2"
            ):
                extra_kwargs["mvacc_rad_s2"] = preposition_plan.joint_mvacc_rad_s2
            if preposition_plan.joint_tolerance_rad is not None and _accepts_kwarg(
                hooks.ensure_program_start, "tolerance_rad"
            ):
                extra_kwargs["tolerance_rad"] = preposition_plan.joint_tolerance_rad
            if _accepts_kwarg(hooks.ensure_program_start, "preposition_plan"):
                extra_kwargs["preposition_plan"] = preposition_plan
        return hooks.ensure_program_start(
            transport,
            q_home,
            allow_preposition=allow_preposition,
            **extra_kwargs,
        )
    extra_kwargs = {}
    if preposition_plan is not None:
        if _accepts_kwarg(hooks.ensure_cartesian_program_start, "expected_current_q"):
            extra_kwargs["expected_current_q"] = preposition_plan.measured_q
            extra_kwargs["max_drift_rad"] = request.max_start_drift_rad
        if preposition_plan.cartesian_speed_mm_s is not None and _accepts_kwarg(
            hooks.ensure_cartesian_program_start, "speed_mm_s"
        ):
            extra_kwargs["speed_mm_s"] = preposition_plan.cartesian_speed_mm_s
        if preposition_plan.cartesian_mvacc_mm_s2 is not None and _accepts_kwarg(
            hooks.ensure_cartesian_program_start, "mvacc_mm_s2"
        ):
            extra_kwargs["mvacc_mm_s2"] = preposition_plan.cartesian_mvacc_mm_s2
        if preposition_plan.cartesian_tolerance_mm is not None and _accepts_kwarg(
            hooks.ensure_cartesian_program_start, "tolerance_mm"
        ):
            extra_kwargs["tolerance_mm"] = preposition_plan.cartesian_tolerance_mm
        if preposition_plan.orient_tolerance_rad is not None and _accepts_kwarg(
            hooks.ensure_cartesian_program_start, "orient_tolerance_rad"
        ):
            extra_kwargs["orient_tolerance_rad"] = preposition_plan.orient_tolerance_rad
        if _accepts_kwarg(hooks.ensure_cartesian_program_start, "preposition_plan"):
            extra_kwargs["preposition_plan"] = preposition_plan
    hooks.ensure_cartesian_program_start(
        transport,
        np.asarray(hooks.home_xyz_m(config), dtype=np.float64),
        allow_preposition=allow_preposition,
        **extra_kwargs,
    )
    start_q: FloatArray = transport.read_state().q_rad[: config.robot.dof].copy()
    return start_q


def _approve_and_execute_real(
    request: ManipulationWorkflowRequest,
    hooks: ManipulationWorkflowHooks,
    *,
    arm: Any,
    serial: str,
    transport: Any,
    gate: Any,
    program: Any,
    check_report: Any,
    evidence: Any,
    kinematics: Any,
    urdf: Path,
    urdf_hash: str,
    calibration_hash: str,
    scene_hash: str,
    q_home: FloatArray | None,
    expected_start_q: FloatArray,
    preposition_plan: PrepositionPlan | None,
    preposition_check: Any,
    on_preposition_error: Callable[[str], None] | None = None,
) -> int:
    # Defense in depth: verify explicit real confirmation immediately before approval.
    if not request.confirm_real:
        raise RuntimeError("real motion requires --confirm-real")
    if preposition_plan is not None and preposition_plan.program is not None and preposition_check is not None:
        if hooks.program_sha256(preposition_plan.program) != preposition_check.program_sha256:
            raise RuntimeError("preposition program changed after trajectory check")
    config = request.config
    approved = gate.approve(
        program,
        check_report,
        expected_serial_number=serial,
        sdk_evidence=evidence,
    )
    print(
        "[hardware] trajectory check and approval complete; --confirm-real permits start prepositioning",
        flush=True,
    )
    try:
        _resolve_real_start_pose(
            request,
            hooks,
            transport=transport,
            q_home=q_home,
            preposition_plan=preposition_plan,
        )
        if request.executor == "servo_cartesian" and preposition_plan is not None and preposition_plan.required:
            arrived_q = hooks.read_q(arm, config.robot.dof)
            if float(np.max(np.abs(arrived_q - expected_start_q))) > max(float(request.max_start_drift_rad), 0.02):
                raise RuntimeError("cannot prove SDK simulation and real run share the same physical start")
    except Exception as exc:
        if on_preposition_error is not None:
            on_preposition_error(str(exc))
        raise

    mirror_session: RealMirrorSession | None = None
    servo_active = False
    gripper_prepared = False
    try:
        if request.visual:
            if hooks.start_mirror is None:
                raise RuntimeError("visual mirror requested without start_mirror factory")
            mirror_session = hooks.start_mirror(approved, kinematics, urdf)

        transport.authorize_motion(mode=1)
        servo_active = True
        prime_kwargs: dict[str, Any] = {
            "executor": request.executor,
            "missing_message": request.missing_movej_message,
        }
        if _accepts_kwarg(hooks.prime_first_movej_sample, "stop_on_error"):
            prime_kwargs["stop_on_error"] = False
        try:
            hooks.prime_first_movej_sample(
                transport,
                approved.program,
                **prime_kwargs,
            )
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc) == request.missing_movej_message:
                raise
            servo_active = False
            execution = stop_with_fault_report(
                transport,
                f"servo prime failed ({type(exc).__name__}: {exc})",
                sample_index=0,
                sent_samples=0,
                cause=exc,
            )
            hooks.print_real_execution_summary(execution)
            return 1
        if mirror_session is not None:
            mirror_session.after_prime(approved.program)

        current_drive, gripper_sender = hooks.prepare_real_gripper_sender(
            arm,
            transport,
            config.gripper,
            hardware_version=int(request.vacuum_hardware_version),
        )
        gripper_prepared = True
        switch_ctx = (
            kinematics.sync_hardware_switches(arm)
            if request.executor == "servo_cartesian"
            and callable(getattr(kinematics, "sync_hardware_switches", None))
            and callable(getattr(arm, "set_allow_approx_motion", None))
            else nullcontext()
        )
        with switch_ctx:
            execution = hooks.execute_real(
                approved,
                transport=transport,
                bindings=ExecutionBindings(
                    robot_key=config.robot.key,
                    serial_number=serial,
                    config_sha256=config.sha256,
                    urdf_sha256=urdf_hash,
                    calibration_sha256=calibration_hash,
                    scene_sha256=scene_hash,
                ),
                confirm_real=True,
                runtime_monitor=lambda q, stage: gate.runtime_monitor(
                    q,
                    stage,
                    gripper_drive=current_drive[0],
                    include_collision=False,
                ),
                gripper_sender=gripper_sender,
                on_tick=mirror_session.on_tick if mirror_session is not None else None,
                not_ready_codes=frozenset((9,)),
            )
        servo_active = False
        shutdown_code, shutdown_error = _run_gripper_shutdown(
            hooks,
            arm,
            config.gripper,
            hardware_version=int(request.vacuum_hardware_version),
        )
        gripper_prepared = False
        hooks.print_real_execution_summary(execution)
        _report_gripper_shutdown_issue(shutdown_code, shutdown_error)
        if mirror_session is not None:
            mirror_session.hold_after_execution()
        return 0 if (execution.completed and shutdown_error is None and shutdown_code == 0) else 1
    except BaseException as exc:
        if servo_active:
            servo_active = False
            stop_report = _stop_on_abort(transport, exc)
            if stop_report is not None:
                hooks.print_real_execution_summary(stop_report)
        if gripper_prepared:
            gripper_prepared = False
            shutdown_code, shutdown_error = _run_gripper_shutdown(
                hooks,
                arm,
                config.gripper,
                hardware_version=int(request.vacuum_hardware_version),
            )
            _report_gripper_shutdown_issue(shutdown_code, shutdown_error)
        raise
    finally:
        if mirror_session is not None:
            mirror_session.close()


def run_manipulation_workflow(
    request: ManipulationWorkflowRequest,
    hooks: ManipulationWorkflowHooks,
) -> int:
    """Execute the shared connect → trajectory check → TCP → SDK sim → approve → real pipeline."""

    _validate_request(request)
    config = request.config
    hooks.print_summary(config)

    arm: Any = None
    serial: str | None = None
    check_report: Any = None
    report_payload: dict[str, Any] | None = None
    report_written = False

    def _record_preposition_failure(reason: str) -> None:
        if report_payload is not None:
            report_payload["passed"] = False
            preposition_info = report_payload.get("preposition")
            if isinstance(preposition_info, dict):
                preposition_info["passed"] = False
                preposition_info["error"] = reason
            else:
                report_payload["preposition"] = {"passed": False, "error": reason}
            hooks.write_json(request.report, report_payload)

    try:
        if request.mode in {"sdk-sim", "real"}:
            assert request.ip is not None
            arm = hooks.connect(request.ip)
            serial = hooks.get_robot_sn(arm)
            hooks.validate_robot_identity(arm, config, serial)
            print(
                "[hardware] identity verified; motion remains disabled until trajectory_check PASS",
                flush=True,
            )

        urdf, urdf_hash, calibration_hash = hooks.model_and_hashes(config, request.calibration, serial)
        kinematics, collision = hooks.build_backends(config, urdf)
        compiled = hooks.compile_program(config, kinematics, urdf, serial)
        program = compiled.program
        q_home = compiled.q_home
        scene_hash = hooks.scene_sha256(config)
        gate = hooks.create_safety_gate(
            config,
            kinematics=kinematics,
            collision=collision,
            calibration_sha256=calibration_hash,
            scene_sha256=scene_hash,
            urdf_path=urdf,
        )
        hooks.print_trajectory_check_start(program, config)
        check_report = gate.check_trajectory(program, executor=request.executor)
        print(f"program_sha256={check_report.program_sha256}")
        print(f"trajectory_check={'PASS' if check_report.passed else 'FAIL'}")
        hooks.print_trajectory_check_complete(check_report)
        if not check_report.passed:
            hooks.write_json(request.report, check_report.to_dict())
            report_written = True
            hooks.print_violation_summary(check_report, request.report)
            return 1
        if request.mode == "dry-run":
            hooks.write_json(request.report, check_report.to_dict())
            report_written = True
            return 0
        if request.mode == "sdk-sim":
            hooks.write_json(request.report, check_report.to_dict())
            report_written = True

        assert arm is not None and serial is not None
        # Read once so SDK simulation and real execution share the exact same TCP conversion.
        tcp_offset = hooks.read_tcp_offset(arm)
        print(f"[hardware] controller tcp_offset={tcp_offset.tolist()} (xyz mm, rpy rad)", flush=True)
        hooks.check_controller_tcp_offset(
            tcp_offset,
            hooks.resolve_tool_tcp_spec(config).tcp_offset_mm_deg,
            mode=request.mode,
        )
        transport = hooks.transport_factory(
            arm,
            robot_key=config.robot.key,
            serial_number=serial,
            tcp_offset=tcp_offset,
        )

        shadow: Any = None
        stages: Any = None
        shadow_drives: Any = None

        def _extract_shadow(target_program: Any) -> tuple[FloatArray, tuple[str, ...], FloatArray | None]:
            shadow_tl_fn = getattr(gate, "shadow_timeline", None)
            if callable(shadow_tl_fn):
                tl = shadow_tl_fn(target_program)
                drives = tl.gripper_drive if bool(getattr(tl, "has_actuated_gripper", False)) else None
                return tl.q_rad, tl.stages, drives
            q_stream, stgs = gate.shadow_joint_stream(target_program)
            return q_stream, stgs, None

        preposition_plan: PrepositionPlan | None = None
        preposition_check: Any = None
        if request.mode == "sdk-sim":
            shadow, stages, shadow_drives = _extract_shadow(program)
            start_q: FloatArray = shadow[0].copy()
        else:
            home_xyz = np.asarray(hooks.home_xyz_m(config), dtype=np.float64)
            preposition_plan = hooks.plan_preposition_program(
                transport,
                config=config,
                kinematics=kinematics,
                main_program=program,
                executor=request.executor,
                q_home=q_home,
                home_xyz_m=home_xyz,
            )
            if preposition_plan.program is not None:
                preposition_check = gate.check_trajectory(preposition_plan.program, executor=request.executor)
                if preposition_check.passed and request.executor == "servo_cartesian":
                    prep_shadow, _ = gate.shadow_joint_stream(preposition_plan.program)
                    start_q = prep_shadow[-1].copy()
                else:
                    start_q = np.asarray(preposition_plan.expected_start_q, dtype=np.float64).copy()
            else:
                start_q = np.asarray(preposition_plan.expected_start_q, dtype=np.float64).copy()

            preposition_passed = True if preposition_check is None else bool(preposition_check.passed)
            report_payload = dict(check_report.to_dict())
            report_payload["passed"] = bool(check_report.passed and preposition_passed)
            report_payload["preposition"] = {
                "required": bool(preposition_plan.required),
                "executor": request.executor,
                "measured_q_rad": np.asarray(preposition_plan.measured_q, dtype=np.float64).tolist(),
                "target_q_rad": (
                    None
                    if preposition_plan.target_q is None
                    else np.asarray(preposition_plan.target_q, dtype=np.float64).tolist()
                ),
                "target_flange_xyz_m": (
                    None
                    if preposition_plan.target_flange_xyz_m is None
                    else np.asarray(preposition_plan.target_flange_xyz_m, dtype=np.float64).tolist()
                ),
                "joint_speed_rad_s": preposition_plan.joint_speed_rad_s,
                "joint_mvacc_rad_s2": preposition_plan.joint_mvacc_rad_s2,
                "cartesian_speed_mm_s": preposition_plan.cartesian_speed_mm_s,
                "cartesian_mvacc_mm_s2": preposition_plan.cartesian_mvacc_mm_s2,
                "program_sha256": None if preposition_check is None else preposition_check.program_sha256,
                "passed": preposition_passed,
                "trajectory_check": None if preposition_check is None else preposition_check.to_dict(),
            }
            hooks.write_json(request.report, report_payload)
            report_written = True
            if preposition_check is not None:
                print(f"preposition_program_sha256={preposition_check.program_sha256}")
                print(f"preposition_check={'PASS' if preposition_check.passed else 'FAIL'}")
                if not preposition_check.passed:
                    hooks.print_violation_summary(preposition_check, request.report)
                    return 1

        evidence: Any = None
        if request.executor == "servo_cartesian" or request.mode == "sdk-sim":
            if shadow is None or stages is None:
                shadow, stages, shadow_drives = _extract_shadow(program)
            firmware = hooks.sdk_sim_feedback(
                arm,
                program,
                config,
                start_q,
                tcp_offset=tcp_offset,
                allow_approx_motion=config.motion.allow_approx_motion,
            )
            sdk_val_kwargs: dict[str, Any] = {}
            if _accepts_kwarg(hooks.validate_sdk_simulation, "gripper_drives"):
                sdk_val_kwargs["gripper_drives"] = shadow_drives
            evidence = hooks.validate_sdk_simulation(
                robot_key=config.robot.key,
                serial_number=serial,
                program_sha256=hooks.program_sha256(program),
                config_sha256=config.sha256,
                shadow_joint_stream_rad=shadow,
                firmware_joint_stream_rad=firmware,
                stages=stages,
                policy=config.safety,
                kinematics=kinematics,
                collision=collision,
                allowed_collision=gate.collision_allowed,
                joint_lower_rad=gate.joint_lower_rad,
                joint_upper_rad=gate.joint_upper_rad,
                **sdk_val_kwargs,
            )
            evidence_path = hooks.resolve_sdk_evidence_path(
                request.report,
                request.default_sdk_evidence_path,
            )
            hooks.write_json(evidence_path, asdict(evidence))
            print(f"sdk_sim={'PASS' if evidence.passed else 'FAIL'}")
            if not evidence.passed:
                hooks.print_sdk_sim_failures(evidence, evidence_path)
                return 1
            if request.mode == "sdk-sim":
                return 0
            hooks.sleep(request.sdk_sim_post_sleep_s)
            physical_q = hooks.read_q(arm, config.robot.dof)
            assert preposition_plan is not None
            if float(np.max(np.abs(physical_q - preposition_plan.measured_q))) > request.max_start_drift_rad:
                msg = "cannot prove SDK simulation and real run share the same physical start"
                _record_preposition_failure(msg)
                raise RuntimeError(msg)

        if request.mode == "real" and request.executor == "servo_j":
            assert preposition_plan is not None
            raw_q = np.asarray(transport.read_state().q_rad, dtype=np.float64).reshape(-1)
            if raw_q.size < config.robot.dof or not np.all(np.isfinite(raw_q[: config.robot.dof])):
                msg = "invalid joint feedback before program start"
                _record_preposition_failure(msg)
                raise RuntimeError(msg)
            drift = float(np.max(np.abs(raw_q[: config.robot.dof] - preposition_plan.measured_q)))
            if drift > float(request.max_start_drift_rad):
                msg = "robot moved after preposition trajectory check; cannot prove checked start matches real run"
                _record_preposition_failure(msg)
                raise RuntimeError(msg)

        return _approve_and_execute_real(
            request,
            hooks,
            arm=arm,
            serial=serial,
            transport=transport,
            gate=gate,
            program=program,
            check_report=check_report,
            evidence=evidence,
            kinematics=kinematics,
            urdf=urdf,
            urdf_hash=urdf_hash,
            calibration_hash=calibration_hash,
            scene_hash=scene_hash,
            q_home=q_home,
            expected_start_q=start_q,
            preposition_plan=preposition_plan,
            preposition_check=preposition_check,
            on_preposition_error=_record_preposition_failure,
        )
    except BaseException:
        if check_report is not None and not report_written:
            hooks.write_json(request.report, check_report.to_dict())
        raise
    finally:
        if arm is not None and getattr(arm, "connected", False):
            arm.disconnect()


__all__ = [
    "CompiledManipulationProgram",
    "ManipulationWorkflowHooks",
    "ManipulationWorkflowRequest",
    "PrepositionPlan",
    "RealMirrorSession",
    "real_gripper_error",
    "run_manipulation_workflow",
]

"""Shared controller task runner for pick-place and packaging manipulation CLIs."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ufactory.hardware import XArmDriver
from ufactory.kinematics import get_robot_sn, read_tcp_offset
from ufactory.manipulation.commands import (
    PrepositionPlan,
    connect,
    ensure_cartesian_program_start,
    ensure_program_start,
    plan_preposition_program,
    prepare_real_gripper_sender,
    prime_first_movej_sample,
    print_failure_summary,
    print_real_execution_summary,
    print_sdk_sim_failures,
    print_summary,
    print_trajectory_check_complete,
    print_trajectory_check_start,
    read_q,
    resolve_model_urdf,
    sdk_report_path,
    sdk_sim_feedback,
    shutdown_real_gripper,
    validate_robot_identity,
    write_json,
)
from ufactory.manipulation.tcp import check_controller_tcp_offset, resolve_tool_tcp_spec
from ufactory.safety import validate_sdk_simulation
from ufactory.trajectory.execution import ExecutionBindings, execute_real, stop_with_fault_report
from ufactory.trajectory.trajectory_check import create_safety_checker
from ufactory.types import FloatArray

_TASK_MODES = frozenset({"dry-run", "sdk-sim", "real"})


def real_gripper_error(config: Any, *, task_label: str) -> str | None:
    """Return an operator-facing error when a profile has no real gripper enabled."""

    if config.gripper is None or not config.gripper.real_command:
        return f"{config.robot.key} has no enabled real gripper; full real {task_label} is unsupported for this profile"
    return None


class RealMirrorViewer(Protocol):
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
class TaskOptions:
    """Parameters governing a ``dry-run``, ``sdk-sim``, or ``real`` manipulation run."""

    config: Any
    task_label: str
    mode: str
    executor: str
    ip: str | None
    calibration: Path | None
    report: Path | None
    default_sdk_report_path: Path
    confirm_real: bool = False
    visual: bool = False
    vacuum_hardware_version: int = 1
    missing_movej_message: str = "checked servo_j program has no MoveJ sample to prime MODE_SERVO"
    sdk_sim_post_sleep_s: float = 0.2
    max_start_drift_rad: float = 0.01


@dataclass(frozen=True)
class TaskCallbacks:
    """Task-specific builders and optional live mirror factory for manipulation runs."""

    build_backends: Callable[[Any, Path], tuple[Any, Any]]
    compile_program: Callable[[Any, Any, Path, str | None], CompiledManipulationProgram]
    home_xyz_m: Callable[[Any], FloatArray]
    start_mirror: Callable[[Any, Any, Path], RealMirrorViewer] | None = None


def _validate_options(options: TaskOptions) -> None:
    if options.mode not in _TASK_MODES:
        raise ValueError(f"unsupported task mode: {options.mode}")
    if options.mode == "real":
        if not options.confirm_real:
            raise RuntimeError(f"real {options.task_label} motion requires --confirm-real")
        gripper_err = real_gripper_error(options.config, task_label=options.task_label)
        if gripper_err is not None:
            raise RuntimeError(gripper_err)
    if options.mode in {"sdk-sim", "real"}:
        if not options.ip:
            raise ValueError("--ip or XARM_IP is required for sdk-sim/real")
        if options.calibration is None:
            raise ValueError("--calibration is required for sdk-sim/real")


def _stop_on_abort(driver: Any, cause: BaseException) -> Any | None:
    """Request and confirm a real-arm STOP during abnormal exit without masking ``cause``."""

    if not callable(getattr(driver, "stop", None)):
        return None
    message = (
        f"real execution aborted ({type(cause).__name__}: {cause})"
        if str(cause)
        else f"real execution aborted ({type(cause).__name__})"
    )
    try:
        return stop_with_fault_report(
            driver,
            message,
            sample_index=0,
            sent_samples=0,
            cause=cause,
        )
    except Exception:
        try:
            driver.stop()
        except Exception:
            pass
        return None


def _run_gripper_shutdown(
    arm: Any,
    gripper_config: Any,
    *,
    hardware_version: int,
) -> tuple[int, Exception | None]:
    """Run real end-effector shutdown and return ``(status_code, exception)`` without masking callers."""

    try:
        raw_code = shutdown_real_gripper(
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
    options: TaskOptions,
    callbacks: TaskCallbacks,
    *,
    driver: Any,
    q_home: FloatArray | None,
    preposition_plan: PrepositionPlan | None = None,
) -> FloatArray:
    config = options.config
    allow_preposition = bool(options.confirm_real) and (
        True if preposition_plan is None else bool(preposition_plan.required)
    )
    if options.executor == "servo_j":
        if q_home is None:
            raise RuntimeError("servo_j real task requires q_home from compiled program")
        extra_kwargs: dict[str, Any] = {}
        if preposition_plan is not None:
            extra_kwargs["expected_current_q"] = preposition_plan.measured_q
            extra_kwargs["max_drift_rad"] = options.max_start_drift_rad
            if preposition_plan.joint_speed_rad_s is not None:
                extra_kwargs["speed_rad_s"] = preposition_plan.joint_speed_rad_s
            if preposition_plan.joint_mvacc_rad_s2 is not None:
                extra_kwargs["mvacc_rad_s2"] = preposition_plan.joint_mvacc_rad_s2
            if preposition_plan.joint_tolerance_rad is not None:
                extra_kwargs["tolerance_rad"] = preposition_plan.joint_tolerance_rad
            extra_kwargs["preposition_plan"] = preposition_plan
        return ensure_program_start(
            driver,
            q_home,
            allow_preposition=allow_preposition,
            **extra_kwargs,
        )
    extra_kwargs = {}
    if preposition_plan is not None:
        extra_kwargs["expected_current_q"] = preposition_plan.measured_q
        extra_kwargs["max_drift_rad"] = options.max_start_drift_rad
        if preposition_plan.cartesian_speed_mm_s is not None:
            extra_kwargs["speed_mm_s"] = preposition_plan.cartesian_speed_mm_s
        if preposition_plan.cartesian_mvacc_mm_s2 is not None:
            extra_kwargs["mvacc_mm_s2"] = preposition_plan.cartesian_mvacc_mm_s2
        if preposition_plan.cartesian_tolerance_mm is not None:
            extra_kwargs["tolerance_mm"] = preposition_plan.cartesian_tolerance_mm
        if preposition_plan.orient_tolerance_rad is not None:
            extra_kwargs["orient_tolerance_rad"] = preposition_plan.orient_tolerance_rad
        extra_kwargs["preposition_plan"] = preposition_plan
    ensure_cartesian_program_start(
        driver,
        np.asarray(callbacks.home_xyz_m(config), dtype=np.float64),
        allow_preposition=allow_preposition,
        **extra_kwargs,
    )
    start_q: FloatArray = driver.read_state().q_rad[: config.robot.dof].copy()
    return start_q


def _prepare_and_execute_real(
    options: TaskOptions,
    callbacks: TaskCallbacks,
    *,
    arm: Any,
    serial: str,
    driver: Any,
    checker: Any,
    program: Any,
    check_report: Any,
    sdk_report: Any,
    kinematics: Any,
    urdf: Path,
    q_home: FloatArray | None,
    expected_start_q: FloatArray,
    preposition_plan: PrepositionPlan | None,
    on_preposition_error: Callable[[str], None] | None = None,
) -> int:
    # Defense in depth: verify explicit real confirmation immediately before preparing real execution.
    if not options.confirm_real:
        raise RuntimeError("real motion requires --confirm-real")
    config = options.config
    checked = checker.prepare_real(
        program,
        check_report,
        expected_serial_number=serial,
        sdk_report=sdk_report,
    )
    print(
        "[hardware] trajectory check complete; --confirm-real permits start prepositioning",
        flush=True,
    )
    try:
        _resolve_real_start_pose(
            options,
            callbacks,
            driver=driver,
            q_home=q_home,
            preposition_plan=preposition_plan,
        )
        if options.executor == "servo_cartesian" and preposition_plan is not None and preposition_plan.required:
            arrived_q = read_q(arm, config.robot.dof)
            if float(np.max(np.abs(arrived_q - expected_start_q))) > max(float(options.max_start_drift_rad), 0.02):
                raise RuntimeError("cannot prove SDK simulation and real run share the same physical start")
    except Exception as exc:
        if on_preposition_error is not None:
            on_preposition_error(str(exc))
        raise

    mirror_viewer: RealMirrorViewer | None = None
    servo_active = False
    gripper_prepared = False
    try:
        if options.visual:
            if callbacks.start_mirror is None:
                raise RuntimeError("visual mirror requested without start_mirror factory")
            mirror_viewer = callbacks.start_mirror(checked, kinematics, urdf)

        driver.authorize_motion(mode=1)
        servo_active = True
        try:
            prime_first_movej_sample(
                driver,
                checked.program,
                executor=options.executor,
                missing_message=options.missing_movej_message,
                stop_on_error=False,
            )
        except Exception as exc:
            if isinstance(exc, RuntimeError) and str(exc) == options.missing_movej_message:
                raise
            servo_active = False
            execution = stop_with_fault_report(
                driver,
                f"servo prime failed ({type(exc).__name__}: {exc})",
                sample_index=0,
                sent_samples=0,
                cause=exc,
            )
            print_real_execution_summary(execution)
            return 1
        if mirror_viewer is not None:
            mirror_viewer.after_prime(checked.program)

        current_drive, gripper_sender = prepare_real_gripper_sender(
            arm,
            driver,
            config.gripper,
            hardware_version=int(options.vacuum_hardware_version),
        )
        gripper_prepared = True
        switch_ctx = (
            kinematics.sync_hardware_switches(arm)
            if options.executor == "servo_cartesian"
            and callable(getattr(kinematics, "sync_hardware_switches", None))
            and callable(getattr(arm, "set_allow_approx_motion", None))
            else nullcontext()
        )
        with switch_ctx:
            execution = execute_real(
                checked,
                driver=driver,
                bindings=ExecutionBindings(
                    robot_key=config.robot.key,
                    serial_number=serial,
                ),
                confirm_real=True,
                check_tracking_step=lambda q, stage: checker.check_tracking_step(
                    q,
                    stage,
                    gripper_drive=current_drive[0],
                    include_collision=False,
                ),
                gripper_sender=gripper_sender,
                on_tick=mirror_viewer.on_tick if mirror_viewer is not None else None,
                not_ready_codes=frozenset((9,)),
            )
        servo_active = False
        shutdown_code, shutdown_error = _run_gripper_shutdown(
            arm,
            config.gripper,
            hardware_version=int(options.vacuum_hardware_version),
        )
        gripper_prepared = False
        print_real_execution_summary(execution)
        _report_gripper_shutdown_issue(shutdown_code, shutdown_error)
        if mirror_viewer is not None:
            mirror_viewer.hold_after_execution()
        return 0 if (execution.completed and shutdown_error is None and shutdown_code == 0) else 1
    except BaseException as exc:
        if servo_active:
            servo_active = False
            stop_report = _stop_on_abort(driver, exc)
            if stop_report is not None:
                print_real_execution_summary(stop_report)
        if gripper_prepared:
            gripper_prepared = False
            shutdown_code, shutdown_error = _run_gripper_shutdown(
                arm,
                config.gripper,
                hardware_version=int(options.vacuum_hardware_version),
            )
            _report_gripper_shutdown_issue(shutdown_code, shutdown_error)
        raise
    finally:
        if mirror_viewer is not None:
            mirror_viewer.close()


def run_manipulation_task(
    options: TaskOptions,
    callbacks: TaskCallbacks,
) -> int:
    """Execute the shared connect → trajectory check → TCP → SDK sim → real pipeline."""

    _validate_options(options)
    config = options.config
    print_summary(config)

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
            write_json(options.report, report_payload)

    try:
        if options.mode in {"sdk-sim", "real"}:
            assert options.ip is not None
            arm = connect(options.ip)
            serial = get_robot_sn(arm)
            validate_robot_identity(arm, config, serial)
            print(
                "[hardware] identity verified; motion remains disabled until trajectory_check PASS",
                flush=True,
            )

        urdf = resolve_model_urdf(config, options.calibration, serial)
        kinematics, collision = callbacks.build_backends(config, urdf)
        compiled = callbacks.compile_program(config, kinematics, urdf, serial)
        program = compiled.program
        q_home = compiled.q_home
        checker = create_safety_checker(
            config,
            kinematics=kinematics,
            collision=collision,
            urdf_path=urdf,
        )
        print_trajectory_check_start(program, config)
        check_report = checker.check_trajectory(program, executor=options.executor)
        print(f"trajectory_check={'PASS' if check_report.passed else 'FAIL'}")
        print_trajectory_check_complete(check_report)
        if not check_report.passed:
            write_json(options.report, check_report.to_dict())
            report_written = True
            print_failure_summary(check_report, options.report)
            return 1
        if options.mode == "dry-run":
            write_json(options.report, check_report.to_dict())
            report_written = True
            return 0
        if options.mode == "sdk-sim":
            write_json(options.report, check_report.to_dict())
            report_written = True

        assert arm is not None and serial is not None
        # Read once so SDK simulation and real execution share the exact same TCP conversion.
        tcp_offset = read_tcp_offset(arm)
        print(f"[hardware] controller tcp_offset={tcp_offset.tolist()} (xyz mm, rpy rad)", flush=True)
        check_controller_tcp_offset(
            tcp_offset,
            resolve_tool_tcp_spec(config).tcp_offset_mm_deg,
            mode=options.mode,
        )
        driver = XArmDriver(
            arm,
            robot_key=config.robot.key,
            serial_number=serial,
            tcp_offset=tcp_offset,
        )

        shadow: Any = None
        stages: Any = None
        shadow_drives: Any = None

        def _extract_shadow(target_program: Any) -> tuple[FloatArray, tuple[str, ...], FloatArray | None]:
            shadow_tl_fn = getattr(checker, "shadow_timeline", None)
            if callable(shadow_tl_fn):
                tl = shadow_tl_fn(target_program)
                drives = tl.gripper_drive if bool(getattr(tl, "has_actuated_gripper", False)) else None
                return tl.q_rad, tl.stages, drives
            q_stream, stgs = checker.shadow_joint_stream(target_program)
            return q_stream, stgs, None

        preposition_plan: PrepositionPlan | None = None
        preposition_check: Any = None
        if options.mode == "sdk-sim":
            shadow, stages, shadow_drives = _extract_shadow(program)
            start_q: FloatArray = shadow[0].copy()
        else:
            home_xyz = np.asarray(callbacks.home_xyz_m(config), dtype=np.float64)
            preposition_plan = plan_preposition_program(
                driver,
                config=config,
                kinematics=kinematics,
                main_program=program,
                executor=options.executor,
                q_home=q_home,
                home_xyz_m=home_xyz,
            )
            if preposition_plan.program is not None:
                preposition_check = checker.check_trajectory(preposition_plan.program, executor=options.executor)
                if preposition_check.passed and options.executor == "servo_cartesian":
                    prep_shadow, _ = checker.shadow_joint_stream(preposition_plan.program)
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
                "executor": options.executor,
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
                "passed": preposition_passed,
                "trajectory_check": None if preposition_check is None else preposition_check.to_dict(),
            }
            write_json(options.report, report_payload)
            report_written = True
            if preposition_check is not None:
                print(f"preposition_check={'PASS' if preposition_check.passed else 'FAIL'}")
                if not preposition_check.passed:
                    print_failure_summary(preposition_check, options.report)
                    return 1

        sdk_report: Any = None
        if options.executor == "servo_cartesian" or options.mode == "sdk-sim":
            if shadow is None or stages is None:
                shadow, stages, shadow_drives = _extract_shadow(program)
            firmware = sdk_sim_feedback(
                arm,
                program,
                config,
                start_q,
                tcp_offset=tcp_offset,
                allow_approx_motion=config.motion.allow_approx_motion,
            )
            sdk_report = validate_sdk_simulation(
                robot_key=config.robot.key,
                serial_number=serial,
                shadow_joint_stream_rad=shadow,
                firmware_joint_stream_rad=firmware,
                stages=stages,
                limits=config.safety,
                kinematics=kinematics,
                collision=collision,
                allowed_collision=checker.collision_allowed,
                joint_lower_rad=checker.joint_lower_rad,
                joint_upper_rad=checker.joint_upper_rad,
                gripper_drives=shadow_drives,
            )
            sdk_path = Path(
                sdk_report_path(
                    options.report,
                    default=options.default_sdk_report_path,
                )
            )
            write_json(sdk_path, asdict(sdk_report))
            print(f"sdk_sim={'PASS' if sdk_report.passed else 'FAIL'}")
            if not sdk_report.passed:
                print_sdk_sim_failures(sdk_report, sdk_path)
                return 1
            if options.mode == "sdk-sim":
                return 0
            time.sleep(options.sdk_sim_post_sleep_s)
            physical_q = read_q(arm, config.robot.dof)
            assert preposition_plan is not None
            if float(np.max(np.abs(physical_q - preposition_plan.measured_q))) > options.max_start_drift_rad:
                msg = "cannot prove SDK simulation and real run share the same physical start"
                _record_preposition_failure(msg)
                raise RuntimeError(msg)

        if options.mode == "real" and options.executor == "servo_j":
            assert preposition_plan is not None
            raw_q = np.asarray(driver.read_state().q_rad, dtype=np.float64).reshape(-1)
            if raw_q.size < config.robot.dof or not np.all(np.isfinite(raw_q[: config.robot.dof])):
                msg = "invalid joint feedback before program start"
                _record_preposition_failure(msg)
                raise RuntimeError(msg)
            drift = float(np.max(np.abs(raw_q[: config.robot.dof] - preposition_plan.measured_q)))
            if drift > float(options.max_start_drift_rad):
                msg = "robot moved after preposition trajectory check; cannot prove checked start matches real run"
                _record_preposition_failure(msg)
                raise RuntimeError(msg)

        return _prepare_and_execute_real(
            options,
            callbacks,
            arm=arm,
            serial=serial,
            driver=driver,
            checker=checker,
            program=program,
            check_report=check_report,
            sdk_report=sdk_report,
            kinematics=kinematics,
            urdf=urdf,
            q_home=q_home,
            expected_start_q=start_q,
            preposition_plan=preposition_plan,
            on_preposition_error=_record_preposition_failure,
        )
    except BaseException:
        if check_report is not None and not report_written:
            write_json(options.report, check_report.to_dict())
        raise
    finally:
        if arm is not None and getattr(arm, "connected", False):
            arm.disconnect()


__all__ = [
    "CompiledManipulationProgram",
    "PrepositionPlan",
    "RealMirrorViewer",
    "TaskCallbacks",
    "TaskOptions",
    "real_gripper_error",
    "run_manipulation_task",
]

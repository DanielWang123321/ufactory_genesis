"""Shared model, report and hardware operations for manipulation commands."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from ufactory.config import discover_asset_locator
from ufactory.config.models import DYNAMICS_PROFILE_RAW
from ufactory.control import ArmController
from ufactory.control.kinematics_chain import (
    quat_xyzw_to_rotation,
    rotation_to_quat_xyzw,
    slerp_rotation,
    so3_log,
)
from ufactory.control.lspb import (
    LSPB_EPS,
    lspb_alpha_for_duration,
    lspb_displacement,
    lspb_duration,
    sample_grid,
)
from ufactory.grippers import create_gripper_adapter
from ufactory.hardware import XArmTransport
from ufactory.hardware.xarm import (
    MODE_POSITION,
    MODE_SERVO,
    prepare_arm_for_motion,
    verify_controller_robot,
    verify_stationary_ready,
)
from ufactory.kinematics import build_calibrated_urdf, load_kinematics_calibration
from ufactory.kinematics.orientation import GRIPPER_DOWN_QUAT_XYZW, GRIPPER_DOWN_RPY_RAD, wrap_rpy_diff_rad
from ufactory.kinematics.tcp_offset import flange_target_to_tcp_pose, read_tcp_offset
from ufactory.robots.assembly import resolve_robot_urdf
from ufactory.robots.capabilities import find_end_effector_capability
from ufactory.safety.adapters import EnvironmentObstacle, MujocoCollisionBackend, StageAwareObjectCollisionBackend
from ufactory.safety.gate import sha256_file
from ufactory.trajectory.mirror_process import paced_start_hold as paced_start_hold
from ufactory.trajectory.segments import JointLimits, Program, Segment, make_movej
from ufactory.types import FloatArray


def build_arm_controller(
    config: Any,
    urdf: Path,
    *,
    tcp_offset: Sequence[float] | FloatArray | None = None,
) -> ArmController:
    """Construct the unified pure-NumPy ArmController for runtime config + URDF."""

    dynamics_profile = str(getattr(getattr(config, "arm", None), "dynamics_profile", DYNAMICS_PROFILE_RAW))
    return ArmController.from_robot(
        config.robot.key,
        urdf_path=urdf,
        tcp_offset_mm_rpy=tcp_offset,
        dynamics_profile=dynamics_profile,
        has_ft_sensor=bool(getattr(config.robot, "has_ft_sensor", False)),
        servo_rate_hz=float(config.motion.rate_hz),
        allow_approx_motion=bool(getattr(config.motion, "allow_approx_motion", False)),
    )


def build_manipulation_backends(
    config: Any,
    urdf: Path,
    *,
    obstacles: Sequence[EnvironmentObstacle],
    spawn_center_m: Sequence[float],
    place_center_m: Sequence[float],
    relocated_stages: Sequence[str],
    object_width_m: float,
    calibrated_g2: bool = False,
) -> tuple[Any, Any]:
    passive = (
        {config.gripper.drive_joint: config.gripper.open_drive}
        if config.gripper is not None and config.gripper.drive_joint
        else {}
    )
    kinematics = build_arm_controller(config, urdf)
    collision: Any = StageAwareObjectCollisionBackend(
        MujocoCollisionBackend(
            urdf,
            joint_names=config.robot.joint_names,
            ee_link=config.robot.ee_link,
            passive_joint_positions=passive,
            obstacles=tuple(obstacles),
            tool_root_link=config.robot.ee_link,
        ),
        spawn_center_m=(float(spawn_center_m[0]), float(spawn_center_m[1]), float(spawn_center_m[2])),
        place_center_m=(float(place_center_m[0]), float(place_center_m[1]), float(place_center_m[2])),
        relocated_stages=tuple(relocated_stages),
    )
    if calibrated_g2 and config.gripper is not None:
        cap = find_end_effector_capability(config.gripper.adapter)
        backend_kind = cap.contact_collision_backend if cap is not None else None
        if backend_kind == "g2":
            from ufactory.simulation.linkage_collision import G2ContactCollisionBackend

            collision = G2ContactCollisionBackend(collision, object_width_m=float(object_width_m))
        elif backend_kind == "robotiq":
            from ufactory.simulation.linkage_collision import RobotiqContactCollisionBackend

            collision = RobotiqContactCollisionBackend(
                collision,
                variant=config.gripper.adapter,
                object_width_m=float(object_width_m),
            )
    return kinematics, collision


def build_packaging_backends(config: Any, urdf: Path, *, calibrated_g2: bool = False) -> tuple[Any, Any]:
    from ufactory.manipulation.packaging.core import (
        OBJECT_RELOCATED_STAGES,
        packaging_layout,
        packaging_obstacles,
    )

    layout = packaging_layout(config)
    return build_manipulation_backends(
        config,
        urdf,
        obstacles=packaging_obstacles(layout),
        spawn_center_m=layout.object_position_m,
        place_center_m=layout.target_position_m,
        relocated_stages=OBJECT_RELOCATED_STAGES,
        object_width_m=layout.object_size_m[1],
        calibrated_g2=calibrated_g2,
    )


def _supports_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return name in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def prime_first_movej_sample(
    transport: XArmTransport,
    program: Any,
    *,
    executor: str,
    missing_message: str = "approved servo_j program has no MoveJ sample to prime MODE_SERVO",
    stop_on_error: bool = True,
) -> None:
    first_joint = None
    for segment in program.segments:
        if segment.kind != "movej":
            continue
        samples, _ = segment.samples(program.rate)
        if len(samples) == 0:
            continue
        first_joint = np.asarray(samples[0], dtype=np.float64)
        break
    if first_joint is not None:
        if not stop_on_error and _supports_kwarg(transport.prime_joint_stream, "stop_on_error"):
            transport.prime_joint_stream(first_joint, stop_on_error=False)
        else:
            transport.prime_joint_stream(first_joint)
    elif executor == "servo_j":
        raise RuntimeError(missing_message)


def prepare_real_gripper_sender(
    arm: Any,
    transport: XArmTransport,
    gripper_config: Any,
    *,
    hardware_version: int = 1,
) -> tuple[list[float], Callable[[float], int] | None]:
    gripper_adapter = create_gripper_adapter(gripper_config, hardware_version=hardware_version)
    if gripper_adapter.capabilities.real_command:
        try:
            prepare_code = gripper_adapter.prepare_real(arm)
        except Exception:
            stop = getattr(transport, "stop", None)
            if callable(stop):
                try:
                    stop()
                except Exception:
                    pass
            raise
        if prepare_code != 0:
            transport.stop()
            raise RuntimeError(f"gripper preparation failed with SDK code {prepare_code}; controller stopped")
    current_drive = [float(gripper_config.open_drive)]

    def send_gripper(gap_m: float) -> int:
        current_drive[0] = gripper_adapter.gap_to_drive(gap_m)
        return gripper_adapter.send_real_gap(arm, gap_m)

    gripper_sender = send_gripper if gripper_adapter.capabilities.real_command else None
    return current_drive, gripper_sender


def shutdown_real_gripper(
    arm: Any,
    gripper_config: Any,
    *,
    hardware_version: int = 1,
) -> int:
    """Safely release stateless real end effectors (e.g. pneumatic vacuum suction) on exit."""
    if gripper_config is None or not bool(getattr(gripper_config, "real_command", False)):
        return 0
    adapter = create_gripper_adapter(gripper_config, hardware_version=hardware_version)
    shutdown = getattr(adapter, "shutdown_real", None)
    if callable(shutdown):
        return int(shutdown(arm))
    return 0


def print_real_execution_summary(execution: Any) -> None:
    print(f"real_execution={'PASS' if execution.completed else 'FAIL'} sent_samples={execution.sent_samples}")
    if execution.fault is not None:
        print(
            f"fault={execution.fault.fault_class}: {execution.fault.message} "
            f"sample_index={execution.fault.sample_index} state_confirmed={bool(execution.fault.state_confirmed)}"
        )
    for warning in getattr(execution, "warnings", ()):
        print(f"warning={warning}")
    print(
        f"timing_minor_misses={execution.minor_lateness_count} "
        f"timing_max_lateness_ms={execution.max_lateness_ns / 1_000_000.0:.3f}"
    )


def print_sdk_sim_failures(evidence: Any, evidence_path: Path | None) -> None:
    """Print every SDK simulation failure reason so ``sdk_sim=FAIL`` is actionable."""

    print(
        f"sdk_sim_failures={len(evidence.failures)} max_joint_error_rad={float(evidence.max_joint_error_rad):.6g} "
        f"max_ee_error_m={float(evidence.max_ee_error_m):.6g} "
        f"max_ee_rotation_error_rad={float(evidence.max_ee_rotation_error_rad):.6g} "
        f"self_motion_allowed={bool(evidence.self_motion_allowed)}",
        file=sys.stderr,
    )
    for failure in evidence.failures:
        print(f"  {failure}", file=sys.stderr)
    if evidence_path is not None:
        print(f"  evidence: {evidence_path}", file=sys.stderr)


def nominal_calibration_sha256(robot_key: str) -> str:
    """Return the canonical calibration hash used for nominal (uncalibrated) runs."""
    return hashlib.sha256(f"NOMINAL:{robot_key}".encode()).hexdigest()


def model_and_hashes(
    config: Any,
    calibration_path: Path | None,
    serial_number: str | None,
    *,
    base_urdf: Path | None = None,
) -> tuple[Path, str, str]:
    if base_urdf is None:
        locator = discover_asset_locator()
        base = resolve_robot_urdf(
            config.robot.key,
            config.robot.urdf,
            assets_dir=config.robot.assets_dir,
            locator=locator,
            ft_sensor=getattr(config.robot, "ft_sensor", None),
        )
    else:
        base = Path(base_urdf)
    if calibration_path is None:
        return base, sha256_file(base), nominal_calibration_sha256(config.robot.key)
    calibration = load_kinematics_calibration(
        str(calibration_path),
        robot_key=config.robot.key,
        serial_number=serial_number,
        joint_names=config.robot.joint_names,
    )
    output = Path(
        build_calibrated_urdf(
            str(base),
            calibration,
            suffix=serial_number or "offline",
            joint_count=config.robot.dof,
        )
    )
    return output, sha256_file(output), calibration.sha256


def write_json(path: Path | None, value: Any) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sdk_evidence_path(report: Path | None, *, default: Path) -> Path:
    """Return where SDK-simulation evidence goes without overwriting the ``--report`` trajectory check file.

    With ``--report out/run.json`` the evidence is ``out/run_sdk_sim.json``; without it, ``default``.
    """

    if report is None:
        return default
    return report.with_name(f"{report.stem}_sdk_sim{report.suffix}")


def connect(ip: str) -> Any:
    from xarm.wrapper import XArmAPI

    arm = XArmAPI(ip, is_radian=True)
    if not arm.connected:
        connect = getattr(arm, "connect", None)
        if callable(connect):
            connect()
    if not arm.connected:
        raise RuntimeError(f"cannot connect to {ip}")
    return arm


def read_q(arm: Any, dof: int) -> FloatArray:
    code, values = arm.get_servo_angle(is_radian=True)
    q = np.asarray(values, dtype=np.float64).reshape(-1)[:dof]
    if code != 0 or q.shape != (dof,) or not np.all(np.isfinite(q)):
        raise RuntimeError(f"invalid joint feedback (SDK code={code})")
    return q


def _check_expected_joint_drift(
    current_q: Sequence[float] | FloatArray,
    expected_q: Sequence[float] | FloatArray,
    *,
    expected_dof: int | None = None,
    max_drift_rad: float,
) -> FloatArray:
    """Verify the physical arm has not drifted since preposition trajectory check."""

    current = np.asarray(current_q, dtype=np.float64).reshape(-1)
    expected = np.asarray(expected_q, dtype=np.float64).reshape(-1)
    if (
        expected.size == 0
        or not np.all(np.isfinite(expected))
        or (expected_dof is not None and expected.shape != (expected_dof,))
    ):
        raise RuntimeError("invalid expected joint start before program start")
    if current.size < expected.size or not np.all(np.isfinite(current[: expected.size])):
        raise RuntimeError("invalid joint feedback before program start")
    drift = float(np.max(np.abs(current[: expected.size] - expected)))
    if drift > float(max_drift_rad):
        raise RuntimeError(
            f"arm drifted {drift:.4f} rad after preposition trajectory check (limit {float(max_drift_rad):.4f} rad); "
            "refusing unchecked preposition"
        )
    return current[: expected.size].copy()


def ensure_program_start(
    transport: XArmTransport,
    q_start: FloatArray,
    *,
    allow_preposition: bool,
    speed_rad_s: float | None = None,
    mvacc_rad_s2: float | None = None,
    tolerance_rad: float | None = None,
    expected_current_q: FloatArray | None = None,
    max_drift_rad: float = 0.01,
    preposition_plan: PrepositionPlan | None = None,
) -> FloatArray:
    """Require the arm at the planned joint start; optionally preposition with set_servo_angle."""

    eff_speed = (
        float(speed_rad_s)
        if speed_rad_s is not None
        else (
            float(preposition_plan.joint_speed_rad_s)
            if preposition_plan is not None and preposition_plan.joint_speed_rad_s is not None
            else 0.35
        )
    )
    eff_mvacc = (
        float(mvacc_rad_s2)
        if mvacc_rad_s2 is not None
        else (
            float(preposition_plan.joint_mvacc_rad_s2)
            if preposition_plan is not None and preposition_plan.joint_mvacc_rad_s2 is not None
            else 2.0
        )
    )
    eff_tol = (
        float(tolerance_rad)
        if tolerance_rad is not None
        else (
            float(preposition_plan.joint_tolerance_rad)
            if preposition_plan is not None and preposition_plan.joint_tolerance_rad is not None
            else 0.02
        )
    )
    if expected_current_q is None and preposition_plan is not None:
        expected_current_q = preposition_plan.measured_q
    if not (math.isfinite(eff_speed) and eff_speed > 0.0 and math.isfinite(eff_mvacc) and eff_mvacc > 0.0):
        raise ValueError("preposition joint speed_rad_s and mvacc_rad_s2 must be finite and positive")
    if not (math.isfinite(eff_tol) and eff_tol >= 0.0):
        raise ValueError("preposition joint tolerance_rad must be finite and non-negative")

    current = np.asarray(transport.read_state().q_rad, dtype=np.float64).reshape(-1)
    target = np.asarray(q_start, dtype=np.float64).reshape(-1)
    if current.size < target.size or not np.all(np.isfinite(current[: target.size])):
        raise RuntimeError("invalid joint feedback before program start")
    if expected_current_q is not None:
        _check_expected_joint_drift(
            current,
            expected_current_q,
            expected_dof=target.size,
            max_drift_rad=max_drift_rad,
        )
    err = float(np.max(np.abs(current[: target.size] - target)))
    if err <= eff_tol:
        print(f"  [preposition] already at program start max_err={err:.4f}rad")
        return current[: target.size].copy()
    if not allow_preposition:
        raise RuntimeError(
            f"arm is {err:.4f} rad from program start (limit {eff_tol:.4f} rad); "
            "move there manually or pass --confirm-real to allow MODE_POSITION set_servo_angle preposition"
        )
    reached_err = transport.preposition_joints(
        target,
        speed_rad_s=eff_speed,
        mvacc_rad_s2=eff_mvacc,
        tolerance_rad=eff_tol,
    )
    print(f"  [preposition] mode=0 joint target reached max_err={reached_err:.4f}rad")
    return transport.read_state().q_rad[: target.size].copy()


def ensure_cartesian_program_start(
    transport: XArmTransport,
    xyz_m: FloatArray,
    *,
    allow_preposition: bool,
    speed_mm_s: float | None = None,
    mvacc_mm_s2: float | None = None,
    tolerance_mm: float | None = None,
    orient_tolerance_rad: float | None = None,
    expected_current_q: FloatArray | None = None,
    max_drift_rad: float = 0.01,
    preposition_plan: PrepositionPlan | None = None,
) -> None:
    """Require the arm at Cartesian home (gripper-down); optionally preposition with set_position.

    ``xyz_m`` is the flange position; it is compared with the controller TCP
    feedback after applying ``transport.tcp_offset``.
    """

    eff_speed = (
        float(speed_mm_s)
        if speed_mm_s is not None
        else (
            float(preposition_plan.cartesian_speed_mm_s)
            if preposition_plan is not None and preposition_plan.cartesian_speed_mm_s is not None
            else 100.0
        )
    )
    eff_mvacc = (
        float(mvacc_mm_s2)
        if mvacc_mm_s2 is not None
        else (
            float(preposition_plan.cartesian_mvacc_mm_s2)
            if preposition_plan is not None and preposition_plan.cartesian_mvacc_mm_s2 is not None
            else 500.0
        )
    )
    eff_tol = (
        float(tolerance_mm)
        if tolerance_mm is not None
        else (
            float(preposition_plan.cartesian_tolerance_mm)
            if preposition_plan is not None and preposition_plan.cartesian_tolerance_mm is not None
            else 2.0
        )
    )
    eff_orient_tol = (
        float(orient_tolerance_rad)
        if orient_tolerance_rad is not None
        else (
            float(preposition_plan.orient_tolerance_rad)
            if preposition_plan is not None and preposition_plan.orient_tolerance_rad is not None
            else 0.05
        )
    )
    if expected_current_q is None and preposition_plan is not None:
        expected_current_q = preposition_plan.measured_q
    if not (math.isfinite(eff_speed) and eff_speed > 0.0 and math.isfinite(eff_mvacc) and eff_mvacc > 0.0):
        raise ValueError("preposition Cartesian speed_mm_s and mvacc_mm_s2 must be finite and positive")
    if not (math.isfinite(eff_tol) and eff_tol >= 0.0 and math.isfinite(eff_orient_tol) and eff_orient_tol >= 0.0):
        raise ValueError("preposition Cartesian tolerances must be finite and non-negative")

    if expected_current_q is not None:
        _check_expected_joint_drift(
            transport.read_state().q_rad,
            expected_current_q,
            max_drift_rad=max_drift_rad,
        )
    code, reported = transport.arm.get_position(is_radian=True)
    target = np.asarray(xyz_m, dtype=np.float64).reshape(3)
    if int(code) != 0:
        raise RuntimeError(f"invalid Cartesian feedback before program start (SDK code={code})")
    expected_tcp = np.asarray(transport.flange_to_command_pose(target), dtype=np.float64)
    reported_arr = np.asarray(reported, dtype=np.float64).reshape(-1)
    if reported_arr.size < 6 or not np.all(np.isfinite(reported_arr[:6])):
        raise RuntimeError("invalid Cartesian feedback before program start")
    xyz_err = float(np.linalg.norm(reported_arr[:3] - expected_tcp[:3]))
    rpy_err = float(np.linalg.norm(wrap_rpy_diff_rad(reported_arr[3:6] - expected_tcp[3:6])))
    if xyz_err <= eff_tol and rpy_err <= eff_orient_tol:
        print(f"  [preposition] already at Cartesian home xyz_err={xyz_err:.2f}mm rpy_err={rpy_err:.4f}rad")
        return
    if not allow_preposition:
        raise RuntimeError(
            f"arm is {xyz_err:.2f} mm / {rpy_err:.4f} rad from Cartesian home "
            f"(limits {eff_tol:.2f} mm / {eff_orient_tol:.4f} rad); "
            "move there manually or pass --confirm-real to allow MODE_POSITION set_position preposition"
        )
    xyz_err, rpy_err = transport.preposition_cartesian(
        target,
        speed_mm_s=eff_speed,
        mvacc_mm_s2=eff_mvacc,
        tolerance_mm=eff_tol,
        orient_tolerance_rad=eff_orient_tol,
    )
    print(f"  [preposition] mode=0 Cartesian home reached xyz_err={xyz_err:.2f}mm rpy_err={rpy_err:.4f}rad")


@dataclass(frozen=True)
class PrepositionPlan:
    """Checked preposition motion plan constructed from the arm's measured start pose.

    Binds the exact effective speed, acceleration, tolerance, and target values
    used by preposition trajectory checks so hardware prepositioning never falls back to
    wider defaults. Note that controller ``MODE_POSITION`` moves re-interpolate
    between endpoints; callers requiring guaranteed per-sample clearance along
    large joint/Cartesian sweeps should verify the physical envelope separately.
    """

    required: bool
    measured_q: FloatArray
    expected_start_q: FloatArray
    program: Program | None = None
    target_q: FloatArray | None = None
    target_flange_xyz_m: FloatArray | None = None
    executor: str | None = None
    joint_speed_rad_s: float | None = None
    joint_mvacc_rad_s2: float | None = None
    joint_tolerance_rad: float | None = None
    cartesian_speed_mm_s: float | None = None
    cartesian_mvacc_mm_s2: float | None = None
    cartesian_tolerance_mm: float | None = None
    orient_tolerance_rad: float | None = None


def plan_preposition_program(
    transport: XArmTransport,
    *,
    config: Any,
    kinematics: Any,
    main_program: Program,
    executor: str,
    q_home: FloatArray | None,
    home_xyz_m: Sequence[float] | FloatArray,
    joint_speed_rad_s: float = 0.35,
    joint_mvacc_rad_s2: float = 2.0,
    joint_tolerance_rad: float = 0.02,
    cartesian_speed_mm_s: float = 100.0,
    cartesian_mvacc_mm_s2: float = 500.0,
    cartesian_tolerance_mm: float = 2.0,
    orient_tolerance_rad: float = 0.05,
) -> PrepositionPlan:
    """Build a checkable preposition Program from the arm's measured pose without moving hardware."""

    dof = int(config.robot.dof)
    raw_q = np.asarray(transport.read_state().q_rad, dtype=np.float64).reshape(-1)
    if raw_q.size < dof or not np.all(np.isfinite(raw_q[:dof])):
        raise RuntimeError("invalid joint feedback before program start")
    measured_q: FloatArray = raw_q[:dof].copy()
    motion_cfg = getattr(config, "motion", None)
    rate_hz = float(getattr(main_program, "rate", getattr(motion_cfg, "rate_hz", 50.0)))

    if executor == "servo_j":
        if q_home is None:
            raise RuntimeError("servo_j real workflow requires q_home from compiled program")
        target_q = np.asarray(q_home, dtype=np.float64).reshape(-1)
        if target_q.shape != (dof,) or not np.all(np.isfinite(target_q)):
            raise RuntimeError("servo_j q_home shape or finiteness is invalid")
        v_j = min(float(joint_speed_rad_s), float(getattr(motion_cfg, "joint_speed_rad_s", joint_speed_rad_s)))
        a_j = min(
            float(joint_mvacc_rad_s2), float(getattr(motion_cfg, "joint_acceleration_rad_s2", joint_mvacc_rad_s2))
        )
        eff_joint_tol = float(joint_tolerance_rad)
        if float(np.max(np.abs(measured_q - target_q))) <= eff_joint_tol:
            return PrepositionPlan(
                required=False,
                measured_q=measured_q,
                expected_start_q=measured_q.copy(),
                target_q=target_q.copy(),
                executor="servo_j",
                joint_speed_rad_s=v_j,
                joint_mvacc_rad_s2=a_j,
                joint_tolerance_rad=eff_joint_tol,
            )
        seg = make_movej(
            measured_q,
            target_q,
            rate=rate_hz,
            limits=JointLimits.from_speed_mvacc(v_j, a_j),
            label="preposition",
        )
        prog = Program(
            segments=[seg],
            rate=rate_hz,
            robot_key=config.robot.key,
            metadata={"task": "preposition", "executor": "servo_j"},
        )
        return PrepositionPlan(
            required=True,
            measured_q=measured_q,
            expected_start_q=target_q.copy(),
            program=prog,
            target_q=target_q.copy(),
            executor="servo_j",
            joint_speed_rad_s=v_j,
            joint_mvacc_rad_s2=a_j,
            joint_tolerance_rad=eff_joint_tol,
        )

    target_xyz: FloatArray = np.asarray(home_xyz_m, dtype=np.float64).reshape(3)
    v_lin = min(
        float(cartesian_speed_mm_s) / 1000.0,
        float(getattr(motion_cfg, "cartesian_speed_m_s", float(cartesian_speed_mm_s) / 1000.0)),
    )
    a_lin = min(
        float(cartesian_mvacc_mm_s2) / 1000.0,
        float(getattr(motion_cfg, "cartesian_acceleration_m_s2", float(cartesian_mvacc_mm_s2) / 1000.0)),
    )
    eff_cart_speed_mm_s = v_lin * 1000.0
    eff_cart_mvacc_mm_s2 = a_lin * 1000.0
    eff_cart_tol_mm = float(cartesian_tolerance_mm)
    eff_orient_tol_rad = float(orient_tolerance_rad)
    if not hasattr(transport, "arm") or not callable(getattr(kinematics, "forward", None)):
        return PrepositionPlan(
            required=False,
            measured_q=measured_q,
            expected_start_q=measured_q.copy(),
            target_flange_xyz_m=target_xyz.copy(),
            executor="servo_cartesian",
            cartesian_speed_mm_s=eff_cart_speed_mm_s,
            cartesian_mvacc_mm_s2=eff_cart_mvacc_mm_s2,
            cartesian_tolerance_mm=eff_cart_tol_mm,
            orient_tolerance_rad=eff_orient_tol_rad,
        )

    code, reported = transport.arm.get_position(is_radian=True)
    if int(code) != 0:
        raise RuntimeError(f"invalid Cartesian feedback before program start (SDK code={code})")
    expected_tcp = np.asarray(transport.flange_to_command_pose(target_xyz), dtype=np.float64)
    reported_arr = np.asarray(reported, dtype=np.float64).reshape(-1)
    if reported_arr.size < 6 or not np.all(np.isfinite(reported_arr[:6])):
        raise RuntimeError("invalid Cartesian feedback before program start")
    xyz_err = float(np.linalg.norm(reported_arr[:3] - expected_tcp[:3]))
    rpy_err = float(np.linalg.norm(wrap_rpy_diff_rad(reported_arr[3:6] - expected_tcp[3:6])))
    if xyz_err <= eff_cart_tol_mm and rpy_err <= eff_orient_tol_rad:
        return PrepositionPlan(
            required=False,
            measured_q=measured_q,
            expected_start_q=measured_q.copy(),
            target_flange_xyz_m=target_xyz.copy(),
            executor="servo_cartesian",
            cartesian_speed_mm_s=eff_cart_speed_mm_s,
            cartesian_mvacc_mm_s2=eff_cart_mvacc_mm_s2,
            cartesian_tolerance_mm=eff_cart_tol_mm,
            orient_tolerance_rad=eff_orient_tol_rad,
        )

    fk = np.asarray(kinematics.forward(measured_q), dtype=np.float64).reshape(-1)
    if fk.size < 7 or not np.all(np.isfinite(fk[:7])):
        raise RuntimeError("invalid kinematics forward pose for measured preposition start")
    start_xyz: FloatArray = fk[:3].copy()
    q_norm = float(np.linalg.norm(fk[3:7]))
    if q_norm < 1e-12:
        raise RuntimeError("invalid quaternion norm for measured preposition start")
    start_quat: FloatArray = (fk[3:7] / q_norm).astype(np.float64)
    end_quat: FloatArray = np.asarray(GRIPPER_DOWN_QUAT_XYZW, dtype=np.float64)

    rot_a = quat_xyzw_to_rotation(start_quat)
    rot_b = quat_xyzw_to_rotation(end_quat)
    rot_angle = float(np.linalg.norm(so3_log(rot_a.T @ rot_b)))
    vec = target_xyz - start_xyz
    length = float(np.linalg.norm(vec))

    rot_v_max = min(0.35, float(getattr(motion_cfg, "joint_speed_rad_s", 0.35)) * 0.8)
    rot_a_max = min(1.5, float(getattr(motion_cfg, "joint_acceleration_rad_s2", 1.5)) * 0.8)
    pos_dur = lspb_duration(length, v_lin, a_lin) if length >= LSPB_EPS else 0.0
    rot_dur = lspb_duration(rot_angle, rot_v_max, rot_a_max) if rot_angle >= LSPB_EPS else 0.0
    duration_raw = max(pos_dur, rot_dur)
    n = max(1, int(math.ceil(duration_raw * rate_hz - LSPB_EPS))) if duration_raw > LSPB_EPS else 1
    duration = float(n) / rate_hz
    u = sample_grid(n)

    if length >= LSPB_EPS:
        alpha_pos = lspb_alpha_for_duration(length, v_lin, a_lin, duration)
        disp = lspb_displacement(u, length, alpha_pos)
        pts = start_xyz + disp[:, None] * (vec / length)[None, :]
    else:
        pts = np.repeat(target_xyz[None, :], n, axis=0)

    if rot_angle >= LSPB_EPS:
        alpha_rot = lspb_alpha_for_duration(rot_angle, rot_v_max, rot_a_max, duration)
        rot_fracs = lspb_displacement(u, rot_angle, alpha_rot) / rot_angle
        quats = np.stack([rotation_to_quat_xyzw(slerp_rotation(rot_a, rot_b, float(frac))) for frac in rot_fracs])
        for idx in range(1, len(quats)):
            if float(np.dot(quats[idx], quats[idx - 1])) < 0.0:
                quats[idx] = -quats[idx]
    else:
        quats = np.repeat(end_quat[None, :], n, axis=0)

    pose_samples = np.concatenate((pts, quats), axis=1)
    seed_seg = Segment(
        kind="movej",
        duration=0.0,
        v_max=0.0,
        a_max=0.0,
        label="preposition_seed",
        q_start=measured_q.copy(),
        q_end=measured_q.copy(),
        q_samples=measured_q[None, :].copy(),
        samples_count=1,
    )
    movel_seg = Segment(
        kind="movel",
        duration=duration,
        v_max=v_lin,
        a_max=a_lin,
        label="preposition",
        pose_start=start_xyz.copy(),
        pose_end=target_xyz.copy(),
        pose_samples=pose_samples,
        samples_count=n,
    )
    prog = Program(
        segments=[seed_seg, movel_seg],
        rate=rate_hz,
        robot_key=config.robot.key,
        metadata={"task": "preposition", "executor": "servo_cartesian"},
    )
    return PrepositionPlan(
        required=True,
        measured_q=measured_q,
        expected_start_q=measured_q.copy(),
        program=prog,
        target_flange_xyz_m=target_xyz.copy(),
        executor="servo_cartesian",
        cartesian_speed_mm_s=eff_cart_speed_mm_s,
        cartesian_mvacc_mm_s2=eff_cart_mvacc_mm_s2,
        cartesian_tolerance_mm=eff_cart_tol_mm,
        orient_tolerance_rad=eff_orient_tol_rad,
    )


def sdk_sim_feedback(
    arm: Any,
    program: Any,
    config: Any,
    expected_start_q: FloatArray,
    *,
    tcp_offset: Sequence[float] | FloatArray | None = None,
    allow_approx_motion: bool | None = None,
) -> FloatArray:
    """Replay against the controller's virtual robot from the approved start.

    The virtual preposition happens only after SDK simulation mode is enabled.
    This keeps ``sdk-sim`` independent of the physical arm pose and prevents a
    validation-only command from moving the real robot. The controller is
    always returned to non-simulation mode (and its original
    ``allow_approx_motion`` setting restored), including on replay failures.

    MoveL samples are flange poses; they are converted to the controller TCP
    frame with ``tcp_offset`` (read from the controller when omitted).
    """

    target = np.asarray(expected_start_q, dtype=np.float64).reshape(-1)
    if target.shape != (config.robot.dof,) or not np.all(np.isfinite(target)):
        raise ValueError(f"SDK simulation start must contain {config.robot.dof} finite joint values")
    offset = read_tcp_offset(arm) if tcp_offset is None else np.asarray(tcp_offset, dtype=np.float64).reshape(-1)
    if offset.shape != (6,) or not np.all(np.isfinite(offset)):
        raise ValueError("tcp_offset must contain 6 finite values")
    approx_flag = (
        bool(getattr(getattr(config, "motion", None), "allow_approx_motion", False))
        if allow_approx_motion is None
        else bool(allow_approx_motion)
    )
    has_approx_api = callable(getattr(arm, "get_allow_approx_motion", None)) and callable(
        getattr(arm, "set_allow_approx_motion", None)
    )
    if approx_flag and not has_approx_api:
        raise RuntimeError("SDK simulation allow_approx_motion=True requires controller get/set_allow_approx_motion")

    def require_ok(label: str, code: int) -> None:
        if int(code) != 0:
            raise RuntimeError(f"SDK simulation {label} failed with code {code}")

    simulation_requested = bool(getattr(arm, "is_simulation_robot", False))
    approx_prev: bool | None = None
    approx_changed = False
    try:
        if has_approx_api:
            read_code, prev_val = arm.get_allow_approx_motion()
            require_ok("get_allow_approx_motion", int(read_code))
            approx_prev = bool(prev_val)
        if not simulation_requested:
            # The SDK deliberately suppresses motion_enable once its report
            # stream says simulation mode is active. Prepare readiness first
            # (skipping motion_enable if already enabled), then switch modes.
            prepare_arm_for_motion(arm, mode=MODE_POSITION, dof=config.robot.dof)
            require_ok("enable mode", arm.set_simulation_robot(True))
            simulation_requested = True
        deadline = time.monotonic() + 2.0
        while not bool(getattr(arm, "is_simulation_robot", False)) and time.monotonic() < deadline:
            time.sleep(0.05)
        if not bool(getattr(arm, "is_simulation_robot", False)):
            raise RuntimeError("SDK simulation mode was not confirmed by the controller report stream")
        if has_approx_api:
            require_ok("set_allow_approx_motion", arm.set_allow_approx_motion(approx_flag))
            approx_changed = True

        require_ok("set_mode(position)", arm.set_mode(0))
        require_ok("set_state", arm.set_state(0))
        verify_stationary_ready(arm)
        require_ok(
            "virtual preposition",
            arm.set_servo_angle(
                angle=target.tolist(),
                speed=0.35,
                mvacc=2.0,
                wait=True,
                is_radian=True,
            ),
        )
        virtual_start = read_q(arm, config.robot.dof)
        start_error = float(np.max(np.abs(virtual_start - target)))
        if start_error > 0.02:
            raise RuntimeError(f"SDK simulation virtual start error {start_error:.4f} rad exceeds 0.0200 rad")
        require_ok("set_mode(servo)", arm.set_mode(1))
        require_ok("set_state", arm.set_state(0))
        verify_stationary_ready(arm)
        if int(getattr(arm, "mode", MODE_SERVO)) != MODE_SERVO:
            raise RuntimeError(f"SDK simulation did not enter MODE_SERVO ({MODE_SERVO}) after 0.5 s settle")
        print(f"  [sdk-sim] virtual start reached max_err={start_error:.4f}rad; physical arm was not prepositioned")
        print(f"  [sdk-sim] tcp_offset={offset.tolist()} allow_approx_motion={approx_flag} (flange targets -> TCP)")
        rows = [virtual_start]
        orientation = GRIPPER_DOWN_RPY_RAD
        dt = 1.0 / program.rate
        for segment in program.segments:
            samples, _ = segment.samples(program.rate)
            for target in samples:
                if segment.kind == "movej":
                    code = arm.set_servo_angle_j(angles=target.tolist(), speed=0, mvacc=0, mvtime=0, is_radian=True)
                elif segment.kind == "movel":
                    pose = flange_target_to_tcp_pose(target, offset, default_rpy_rad=orientation)
                    code = arm.set_servo_cartesian(mvpose=pose, speed=0, mvacc=0, mvtime=0, is_radian=True)
                else:
                    code = 0
                if int(code) != 0:
                    err_warn: object = None
                    state: object = None
                    try:
                        if callable(getattr(arm, "get_err_warn_code", None)):
                            err_warn = arm.get_err_warn_code()
                        if callable(getattr(arm, "get_state", None)):
                            state = arm.get_state()
                    except Exception:
                        pass
                    arm.set_state(4)
                    raise RuntimeError(
                        f"SDK simulation command failed with code {code} "
                        f"(segment={segment.label}, err_warn={err_warn}, state={state})"
                    )
                time.sleep(dt)
                rows.append(read_q(arm, config.robot.dof))
        return np.stack(rows)
    finally:
        cleanup_failures: list[str] = []
        if approx_changed and approx_prev is not None:
            restore_code = int(arm.set_allow_approx_motion(approx_prev))
            if restore_code != 0:
                cleanup_failures.append(f"restore allow_approx_motion={approx_prev} failed with code {restore_code}")
        if simulation_requested:
            pause_code = int(arm.set_state(3))
            if pause_code != 0:
                cleanup_failures.append(f"pause failed with code {pause_code}")
            disable_code = int(arm.set_simulation_robot(False))
            if disable_code != 0:
                cleanup_failures.append(f"disable mode failed with code {disable_code}")
            deadline = time.monotonic() + 2.0
            while bool(getattr(arm, "is_simulation_robot", False)) and time.monotonic() < deadline:
                time.sleep(0.05)
            if bool(getattr(arm, "is_simulation_robot", False)):
                cleanup_failures.append("controller report still says simulation mode is active")
        if cleanup_failures:
            raise RuntimeError("SDK simulation cleanup failed: " + "; ".join(cleanup_failures))


def validate_robot_identity(arm: Any, config: Any, serial: str) -> None:
    if not serial or len(serial) < 8:
        raise RuntimeError("controller did not provide a complete serial number")
    verify_controller_robot(arm, config.robot.key)
    if int(getattr(arm, "error_code", 0)) != 0:
        raise RuntimeError("controller has an active error; inspect it manually in UFACTORY Studio")


def print_summary(config: Any) -> None:
    print("configuration_sources:")
    for source in config.sources:
        print(f"  - {source}")
    print(
        f"robot={config.robot.key} rate_hz={config.motion.rate_hz} "
        f"sim_rate_hz={config.simulation.rate_hz} "
        f"allow_approx_motion={config.motion.allow_approx_motion} "
        f"z_min_m={config.safety.z_min_m}"
    )
    print(f"config_sha256={config.sha256}")


def program_sample_count(program: Any) -> int:
    count = 0
    has_joint_state = False
    for segment in program.segments:
        count += int(segment.samples(program.rate)[1])
        if segment.kind == "movej":
            if not has_joint_state and segment.q_start is not None:
                count += 1
            has_joint_state = True
    return count


def print_ik_compile_complete(program: Any, *, elapsed_s: float) -> None:
    print(
        f"[ik-compile] complete samples={program_sample_count(program)} elapsed_s={elapsed_s:.2f}",
        flush=True,
    )


def print_trajectory_check_start(program: Any, config: Any) -> None:
    print(
        f"[trajectory-check] checking samples={program_sample_count(program)} "
        f"collision_margin_mm={float(config.safety.min_collision_distance_m) * 1000.0:.1f}...",
        flush=True,
    )


def print_trajectory_check_complete(check_report: Any) -> None:
    checks = {check.name: check for check in check_report.checks}
    collision_check = checks.get("collision")
    total_check = checks.get("total")
    collision_s = float(collision_check.duration_ms) / 1000.0 if collision_check is not None else 0.0
    total_s = float(total_check.duration_ms) / 1000.0 if total_check is not None else 0.0
    print(
        f"[trajectory-check] complete status={'PASS' if check_report.passed else 'FAIL'} "
        f"collision_s={collision_s:.3f} total_s={total_s:.3f}",
        flush=True,
    )
    for warning in getattr(check_report, "warnings", ()):
        print(f"[trajectory-check] warning: {warning}", flush=True)


def print_violation_summary(check_report: Any, report_path: Path | None) -> None:
    """Print every violation group without flooding the terminal per sample."""

    groups: dict[tuple[str, str, str], list[Any]] = {}
    for violation in check_report.violations:
        subject = violation.link or violation.joint or "-"
        key = (violation.type.value, violation.stage, subject)
        groups.setdefault(key, []).append(violation)
    print(
        f"violation_summary=grouped total={len(check_report.violations)} groups={len(groups)}",
        file=sys.stderr,
    )
    for (kind, stage, subject), items in sorted(groups.items()):
        samples = [item.sample_index for item in items if item.sample_index is not None]
        actuals = [float(item.actual) for item in items if item.actual is not None]
        limits = [float(item.limit) for item in items if item.limit is not None]
        sample_text = "n/a" if not samples else f"{min(samples)}-{max(samples)}"
        actual_text = "n/a" if not actuals else f"{min(actuals):.9g}"
        limit_text = "n/a" if not limits else f"{limits[0]:.9g}"
        if kind in {"clearance", "self_collision", "environment_collision"}:
            measurement_text = f"min_distance_m={actual_text} threshold_m={limit_text}"
        else:
            measurement_text = f"min_actual={actual_text} limit={limit_text}"
        print(
            f"  {kind}: {stage}: {subject} count={len(items)} samples={sample_text} {measurement_text}",
            file=sys.stderr,
        )
    if report_path is None:
        print("  full per-sample details: rerun with --report PATH", file=sys.stderr)
    else:
        print(f"  full per-sample details: {report_path}", file=sys.stderr)

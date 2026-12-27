"""Dynamics validation CLI entry points.

Console scripts point here (``ufactory.cli.dynamics:main_*``). The heavy
real-robot / kinematics stack is imported lazily inside each entry so that
``import ufactory.cli.dynamics`` does not require the xArm SDK or a robot.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from ufactory.cli.args import (
    add_backend_arg,
    add_confirm_real_arg,
    add_ip_arg,
    add_joint_speed_arg,
    add_kinematics_calibration_args,
    add_robot_arg,
    add_viewer_arg,
    resolve_ip,
)
from ufactory.config.models import DYNAMICS_PROFILE_COMPENSATED, VALID_DYNAMICS_PROFILES
from ufactory.dynamics.analysis import (
    STATIC_LAYERS,
    StaticPoseAnalysis,
    build_dynamics_sample,
    build_static_pose_analysis,
    evaluate_pd_hold_gate,
    format_torque_row,
    genesis_sample_for_torque_compare,
    motor_current_to_torque,
    parse_strict_static_layers,
    summarize_static_layers,
    validate_urdf_dynamics,
)
from ufactory.dynamics.calibration import DynamicsCalibration, load_dynamics_calibration
from ufactory.dynamics.plot import write_torque_plot
from ufactory.dynamics.poses import (
    check_joint_limit_path,
    dynamics_default_configs,
    filter_safe_configs,
    merge_test_configs,
    parse_joint_limits,
)
from ufactory.dynamics.probe import (
    check_genesis_path_z,
    compute_ee_z_table_from_sim,
    genesis_dynamics_scene,
    genesis_pd_hold_torque_at_q,
    read_joint_armature,
    read_joint_damping,
    read_joint_frictionloss,
)
from ufactory.dynamics.reference import load_reference_backend
from ufactory.dynamics.report import (
    DynamicsSample,
    SafePose,
    ValidationStatus,
    compare_report_records,
    dynamics_report_paths,
    joint_torque_rows,
    make_run_config,
    now_stamp,
    read_report_records,
    torque_summary,
    write_csv_report,
    write_jsonl_report,
)
from ufactory.robots.paths import robot_urdf
from ufactory.robots.runtime import get_robot_runtime_profile
from ufactory.types import FloatArray


def _select_poses(
    configs: Sequence[tuple[str, FloatArray]],
    names_csv: str | None,
) -> tuple[list[tuple[str, FloatArray]], set[str]]:
    if not names_csv:
        return list(configs), set()
    wanted = {p.strip() for p in names_csv.split(",") if p.strip()}
    selected = [(name, q) for name, q in configs if name in wanted]
    missing = wanted - {name for name, _ in selected}
    return selected, missing


def print_safe_pose_table(safe_poses: Sequence[SafePose], rejected: Sequence[tuple[str, float]]) -> None:
    print(f"\n{'Name':<20} {'EE z (mm)':>12}  Status")
    print("-" * 48)
    for pose in safe_poses:
        print(f"{pose.name:<20} {pose.ee_z_mm:>12.2f}  SAFE")
    for name, ee_z in rejected:
        z_str = f"{ee_z:>12.2f}" if np.isfinite(ee_z) else f"{'n/a':>12}"
        print(f"{name:<20} {z_str}  REJECTED (z < z_min)")


def _display_float(value: object, width: int = 10, precision: int = 3) -> str:
    try:
        v = float(value)  # type: ignore[arg-type]
    except Exception:
        return f"{'n/a':>{width}}"
    if not np.isfinite(v):
        return f"{'n/a':>{width}}"
    return f"{v:{width}.{precision}f}"


def print_compare_table(
    results: Sequence[DynamicsSample],
    *,
    runtime_profile: Any | None = None,
) -> None:
    print("\n--- Torque validation summary ---")
    print("torque_l2_err_nm = sqrt(sum((genesis_tau_nm - sdk_tau_mean_nm)^2))")
    print("note: at steady static hold, sdk_tau_mean_nm (SDK effort) reports the controller gravity model G(q).")
    print(
        f"{'Pose':<20} {'EE z mm':>8} {'Status':<18} {'torque_l2':>10} "
        f"{'Worst':>6} {'abs Nm':>9} {'rel':>7} {'N':>4} {'Warn':>4}"
    )
    print("-" * 96)
    for r in results:
        summary = torque_summary(r, runtime_profile=runtime_profile)
        pose_name = r.pose
        print(
            f"{pose_name:<20} {r.ee_z_mm:8.1f} {summary['status']:<18} "
            f"{_display_float(summary['torque_l2_err_nm'], width=10)} "
            f"{str(summary['worst_joint'] or '-'):>6} "
            f"{_display_float(summary['worst_abs_err_nm'], width=9)} "
            f"{_display_float(summary['worst_rel_err'], width=7, precision=4)} "
            f"{summary['n_real_samples']:4d} {summary['warning_count']:4d}"
        )

    current_samples = [r for r in results if r.tau_current_real is not None]
    if current_samples:
        print("\n--- Physical motor current check (Kt * I vs G +/- raw frictionloss band) ---")
        print(f"{'Pose':<20} {'Band':<8} {'excess_l2':>10} {'max|KtI-G|':>11} {'max_excess':>11}")
        print("-" * 66)
        for r in current_samples:
            ref_g = r.reference_gravity_tau if r.reference_gravity_tau is not None else r.pd_hold_tau
            delta_max = (
                float(
                    np.max(
                        np.abs(np.asarray(r.tau_current_real, dtype=np.float64) - np.asarray(ref_g, dtype=np.float64))
                    )
                )
                if ref_g is not None
                else float("nan")
            )
            excess_max = (
                float(np.max(np.asarray(r.tau_current_excess, dtype=np.float64)))
                if r.tau_current_excess is not None
                else float("nan")
            )
            print(
                f"{r.pose:<20} {(r.tau_current_band_status or '-').upper():<8} "
                f"{_display_float(r.tau_current_excess_l2, width=10)} "
                f"{_display_float(delta_max, width=11)} "
                f"{_display_float(excess_max, width=11)}"
            )

    failures = [
        r
        for r in results
        if torque_summary(r, runtime_profile=runtime_profile)["status"] != ValidationStatus.PASS.value
    ]
    if not failures:
        return

    print("\n--- Non-PASS pose details ---")
    for r in failures:
        summary = torque_summary(r, runtime_profile=runtime_profile)
        pose_name = r.pose
        reason = summary["status_reason"] or "non-PASS"
        print(f"\n[{pose_name}] {summary['status']}: {reason}")
        print(
            f"{'Joint':<5} {'genesis_tau_nm':>15} {'sdk_tau_mean_nm':>16} "
            f"{'sdk_tau_std_nm':>15} {'abs_err_nm':>12} {'rel_err':>9} "
            f"{'abs_limit_nm':>13} {'rel_limit':>9}"
        )
        print("-" * 104)
        rows = joint_torque_rows(r, runtime_profile=runtime_profile)
        printed = False
        for row in rows:
            if row["joint_status"] == "PASS" and summary["status"] in {
                ValidationStatus.FAIL_BIAS.value,
                ValidationStatus.FAIL_MODEL.value,
            }:
                continue
            printed = True
            print(
                f"{row['joint']:<5} "
                f"{_display_float(row['genesis_tau_nm'], width=15, precision=6)} "
                f"{_display_float(row['sdk_tau_mean_nm'], width=16, precision=6)} "
                f"{_display_float(row['sdk_tau_std_nm'], width=15, precision=6)} "
                f"{_display_float(row['abs_err_nm'], width=12, precision=6)} "
                f"{_display_float(row['rel_err'], width=9, precision=4)} "
                f"{_display_float(row['abs_limit_nm'], width=13, precision=3)} "
                f"{_display_float(row['rel_limit'], width=9, precision=3)}"
            )
        if not printed and r.notes:
            for note in r.notes[:3]:
                print(f"  note: {note}")


def _static_analyses_from_results(results: Sequence[DynamicsSample]) -> list[StaticPoseAnalysis]:
    analyses: list[StaticPoseAnalysis] = []
    for result in results:
        if not isinstance(result, DynamicsSample):
            continue
        if not result.static_layers and not result.static_warnings:
            continue
        analyses.append(
            StaticPoseAnalysis(
                pose=result.pose,
                layers=list(result.static_layers),
                clamp_slack_est=result.clamp_slack_est,
                armature=result.armature,
                reference_mass_matrix=result.reference_mass_matrix,
                mass_rel_fro=result.l3a_mass_rel_fro,
                warnings=list(result.static_warnings),
            )
        )
    return analyses


def print_static_layer_summary(
    results: Sequence[DynamicsSample],
    *,
    strict_layers: frozenset[str] | None = None,
) -> tuple[dict[str, dict[str, int]], bool]:
    analyses = _static_analyses_from_results(results)
    if not analyses:
        print("\n--- Static layer summary (L2/L3) ---")
        print("  (no static layer data)")
        return {layer: {"pass": 0, "warn": 0, "fail": 0} for layer in STATIC_LAYERS}, False

    counts, strict_fail = summarize_static_layers(analyses, strict_layers=strict_layers or frozenset())
    print("\n--- Static layer summary (L2/L3) ---")
    print("  L2a/L2b/L3a/L3b are diagnostics; they affect Overall only with --strict-static.")
    print(
        "  L2a: actual_dof_force balance (Nm); L2b: pd_hold_tau vs ref_G (Nm); "
        "L3a: mass-matrix rel Fro; L3b: ref_G vs sdk_effort model gravity (Nm)."
    )
    for layer in STATIC_LAYERS:
        bucket = counts.get(layer, {"pass": 0, "warn": 0, "fail": 0})
        print(f"  {layer}: pass={bucket.get('pass', 0)} warn={bucket.get('warn', 0)} fail={bucket.get('fail', 0)}")
    if strict_layers:
        print(f"  strict layers: {','.join(sorted(strict_layers))} -> {'FAIL' if strict_fail else 'PASS'}")
    return counts, strict_fail


_PD_HOLD_TORQUE_DEF = (
    "In Genesis simulation, joint torques computed by the PD controller to maintain target joint angles."
)


def _run_genesis_samples(
    scene: Any,
    robot: Any,
    dof_idx: Any,
    safe_poses: Sequence[SafePose],
    reference: Any,
    runtime_profile: Any | None = None,
) -> dict[str, Any]:
    runtime = runtime_profile or get_robot_runtime_profile("xarm6")
    out: dict[str, Any] = {}
    print(f"  pd_hold_tau = PD hold torque ({_PD_HOLD_TORQUE_DEF})")
    for pose in safe_poses:
        sample = genesis_pd_hold_torque_at_q(robot, scene, dof_idx, pose.q, runtime_profile=runtime)
        out[pose.name] = sample
        status = "settled" if sample.settled else "NOT settled"
        sat = " SATURATED" if sample.saturated else ""
        print(f"  [{pose.name}] pd_hold_tau={format_torque_row(sample.pd_hold_tau)}  ({status}{sat})")
        if reference is not None:
            try:
                g_ref = reference.gravity(sample.q_actual)
                print(f"    reference_G={format_torque_row(g_ref)}")
                static = build_static_pose_analysis(
                    pose.name,
                    pose.q,
                    sample,
                    runtime_profile=runtime,
                    reference=reference,
                )
                parts = []
                for layer in static.layers:
                    tag = layer.severity.upper()
                    if layer.severity != "pass":
                        parts.append(f"{layer.layer}={tag}({layer.l2_err:.3f})")
                if parts:
                    print(f"    static: {' '.join(parts)}")
            except Exception as exc:
                print(f"    [WARN] MuJoCo reference gravity failed: {exc}")
    return out


def _read_session_q_for_path(session: Any, dof: int) -> tuple[FloatArray | None, str | None]:
    from ufactory.hardware.session import read_session_q_for_path

    return read_session_q_for_path(session, dof)


def _sdk_path_z_reasons(
    session: Any,
    start_q: Sequence[float] | npt.NDArray[Any],
    target_q: Sequence[float] | npt.NDArray[Any],
    z_min_mm: float,
    steps: int = 10,
) -> list[str]:
    from ufactory.hardware.session import sdk_path_z_reasons

    return sdk_path_z_reasons(session, start_q, target_q, z_min_mm=z_min_mm, steps=steps)


def _check_controller_tcp_offset_z(
    session: Any,
    safe_poses: Sequence[SafePose],
    home_qpos: Sequence[float],
) -> list[str]:
    from ufactory.hardware.session import controller_tool_z_issues

    targets = [("home", np.asarray(home_qpos, dtype=np.float64)), *((p.name, p.q) for p in safe_poses)]
    return controller_tool_z_issues(session.arm, targets)


def _hardware_path_reasons_by_waypoint(
    *,
    session: Any,
    robot: Any,
    scene: Any,
    ee_link: Any,
    dof_idx: Any,
    start_q: Sequence[float] | npt.NDArray[Any],
    target_q: Sequence[float] | npt.NDArray[Any],
    joint_lower: Sequence[float] | npt.NDArray[Any],
    joint_upper: Sequence[float] | npt.NDArray[Any],
    z_min_mm: float,
    move_strategy: str,
) -> list[str]:
    from ufactory.hardware.session import build_motion_waypoints

    start_arr = np.asarray(start_q, dtype=np.float64).reshape(-1)
    target_arr = np.asarray(target_q, dtype=np.float64).reshape(-1)
    if (
        start_arr.shape != target_arr.shape
        or start_arr.size == 0
        or not bool(np.all(np.isfinite(start_arr)))
        or not bool(np.all(np.isfinite(target_arr)))
    ):
        return ["path endpoint invalid or contains NaN or infinity"]
    waypoints = build_motion_waypoints(start_arr, target_arr, strategy=move_strategy)
    reasons: list[str] = []
    segment_start = start_arr
    for i, waypoint in enumerate(waypoints, start=1):
        segment_reasons: list[str] = []
        segment_reasons.extend(check_joint_limit_path(segment_start, waypoint, joint_lower, joint_upper))
        if not segment_reasons:
            segment_reasons.extend(
                check_genesis_path_z(
                    robot,
                    scene,
                    ee_link,
                    dof_idx,
                    segment_start,
                    waypoint,
                    z_min_mm=z_min_mm,
                )
            )
            segment_reasons.extend(_sdk_path_z_reasons(session, segment_start, waypoint, z_min_mm))
        if segment_reasons:
            reasons.extend(f"waypoint {i}/{len(waypoints)} [{move_strategy}]: {reason}" for reason in segment_reasons)
            break
        segment_start = waypoint
    return reasons


def _make_unsafe_sample(
    pose: SafePose,
    genesis_sample: Any,
    *,
    skip_reason: str,
    notes: list[str],
) -> DynamicsSample:
    return DynamicsSample(
        pose=pose.name,
        q=pose.q,
        ee_z_mm=pose.ee_z_mm,
        status=ValidationStatus.UNSAFE,
        settled=False,
        saturated=genesis_sample.saturated,
        q_actual=genesis_sample.q_actual,
        qvel=genesis_sample.qvel,
        pd_hold_tau=genesis_sample.pd_hold_tau,
        actual_dof_force=genesis_sample.actual_dof_force,
        mass_matrix=genesis_sample.mass_matrix,
        skip_reason=skip_reason,
        notes=notes,
    )


def build_hardware_check_parser() -> argparse.ArgumentParser:
    from ufactory.hardware.session import MOVE_STRATEGIES, MOVE_STRATEGY_DIRECT

    parser = argparse.ArgumentParser(
        prog="dynamics-hardware-check",
        description=f"UFACTORY Genesis vs real static torque validation. PD hold torque: {_PD_HOLD_TORQUE_DEF}",
        allow_abbrev=False,
    )
    add_robot_arg(parser, default="xarm6")
    add_ip_arg(parser, help="xArm IP or XARM_IP (required unless --dry-run)")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Genesis torques + safe poses only")
    add_confirm_real_arg(parser, help="Required before any controller operation")
    mode_group.add_argument(
        "--hold-current-only",
        action="store_true",
        help="Read current controller settings, joint torque, and current without changing configuration",
    )
    add_kinematics_calibration_args(
        parser,
        include_dir=True,
        include_force=True,
        include_nominal=True,
        include_output_dir=True,
        include_robot_model=True,
    )
    parser.add_argument("--z-min-mm", type=float, default=None, help="Minimum EE z (mm); default from robot profile")
    add_joint_speed_arg(parser, help="Joint speed (rad/s) for real moves; default from robot profile")
    parser.add_argument(
        "--move-strategy",
        choices=MOVE_STRATEGIES,
        default=MOVE_STRATEGY_DIRECT,
        help="Real robot joint move strategy; default direct",
    )
    parser.add_argument("--sample-duration", type=float, default=3.0, help="Seconds of hold samples per pose")
    parser.add_argument("--sample-poll", type=float, default=0.1, help="Seconds between hold samples")
    parser.add_argument("--repeats", type=int, default=1, help="Hardware repeats per pose")
    parser.add_argument("--poses", type=str, default=None, help="Comma-separated pose names to run")
    parser.add_argument("--include-stress", action="store_true", help="Include stress/saturation pose set")
    parser.add_argument("--require-reference", action="store_true", help="Fail if MuJoCo reference is unavailable")
    parser.add_argument(
        "--dynamics-profile",
        choices=VALID_DYNAMICS_PROFILES,
        default=DYNAMICS_PROFILE_COMPENSATED,
        help="Arm joint dynamics profile: compensated (default) or raw (full dry friction)",
    )
    parser.add_argument(
        "--dynamics-calibration",
        type=str,
        default=None,
        help="Optional per-unit schema-v1 dynamics calibration YAML (validated against robot & SN)",
    )
    parser.add_argument(
        "--zero-joint-frictionloss",
        action="store_true",
        help="Set per-joint frictionloss to 0 for this run (friction-noise-floor control run)",
    )
    parser.add_argument(
        "--strict-static",
        action="store_true",
        help="Treat L2/L3 static layer warnings as FAIL (default: L1 only)",
    )
    parser.add_argument(
        "--strict-static-layers",
        type=str,
        default=None,
        help="Subset for --strict-static: l2a,l2b,l3a,l3b or l2,l3,all (default: all L2/L3)",
    )
    parser.add_argument("--report", type=str, default=None, help="CSV report output path")
    parser.add_argument("--jsonl-report", type=str, default=None, help="JSONL report output path")
    add_backend_arg(parser, default="gpu")
    add_viewer_arg(parser, default_open=False, help="Genesis viewer")
    return parser


def _resolve_hardware_check_mode(args: argparse.Namespace) -> Literal["dry-run", "hold-current-only", "hardware"]:
    if bool(getattr(args, "dry_run", False)):
        return "dry-run"
    if bool(getattr(args, "hold_current_only", False)):
        return "hold-current-only"
    return "hardware"


def _run_hold_current_only(*, ip: str, runtime: Any) -> int:
    from ufactory.hardware.session import (
        RealRobotSession,
        controller_settings_changes,
        read_controller_settings,
    )

    session = RealRobotSession(ip, robot_key=runtime.model.key, home_qpos=runtime.arm.home_qpos)
    try:
        before = read_controller_settings(session.arm)
        session.print_config()
        q, qvel, tau = session.get_joint_states()
        tau_direct = session.get_joints_torque()
        current = session.get_joint_currents_optional()
        if before.report_tau_or_i == 0:
            effort_note = "controller model G at steady hold, report_tau_or_i=0"
        elif before.report_tau_or_i == 1:
            effort_note = "motor current, report_tau_or_i=1"
        else:
            effort_note = "controller joint_states effort"
        print(f"\nCurrent q          : {format_torque_row(q)}")
        print(f"Current dq         : {format_torque_row(qvel)}")
        print(f"joint_states effort: {format_torque_row(tau)}  ({effort_note})")
        if tau_direct is not None:
            print(f"get_joints_torque  : {format_torque_row(tau_direct)}")
        if current is not None:
            print(f"actual_current [A] : {format_torque_row(current)}")
            tau_cur = motor_current_to_torque(current, runtime)
            if tau_cur is not None:
                print(f"Kt * current  [Nm] : {format_torque_row(tau_cur)}  (physical motor torque in G +/- friction)")
        changes = controller_settings_changes(before, read_controller_settings(session.arm))
        if changes:
            raise RuntimeError(
                "read-only hold-current query unexpectedly altered controller settings: " + "; ".join(changes)
            )
        return 0
    finally:
        session.disconnect()


def main_hardware_check(argv: Sequence[str] | None = None) -> int:
    from ufactory.hardware.session import PreMotionCheckError, RealRobotSession, RobotMotionError
    from ufactory.kinematics.calibration import (
        get_robot_sn,
        log_kinematics_sn_status,
        prepare_robot_model_for_verification,
        validate_kinematics_calibration_request,
    )

    parser = build_hardware_check_parser()
    args = parser.parse_args(argv)
    mode = _resolve_hardware_check_mode(args)
    if mode != "dry-run" and not args.confirm_real:
        parser.error("v0.2.5 requires --confirm-real before dynamics controller access")
    ip: str | None = None
    if mode != "dry-run":
        ip = resolve_ip(
            args.ip,
            parser=parser,
            required=True,
            allow_env=True,
            message="--ip or XARM_IP is required unless --dry-run",
        )
    runtime = get_robot_runtime_profile(args.robot)
    if mode == "hold-current-only":
        assert ip is not None
        return _run_hold_current_only(ip=ip, runtime=runtime)

    strict_layers = parse_strict_static_layers(args.strict_static_layers) if args.strict_static else frozenset()
    if args.z_min_mm is None:
        args.z_min_mm = runtime.dynamics.default_z_min_mm
    speed_rad_s = (
        runtime.dynamics.default_move_speed_rad_s if args.joint_speed_rad_s is None else args.joint_speed_rad_s
    )

    if mode == "hardware" and not runtime.dynamics.supports_hardware_validation:
        parser.error(f"{runtime.model.key} has no hardware dynamics validation pose profile yet")

    if args.z_min_mm < 50.0:
        print(f"[WARN] z_min={args.z_min_mm:.1f} mm is a low-margin hardware mode")

    resolved_sn: str | None = None
    if ip and args.kinematics_yaml is None and not args.nominal_urdf:
        from ufactory.kinematics.calibration import resolve_kinematics_suffix_from_ip

        suffix, sn = resolve_kinematics_suffix_from_ip(
            ip,
            runtime.model.robot_name,
            kinematics_suffix=args.kinematics_suffix,
            kinematics_yaml=args.kinematics_yaml,
        )
        resolved_sn = sn or None
        args.kinematics_suffix = suffix
        if suffix:
            print(f"kinematics_suffix: {suffix} (auto from SN {sn})")

    urdf_path_str, kinematics_yaml_path = prepare_robot_model_for_verification(
        args.robot_model,
        args.kinematics_yaml,
        args.kinematics_suffix,
        args.kinematics_yaml_dir,
        default_base_urdf=robot_urdf(runtime.model.key),
        robot_name=runtime.model.robot_name,
        joint_count=runtime.model.dof,
        output_dir=args.calibrated_output_dir,
        serial_number=resolved_sn,
    )

    dyn_calib: DynamicsCalibration | None = None
    if args.dynamics_calibration:
        dyn_calib = load_dynamics_calibration(
            args.dynamics_calibration,
            robot_key=runtime.model.key,
            serial_number=resolved_sn,
        )

    print("=" * 78)
    print(f"{runtime.model.key} Static Dynamics Validation: Genesis PD hold vs Real Robot")
    print(f"PD hold torque: {_PD_HOLD_TORQUE_DEF}")
    print("=" * 78)
    print(f"URDF : {urdf_path_str}")
    if kinematics_yaml_path:
        print(f"Calib: {kinematics_yaml_path}")
    if dyn_calib is not None:
        print(f"DynCl: {dyn_calib.source_path} (SN={dyn_calib.serial_number})")
    print(
        f"z_min: {args.z_min_mm:.1f} mm  speed: {speed_rad_s:.4f} rad/s  move_strategy: {args.move_strategy}  "
        f"dynamics_profile: {args.dynamics_profile}  zero_joint_frictionloss: {args.zero_joint_frictionloss}"
    )

    urdf_issues = validate_urdf_dynamics(urdf_path_str)
    errors = [i for i in urdf_issues if i.severity == "ERROR"]
    if urdf_issues:
        print("\n--- URDF dynamics static checks ---")
        for issue in urdf_issues:
            print(f"  [{issue.severity}] {issue.item}: {issue.message}")
    if errors:
        print("[FAIL] URDF dynamics static checks contain errors")
        return 1

    configs = dynamics_default_configs(runtime.model.key, include_stress=args.include_stress)
    configs, missing = _select_poses(configs, args.poses)
    if missing:
        print(f"[WARN] Requested poses not found: {sorted(missing)}")
    if not configs:
        print("[FAIL] No poses selected")
        return 1

    print("\n--- Building Genesis scene ---")
    with genesis_dynamics_scene(
        urdf_path_str,
        runtime_profile=runtime,
        show_viewer=args.visual,
        backend=args.backend,
        zero_joint_frictionloss=args.zero_joint_frictionloss,
        dynamics_profile=args.dynamics_profile,
        dynamics_calibration=dyn_calib,
    ) as (scene, robot, ee_link, dof_idx):
        ee_z_table = compute_ee_z_table_from_sim(robot, scene, ee_link, dof_idx, configs)
        safe_poses, rejected = filter_safe_configs(configs, ee_z_table, args.z_min_mm)

        print("\n--- Safe pose filter (Genesis link6 z) ---")
        print_safe_pose_table(safe_poses, rejected)
        if not safe_poses:
            print("[FAIL] No safe poses after z filter")
            return 1

        reference = load_reference_backend(urdf_path_str, required=args.require_reference)
        if reference is None:
            print("[WARN] MuJoCo reference unavailable; continuing without independent G(q)/M(q)")

        print("\n--- Genesis PD hold torques (torques to maintain target joint angles) ---")
        genesis_data = _run_genesis_samples(scene, robot, dof_idx, safe_poses, reference, runtime)

        session: RealRobotSession | None = None
        motion_started = False
        hardware_abort = False
        home_return_unsafe = False
        path_checks: list[dict[str, Any]] = []
        results: list[DynamicsSample] = []
        run_config = make_run_config(
            robot_key=runtime.model.key,
            urdf_path=urdf_path_str,
            kinematics_yaml_path=kinematics_yaml_path,
            mode="dry-run" if mode == "dry-run" else "hardware",
        )
        run_config.robot_sn = resolved_sn or run_config.robot_sn

        try:
            if mode == "dry-run":
                for pose in safe_poses:
                    ref_g = reference.gravity(genesis_data[pose.name].q_actual) if reference is not None else None
                    results.append(
                        build_dynamics_sample(
                            pose,
                            genesis_data[pose.name],
                            runtime_profile=runtime,
                            reference_gravity_tau=ref_g,
                            reference=reference,
                            skip_reason="dry-run",
                        )
                    )
            else:
                assert ip is not None
                session = RealRobotSession(ip, robot_key=runtime.model.key, home_qpos=runtime.arm.home_qpos)
                offset_z_issues = _check_controller_tcp_offset_z(session, safe_poses, runtime.arm.home_qpos)
                if offset_z_issues:
                    session.print_config()
                    print(
                        "\n[FAIL] Controller has non-zero tcp_offset and failed EE z > 0 precheck; "
                        "real robot will not move:"
                    )
                    for offset_issue in offset_z_issues[:5]:
                        print(f"  - {offset_issue}")
                    print(
                        "[HINT] Remove the end-effector and clear controller tcp_offset "
                        "before running dynamics-hardware-check."
                    )
                    return 1
                session.configure_for_dynamics()
                session.print_config()
                run_config = make_run_config(
                    robot_key=runtime.model.key,
                    urdf_path=urdf_path_str,
                    kinematics_yaml_path=kinematics_yaml_path,
                    mode="hardware",
                    session=session,
                )

                sn = get_robot_sn(session.arm)
                run_config.robot_sn = sn or run_config.robot_sn
                if dyn_calib is not None:
                    dyn_calib.validate_serial(sn)
                validate_kinematics_calibration_request(
                    sn,
                    runtime.model.robot_name,
                    kinematics_yaml=args.kinematics_yaml,
                    kinematics_suffix=args.kinematics_suffix,
                    allow_sn_override=args.force_kinematics,
                )
                log_kinematics_sn_status(
                    sn,
                    runtime.model.robot_name,
                    kinematics_yaml=kinematics_yaml_path,
                    kinematics_suffix=args.kinematics_suffix,
                    allow_sn_override=args.force_kinematics,
                )

                joint_lower, joint_upper = parse_joint_limits(urdf_path_str, runtime.arm.joint_names)
                print("\n--- Hardware sampling ---")
                last_pose_name = "measured_initial"
                for pose in safe_poses:
                    if hardware_abort:
                        break
                    for repeat_i in range(args.repeats):
                        phase = "ingress" if not motion_started else "transition"
                        genesis_sample = genesis_data[pose.name]
                        q_now, q_err = _read_session_q_for_path(session, runtime.model.dof)
                        if q_now is None:
                            reason_text = q_err or "invalid joint feedback"
                            path_checks.append(
                                {
                                    "phase": phase,
                                    "from_pose": last_pose_name,
                                    "to_pose": pose.name,
                                    "repeat": repeat_i + 1,
                                    "move_strategy": args.move_strategy,
                                    "start_q": None,
                                    "target_q": np.asarray(pose.q, dtype=np.float64).tolist(),
                                    "passed": False,
                                    "reasons": [reason_text],
                                }
                            )
                            print(
                                f"\n[FAIL] {phase} path check failed ({last_pose_name} -> {pose.name}): {reason_text}"
                            )
                            results.append(
                                _make_unsafe_sample(
                                    pose,
                                    genesis_sample,
                                    skip_reason="unsafe",
                                    notes=[reason_text],
                                )
                            )
                            hardware_abort = True
                            break
                        unsafe = _hardware_path_reasons_by_waypoint(
                            session=session,
                            robot=robot,
                            scene=scene,
                            ee_link=ee_link,
                            dof_idx=dof_idx,
                            start_q=q_now,
                            target_q=pose.q,
                            joint_lower=joint_lower,
                            joint_upper=joint_upper,
                            z_min_mm=args.z_min_mm,
                            move_strategy=args.move_strategy,
                        )
                        check_entry: dict[str, Any] = {
                            "phase": phase,
                            "from_pose": last_pose_name,
                            "to_pose": pose.name,
                            "repeat": repeat_i + 1,
                            "move_strategy": args.move_strategy,
                            "start_q": np.asarray(q_now, dtype=np.float64).tolist(),
                            "target_q": np.asarray(pose.q, dtype=np.float64).tolist(),
                            "passed": not unsafe,
                            "reasons": list(unsafe),
                        }
                        path_checks.append(check_entry)
                        if unsafe:
                            print(f"  [{pose.name}] repeat {repeat_i + 1}: UNSAFE; " + "; ".join(unsafe[:2]))
                            results.append(
                                _make_unsafe_sample(
                                    pose,
                                    genesis_sample,
                                    skip_reason="unsafe",
                                    notes=unsafe,
                                )
                            )
                            if not motion_started:
                                hardware_abort = True
                                break
                            continue
                        gate = evaluate_pd_hold_gate(
                            genesis_sample,
                            pose.q,
                            runtime_profile=runtime,
                            reference=reference,
                        )
                        if gate.block_hardware:
                            status = (
                                ValidationStatus.NOT_SETTLED
                                if not genesis_sample.settled
                                else ValidationStatus.SATURATED
                            )
                            print(
                                f"  [{pose.name}] repeat {repeat_i + 1}: {status.value}; "
                                f"Genesis PD hold check failed (not settled or saturated); not moving hardware"
                            )
                            results.append(
                                DynamicsSample(
                                    pose=pose.name,
                                    q=pose.q,
                                    ee_z_mm=pose.ee_z_mm,
                                    status=status,
                                    settled=genesis_sample.settled,
                                    saturated=genesis_sample.saturated,
                                    q_actual=genesis_sample.q_actual,
                                    qvel=genesis_sample.qvel,
                                    pd_hold_tau=genesis_sample.pd_hold_tau,
                                    actual_dof_force=genesis_sample.actual_dof_force,
                                    mass_matrix=genesis_sample.mass_matrix,
                                    skip_reason=status.value.lower(),
                                )
                            )
                            continue

                        genesis_for_compare = genesis_sample_for_torque_compare(genesis_sample, gate)
                        if gate.reason == "pd_tracking_saturation":
                            print(
                                f"  [{pose.name}] Genesis PD tracking saturation at joints "
                                f"{list(gate.tracking_limited_joints)}; ref_G(target) used for theory torque"
                            )

                        print(f"  Moving to [{pose.name}] repeat {repeat_i + 1}/{args.repeats} ...")
                        try:
                            real = session.sample_at_hold(
                                pose.q,
                                speed_rad_s=speed_rad_s,
                                move_strategy=args.move_strategy,
                                sample_duration_s=args.sample_duration,
                                sample_poll_s=args.sample_poll,
                                expected_start_q=q_now,
                            )
                            motion_started = True
                        except PreMotionCheckError as exc:
                            print(f"  [{pose.name}] repeat {repeat_i + 1}: UNSAFE; pre-motion check failed: {exc}")
                            check_entry["passed"] = False
                            check_entry["reasons"].append(str(exc))
                            results.append(
                                _make_unsafe_sample(
                                    pose,
                                    genesis_sample,
                                    skip_reason="pre_motion_check_failed",
                                    notes=[str(exc)],
                                )
                            )
                            hardware_abort = True
                            break
                        except RobotMotionError as exc:
                            motion_started = True
                            print(f"  [{pose.name}] repeat {repeat_i + 1}: UNSAFE; motion failed: {exc}")
                            results.append(
                                _make_unsafe_sample(
                                    pose,
                                    genesis_sample,
                                    skip_reason="motion_error",
                                    notes=[str(exc)],
                                )
                            )
                            hardware_abort = True
                            break
                        last_pose_name = pose.name
                        ref_g = reference.gravity(real.q) if reference is not None else None
                        sample = build_dynamics_sample(
                            pose,
                            genesis_for_compare,
                            runtime_profile=runtime,
                            tau_real=real.tau,
                            tau_real_median=real.tau_median,
                            tau_real_std=real.tau_std,
                            tau_real_min=real.tau_min,
                            tau_real_max=real.tau_max,
                            tau_direct=real.tau_direct,
                            current_real=real.current,
                            current_real_median=real.current_median,
                            current_real_std=real.current_std,
                            current_real_min=real.current_min,
                            current_real_max=real.current_max,
                            n_real_samples=real.n_samples,
                            reference_gravity_tau=ref_g,
                            reference=reference,
                            skip_reason="" if real.settled else "not settled",
                        )
                        if not real.settled and sample.status == ValidationStatus.INSUFFICIENT_DATA:
                            sample.status = ValidationStatus.NOT_SETTLED
                        print(f"  [{pose.name}] tau_real_mean={format_torque_row(real.tau)}  [{sample.status.value}]")
                        if sample.tau_current_real is not None:
                            print(
                                f"    Kt*I={format_torque_row(sample.tau_current_real)}  "
                                f"[band={sample.tau_current_band_status.upper()} excess_l2={sample.tau_current_excess_l2:.3f} Nm]"
                            )
                        results.append(sample)

                if motion_started and not hardware_abort:
                    home_q = np.asarray(runtime.arm.home_qpos, dtype=np.float64)
                    q_now, q_err = _read_session_q_for_path(session, runtime.model.dof)
                    if q_now is None:
                        home_check: dict[str, Any] = {
                            "phase": "return_home",
                            "from_pose": last_pose_name,
                            "to_pose": "home",
                            "repeat": None,
                            "move_strategy": args.move_strategy,
                            "start_q": None,
                            "target_q": home_q.tolist(),
                            "passed": False,
                            "reasons": [q_err or "invalid joint feedback"],
                        }
                        path_checks.append(home_check)
                        home_return_unsafe = True
                        print(
                            "\n[FAIL] return_home path check failed; leaving arm stationary without returning home: "
                            + "; ".join(home_check["reasons"][:3])
                        )
                    else:
                        home_unsafe = _hardware_path_reasons_by_waypoint(
                            session=session,
                            robot=robot,
                            scene=scene,
                            ee_link=ee_link,
                            dof_idx=dof_idx,
                            start_q=q_now,
                            target_q=home_q,
                            joint_lower=joint_lower,
                            joint_upper=joint_upper,
                            z_min_mm=args.z_min_mm,
                            move_strategy=args.move_strategy,
                        )
                        home_check = {
                            "phase": "return_home",
                            "from_pose": last_pose_name,
                            "to_pose": "home",
                            "repeat": None,
                            "move_strategy": args.move_strategy,
                            "start_q": np.asarray(q_now, dtype=np.float64).tolist(),
                            "target_q": home_q.tolist(),
                            "passed": not home_unsafe,
                            "reasons": list(home_unsafe),
                        }
                        path_checks.append(home_check)
                        if home_unsafe:
                            home_return_unsafe = True
                            print(
                                "\n[FAIL] return_home path check failed; leaving arm stationary without returning home: "
                                + "; ".join(home_unsafe[:3])
                            )
                        else:
                            try:
                                print("\n--- Returning to home ---")
                                session.return_home(
                                    speed_rad_s=speed_rad_s,
                                    move_strategy=args.move_strategy,
                                    expected_start_q=q_now,
                                )
                            except Exception as exc:
                                home_return_unsafe = True
                                home_check["passed"] = False
                                home_check["reasons"].append(f"return_home failed: {exc}")
                                print(f"\n[FAIL] return_home failed: {exc}")

        finally:
            if session is not None:
                session.disconnect()

        run_config.joint_armature = read_joint_armature(robot, dof_idx).tolist()
        run_config.joint_damping = read_joint_damping(robot, dof_idx).tolist()
        run_config.joint_frictionloss = read_joint_frictionloss(robot, dof_idx).tolist()

    print_compare_table(results, runtime_profile=runtime)
    _, strict_static_fail = print_static_layer_summary(results, strict_layers=strict_layers)

    stamp = now_stamp()
    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity=run_config.robot_sn or runtime.model.key,
        report=args.report,
        jsonl_report=args.jsonl_report,
        stamp=stamp,
    )
    run_config.dynamics_profile = args.dynamics_profile
    run_config.dynamics_calibration_path = dyn_calib.source_path if dyn_calib is not None else None
    run_config.dynamics_calibration_sha256 = dyn_calib.sha256 if dyn_calib is not None else None
    run_config.path_checks = path_checks or None
    write_csv_report(results, csv_path, runtime_profile=runtime)
    write_jsonl_report(results, jsonl_path, run_config=run_config, urdf_issues=urdf_issues, runtime_profile=runtime)
    plot_written = write_torque_plot(results, plot_path, runtime_profile=runtime)
    print(f"\nCSV report  : {csv_path}")
    print(f"JSONL report: {jsonl_path}")
    if plot_written:
        print(f"Torque plot : {plot_path}")
    else:
        print("Torque plot : skipped (no SDK torque data)")

    if mode == "dry-run":
        print("\n[OK] Dry-run complete (Genesis quantities only)")
        if strict_static_fail:
            print("[FAIL] --strict-static: one or more L2/L3 layers exceeded thresholds")
            return 1
        return 0

    eval_results = [
        r
        for r in results
        if r.status not in {ValidationStatus.NOT_SETTLED, ValidationStatus.SATURATED, ValidationStatus.UNSAFE}
    ]
    n_pass = sum(1 for r in eval_results if r.status == ValidationStatus.PASS)
    n_total = len(eval_results)
    n_unsafe = sum(1 for r in results if r.status == ValidationStatus.UNSAFE)
    all_passed = n_total > 0 and n_pass == n_total and n_unsafe == 0
    print("\n" + "=" * 78)
    print(f"SUMMARY: {n_pass}/{n_total} evaluated poses passed")
    if n_unsafe:
        print(f"UNSAFE: {n_unsafe} poses skipped/aborted")
    print(f"Overall: {'PASS' if all_passed and not strict_static_fail and not home_return_unsafe else 'FAIL'}")
    if strict_static_fail:
        print("STATIC: FAIL (--strict-static L2/L3 thresholds exceeded)")
    if home_return_unsafe:
        print("RETURN_HOME: FAIL (unsafe return path; left stationary)")
    print("=" * 78)
    return 0 if all_passed and not strict_static_fail and not home_return_unsafe else 1


def build_sim_check_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dynamics-sim-check",
        description=f"UFACTORY Genesis dynamics simulation regression. PD hold torque: {_PD_HOLD_TORQUE_DEF}",
        allow_abbrev=False,
    )
    add_robot_arg(parser, default="xarm6")
    add_ip_arg(parser, help="Optional robot IP to auto-resolve kinematics suffix from SN (explicit --ip only)")
    add_kinematics_calibration_args(
        parser,
        include_dir=True,
        include_force=False,
        include_nominal=True,
        include_output_dir=True,
        include_robot_model=True,
    )
    parser.add_argument("--z-min-mm", type=float, default=None)
    parser.add_argument("--random-count", type=int, default=100)
    parser.add_argument("--require-reference", action="store_true", help="Fail if MuJoCo reference is unavailable")
    parser.add_argument(
        "--dynamics-profile",
        choices=VALID_DYNAMICS_PROFILES,
        default=DYNAMICS_PROFILE_COMPENSATED,
        help="Arm joint dynamics profile: compensated (default) or raw (full dry friction)",
    )
    parser.add_argument(
        "--dynamics-calibration",
        type=str,
        default=None,
        help="Optional per-unit schema-v1 dynamics calibration YAML (validated against robot & SN)",
    )
    parser.add_argument(
        "--zero-joint-frictionloss",
        action="store_true",
        help="Set per-joint frictionloss to 0 for this run (friction-noise-floor control run)",
    )
    parser.add_argument(
        "--strict-static",
        action="store_true",
        help="Treat L2/L3 static layer warnings as FAIL (default: L1 only)",
    )
    parser.add_argument(
        "--strict-static-layers",
        type=str,
        default=None,
        help="Subset for --strict-static: l2a,l2b,l3a,l3b or l2,l3,all (default: all L2/L3)",
    )
    parser.add_argument("--report", type=str, default=None)
    parser.add_argument("--jsonl-report", type=str, default=None)
    add_backend_arg(parser, default="gpu")
    return parser


def main_sim_check(argv: Sequence[str] | None = None) -> int:
    from ufactory.kinematics.calibration import prepare_robot_model_for_verification, resolve_kinematics_suffix_from_ip

    parser = build_sim_check_parser()
    args = parser.parse_args(argv)
    # Simulation mode never inherits XARM_IP from the environment implicitly.
    ip = resolve_ip(args.ip, allow_env=False)
    runtime = get_robot_runtime_profile(args.robot)
    strict_layers = parse_strict_static_layers(args.strict_static_layers) if args.strict_static else frozenset()
    if args.z_min_mm is None:
        args.z_min_mm = runtime.dynamics.default_z_min_mm

    resolved_sn: str | None = None
    if ip and args.kinematics_yaml is None and not args.nominal_urdf:
        suffix, sn = resolve_kinematics_suffix_from_ip(
            ip,
            runtime.model.robot_name,
            kinematics_suffix=args.kinematics_suffix,
            kinematics_yaml=args.kinematics_yaml,
        )
        resolved_sn = sn or None
        args.kinematics_suffix = suffix
        if suffix:
            print(f"kinematics_suffix: {suffix} (auto from SN {sn})")

    urdf_path_str, kinematics_yaml_path = prepare_robot_model_for_verification(
        args.robot_model,
        args.kinematics_yaml,
        args.kinematics_suffix,
        args.kinematics_yaml_dir,
        default_base_urdf=robot_urdf(runtime.model.key),
        robot_name=runtime.model.robot_name,
        joint_count=runtime.model.dof,
        output_dir=args.calibrated_output_dir,
    )
    issues = validate_urdf_dynamics(urdf_path_str)
    errors = [i for i in issues if i.severity == "ERROR"]
    if errors:
        for issue in errors:
            print(f"[ERROR] {issue.item}: {issue.message}")
        return 1

    lower, upper = parse_joint_limits(urdf_path_str, runtime.arm.joint_names)
    lower = np.where(np.isfinite(lower), lower, -1.0)
    upper = np.where(np.isfinite(upper), upper, 1.0)
    rng = np.random.default_rng(42)
    random_configs = [
        (f"random_{i:03d}", rng.uniform(lower + 0.05, upper - 0.05).astype(np.float64))
        for i in range(max(0, args.random_count))
    ]
    configs = merge_test_configs(dynamics_default_configs(runtime.model.key), random_configs)

    dyn_calib: DynamicsCalibration | None = None
    if args.dynamics_calibration:
        dyn_calib = load_dynamics_calibration(
            args.dynamics_calibration,
            robot_key=runtime.model.key,
            serial_number=resolved_sn,
        )

    stamp = now_stamp()
    run_config = make_run_config(
        robot_key=runtime.model.key,
        urdf_path=urdf_path_str,
        kinematics_yaml_path=kinematics_yaml_path,
        mode="sim",
    )
    run_config.robot_sn = resolved_sn or run_config.robot_sn
    run_config.dynamics_profile = args.dynamics_profile
    run_config.dynamics_calibration_path = dyn_calib.source_path if dyn_calib is not None else None
    run_config.dynamics_calibration_sha256 = dyn_calib.sha256 if dyn_calib is not None else None

    with genesis_dynamics_scene(
        urdf_path_str,
        runtime_profile=runtime,
        backend=args.backend,
        zero_joint_frictionloss=args.zero_joint_frictionloss,
        dynamics_profile=args.dynamics_profile,
        dynamics_calibration=dyn_calib,
    ) as (scene, robot, ee_link, dof_idx):
        ee_z_table = compute_ee_z_table_from_sim(robot, scene, ee_link, dof_idx, configs)
        safe_poses, rejected = filter_safe_configs(configs, ee_z_table, args.z_min_mm)
        print_safe_pose_table(safe_poses, rejected[:10])
        reference = load_reference_backend(urdf_path_str, required=args.require_reference)

        results: list[DynamicsSample] = []
        for pose in safe_poses:
            gs_sample = genesis_pd_hold_torque_at_q(robot, scene, dof_idx, pose.q, runtime_profile=runtime)
            ref_g = reference.gravity(gs_sample.q_actual) if reference is not None else None
            results.append(
                build_dynamics_sample(
                    pose,
                    gs_sample,
                    runtime_profile=runtime,
                    reference_gravity_tau=ref_g,
                    reference=reference,
                    skip_reason="sim-only",
                )
            )
        run_config.joint_armature = read_joint_armature(robot, dof_idx).tolist()
        run_config.joint_damping = read_joint_damping(robot, dof_idx).tolist()
        run_config.joint_frictionloss = read_joint_frictionloss(robot, dof_idx).tolist()

    print_compare_table(results, runtime_profile=runtime)
    _, strict_static_fail = print_static_layer_summary(results, strict_layers=strict_layers)

    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity=run_config.robot_sn or runtime.model.key,
        report=args.report,
        jsonl_report=args.jsonl_report,
        stamp=stamp,
    )
    write_csv_report(results, csv_path, runtime_profile=runtime)
    write_jsonl_report(results, jsonl_path, run_config=run_config, urdf_issues=issues, runtime_profile=runtime)
    plot_written = write_torque_plot(results, plot_path, runtime_profile=runtime)
    n_bad = sum(1 for r in results if r.status in {ValidationStatus.NOT_SETTLED, ValidationStatus.SATURATED})
    print(f"Simulation samples: {len(results)}, unstable/saturated: {n_bad}")
    print(f"CSV report  : {csv_path}")
    print(f"JSONL report: {jsonl_path}")
    if plot_written:
        print(f"Torque plot : {plot_path}")
    else:
        print("Torque plot : skipped (no SDK torque data)")
    if strict_static_fail:
        print("[FAIL] --strict-static: one or more L2/L3 layers exceeded thresholds")
        return 1
    return 0 if n_bad == 0 else 1


@dataclass
class SimCollisionResult:
    pose_name: str
    passed: bool
    error_code: int | None = None
    waypoint_index: int | None = None
    message: str = ""


def run_sim_collision_chain(
    session: Any,
    poses: Sequence[tuple[str, FloatArray]],
    *,
    speed_rad_s: float,
    move_strategy: str,
) -> list[SimCollisionResult]:
    """Move through poses in order without returning home between them."""
    from ufactory.hardware.session import RobotMotionError

    results: list[SimCollisionResult] = []
    for name, q in poses:
        print(f"\n--- [{name}] ---")
        try:
            session.move_to(
                q,
                speed_rad_s=speed_rad_s,
                wait=True,
                move_strategy=move_strategy,
            )
            error_code = int(session.arm.error_code)
            if error_code == 22:
                results.append(
                    SimCollisionResult(
                        pose_name=name,
                        passed=False,
                        error_code=error_code,
                        message="self-collision (error_code=22) after move",
                    )
                )
                print("  FAIL: self-collision error_code=22")
                continue
            results.append(SimCollisionResult(pose_name=name, passed=True))
            print("  PASS")
        except RobotMotionError as exc:
            error_code = int(exc.code)
            results.append(
                SimCollisionResult(
                    pose_name=name,
                    passed=False,
                    error_code=error_code,
                    waypoint_index=exc.waypoint_index,
                    message=str(exc),
                )
            )
            print(f"  FAIL: {exc}")
    return results


def write_sim_collision_report(results: Sequence[SimCollisionResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["pose", "passed", "error_code", "waypoint_index", "message"],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    "pose": row.pose_name,
                    "passed": row.passed,
                    "error_code": row.error_code if row.error_code is not None else "",
                    "waypoint_index": row.waypoint_index if row.waypoint_index is not None else "",
                    "message": row.message,
                }
            )


def build_sim_collision_check_parser() -> argparse.ArgumentParser:
    from ufactory.hardware.session import MOVE_STRATEGIES, MOVE_STRATEGY_DIRECT

    parser = argparse.ArgumentParser(
        prog="dynamics-sim-collision-check",
        description="xArm simulation-mode chained self-collision check for dynamics poses",
        allow_abbrev=False,
    )
    add_ip_arg(parser, help="xArm IP (or set XARM_IP; simulation mode)")
    add_robot_arg(parser, default="xarm6")
    parser.add_argument("--poses", type=str, default=None, help="Comma-separated pose names to run")
    add_joint_speed_arg(parser)
    parser.add_argument(
        "--move-strategy",
        choices=MOVE_STRATEGIES,
        default=MOVE_STRATEGY_DIRECT,
        help="Joint move strategy; default direct",
    )
    parser.add_argument("--report", type=str, default=None, help="CSV report output path")
    return parser


def main_sim_collision_check(argv: Sequence[str] | None = None) -> int:
    from ufactory.hardware.session import RealRobotSession, read_controller_settings

    parser = build_sim_collision_check_parser()
    args = parser.parse_args(argv)
    ip = resolve_ip(
        args.ip,
        parser=parser,
        required=True,
        message="--ip or XARM_IP is required for dynamics-sim-collision-check",
    )
    assert ip is not None

    runtime = get_robot_runtime_profile(args.robot)
    speed_rad_s = (
        runtime.dynamics.default_move_speed_rad_s if args.joint_speed_rad_s is None else args.joint_speed_rad_s
    )
    if not runtime.dynamics.supports_hardware_validation:
        parser.error(f"{runtime.model.key} has no hardware dynamics validation pose profile yet")

    configs = dynamics_default_configs(runtime.model.key)
    configs, missing = _select_poses(configs, args.poses)
    if missing:
        print(f"[WARN] Requested poses not found: {sorted(missing)}")
    if not configs:
        print("[FAIL] No poses selected")
        return 1

    print("=" * 78)
    print(f"{runtime.model.key} Simulation Self-Collision Chain Check")
    print("=" * 78)
    print(f"IP             : {ip}")
    print(f"poses          : {len(configs)}")
    print(f"speed          : {speed_rad_s:.4f} rad/s")
    print(f"move_strategy  : {args.move_strategy}")

    session = RealRobotSession(ip, robot_key=runtime.model.key, home_qpos=runtime.arm.home_qpos)
    settings_before = None
    sim_requested = False
    sc_requested = False
    cleanup_problems: list[str] = []
    try:
        settings_before = read_controller_settings(session.arm)
        session.configure_for_simulation_collision_check()
        session.print_config()

        print("\n--- Moving to home ---")
        session.move_to(
            runtime.arm.home_qpos,
            speed_rad_s=speed_rad_s,
            wait=True,
            move_strategy=args.move_strategy,
        )

        results = run_sim_collision_chain(
            session,
            configs,
            speed_rad_s=speed_rad_s,
            move_strategy=args.move_strategy,
        )
    finally:
        try:
            if settings_before is not None:
                sim_requested = bool(getattr(session, "_sim_collision_sim_requested", True))
                sc_requested = bool(getattr(session, "_sim_collision_sc_requested", True))
                cleanup_problems = session.finish_simulation_collision_check(
                    settings_before,
                    leave_simulation=sim_requested,
                    restore_self_collision=sc_requested,
                    settle_timeout_s=2.0 if (sim_requested or sc_requested) else 0.0,
                )
        except Exception as exc:
            cleanup_problems.append(f"cleanup failed: {exc}")
        finally:
            session.disconnect()
        for problem in cleanup_problems:
            print(f"[WARN] controller not restored: {problem}")
        if settings_before is not None and not cleanup_problems:
            if sim_requested:
                print(
                    "[restore] simulation mode off; tcp_load, gravity_direction, report_tau_or_i and "
                    "self-collision detection read back unchanged"
                )
            else:
                print(
                    "[restore] simulation mode was not entered; tcp_load, gravity_direction, report_tau_or_i and "
                    "self-collision detection read back unchanged"
                )

    n_pass = sum(1 for r in results if r.passed)
    n_fail = len(results) - n_pass
    print("\n" + "=" * 78)
    print(f"SUMMARY: {n_pass}/{len(results)} poses passed, {n_fail} failed")
    for row in results:
        if not row.passed:
            wp = f" waypoint={row.waypoint_index}" if row.waypoint_index is not None else ""
            code = f" error_code={row.error_code}" if row.error_code is not None else ""
            print(f"  FAIL [{row.pose_name}]{wp}{code}: {row.message[:120]}")
    print("=" * 78)

    stamp = now_stamp()
    report_path = Path(args.report) if args.report else Path("reports") / f"dynamics_sim_collision_{stamp}.csv"
    write_sim_collision_report(results, report_path)
    print(f"CSV report: {report_path}")

    if cleanup_problems:
        print("[FAIL] controller settings differ from before the check; inspect them before running motion")
        return 1
    return 0 if n_fail == 0 else 1


def build_report_compare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dynamics-report-compare",
        description="Compare two dynamics validation reports",
        allow_abbrev=False,
    )
    parser.add_argument("old_report")
    parser.add_argument("new_report")
    return parser


def main_report_compare(argv: Sequence[str] | None = None) -> int:
    parser = build_report_compare_parser()
    args = parser.parse_args(argv)

    old_records = read_report_records(args.old_report)
    new_records = read_report_records(args.new_report)
    stats = compare_report_records(old_records, new_records)
    print(
        f"{'Joint':>5} {'old_bias':>10} {'new_bias':>10} {'d_bias':>10} {'old_rmse':>10} {'new_rmse':>10} {'d_rmse':>10}"
    )
    for row in stats:
        print(
            f"J{int(row['joint']):<4} "
            f"{row['old_bias']:10.4f} {row['new_bias']:10.4f} {row['bias_delta']:10.4f} "
            f"{row['old_rmse']:10.4f} {row['new_rmse']:10.4f} {row['rmse_delta']:10.4f}"
        )
    return 0

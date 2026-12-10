"""CLI entry point for ``observe-hold-current``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from ufactory.cli.args import (
    add_confirm_real_arg,
    add_ip_arg,
    add_joint_speed_arg,
    add_kinematics_calibration_args,
    add_robot_arg,
    resolve_ip,
)
from ufactory.dynamics.poses import dynamics_default_configs
from ufactory.dynamics.reference import load_reference_backend
from ufactory.dynamics.report import now_stamp
from ufactory.hardware.observe import (
    HoldObserveSummary,
    analyze_hold_timeseries,
    chain_poses_up_to,
    print_summary,
    run_hold_context,
    select_pose_q,
    write_timeseries_rows_csv,
)
from ufactory.hardware.session import HoldTimeSeriesSample, RealRobotSession, controller_tool_z_issues
from ufactory.kinematics.calibration import (
    get_robot_sn,
    log_kinematics_sn_status,
    prepare_robot_model_for_verification,
    validate_kinematics_calibration_request,
)
from ufactory.robots.paths import robot_urdf
from ufactory.robots.runtime import get_robot_runtime_profile


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="observe-hold-current",
        description="Static hold observation: joint torque and motor current time series",
        allow_abbrev=False,
    )
    add_robot_arg(parser, default="xarm6")
    add_ip_arg(parser)
    parser.add_argument("--pose", default="0", help="Target pose index (comma-separated for multiple)")
    parser.add_argument("--duration", type=float, default=60.0, help="Observation duration after settle (seconds)")
    parser.add_argument("--poll", type=float, default=0.1, help="Poll interval (seconds)")
    parser.add_argument("--post-move-wait", type=float, default=1.5, help="Wait after motion before settle/observe")
    parser.add_argument("--joint", type=int, default=2, help="Analysis focus joint (1-indexed)")
    parser.add_argument(
        "--context",
        choices=("direct", "chain", "both"),
        default="both",
        help="Arrival path: direct from home, full default chain, or both",
    )
    parser.add_argument(
        "--chain-stop-at",
        default=None,
        help="Last pose in chain mode (defaults to --pose first name)",
    )
    add_joint_speed_arg(parser)
    add_kinematics_calibration_args(
        parser,
        include_dir=True,
        include_force=True,
        include_nominal=False,
        include_output_dir=True,
        include_robot_model=True,
    )
    parser.add_argument("--require-reference", action="store_true", help="Fail if Pinocchio unavailable")
    parser.add_argument("--output", type=str, default=None, help="CSV output path (auto if omitted)")
    parser.add_argument("--summary-json", type=str, default=None, help="JSON summary path (auto if omitted)")
    add_confirm_real_arg(parser, help="Required: moves the physical robot through dynamics poses (bare flange)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.confirm_real:
        parser.error("observe-hold-current moves the physical robot; pass --confirm-real")
    ip = resolve_ip(
        args.ip,
        parser=parser,
        required=True,
        message="--ip or XARM_IP is required for observe-hold-current",
    )
    assert ip is not None

    runtime = get_robot_runtime_profile(args.robot)
    speed_rad_s = (
        runtime.dynamics.default_move_speed_rad_s if args.joint_speed_rad_s is None else args.joint_speed_rad_s
    )

    pose_names = [p.strip() for p in args.pose.split(",") if p.strip()]
    if not pose_names:
        parser.error("No pose names provided")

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
    reference = load_reference_backend(urdf_path_str, required=args.require_reference)
    configs = dynamics_default_configs(runtime.model.key)
    joint_idx = args.joint - 1
    abs_limits = runtime.dynamics.abs_err_limits
    abs_err_j = float(abs_limits[joint_idx]) if joint_idx < len(abs_limits) else None

    contexts = ["direct", "chain"] if args.context == "both" else [args.context]

    stamp = now_stamp()
    csv_path = Path(args.output) if args.output else Path("reports") / f"hold_observe_{stamp}.csv"
    json_path = Path(args.summary_json) if args.summary_json else csv_path.with_suffix(".summary.json")

    # Every joint target this run can command, checked before anything is configured or moved.
    targets: list[tuple[str, np.ndarray]] = [("home", np.asarray(runtime.arm.home_qpos, dtype=np.float64))]
    for pose_name in pose_names:
        targets.append((pose_name, select_pose_q(configs, pose_name)))
        if "chain" in contexts:
            targets.extend(chain_poses_up_to(configs, args.chain_stop_at or pose_name))

    session = RealRobotSession(
        ip,
        robot_key=runtime.model.key,
        home_qpos=runtime.arm.home_qpos,
    )
    motion_started = False
    summaries: list[HoldObserveSummary] = []
    all_rows: list[tuple[str, str, list[HoldTimeSeriesSample]]] = []
    try:
        tool_issues = controller_tool_z_issues(session.arm, targets)
        if tool_issues:
            session.print_config()
            print("\n[FAIL] Controller has non-zero tcp_offset and failed EE z > 0 precheck; real robot will not move:")
            for issue in tool_issues[:5]:
                print(f"  - {issue}")
            print("[HINT] Remove the end-effector and clear controller tcp_offset before running observe-hold-current.")
            return 1
        session.configure_for_dynamics()
        session.print_config()
        sn = get_robot_sn(session.arm)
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
        print(f"observe: robot={runtime.model.key} duration={args.duration}s poll={args.poll}s joint=J{args.joint}")

        for pose_name in pose_names:
            target_q = select_pose_q(configs, pose_name)
            chain_stop = args.chain_stop_at or pose_name
            chain = chain_poses_up_to(configs, chain_stop)
            pin_g_j = None
            if reference is not None:
                pin_g_j = float(reference.gravity(target_q)[joint_idx])

            for context in contexts:
                motion_started = True
                samples = run_hold_context(
                    session,
                    context=context,
                    pose_name=pose_name,
                    target_q=target_q,
                    chain=chain,
                    speed_rad_s=speed_rad_s,
                    post_move_wait_s=args.post_move_wait,
                    duration_s=args.duration,
                    poll_s=args.poll,
                )
                all_rows.append((context, pose_name, samples))
                summary = analyze_hold_timeseries(
                    samples,
                    joint=args.joint,
                    context=context,
                    pose=pose_name,
                    duration_s=args.duration,
                    poll_s=args.poll,
                    pin_g_j=pin_g_j,
                    abs_err_limit_j=abs_err_j,
                )
                summaries.append(summary)
                print_summary(summary)
    finally:
        try:
            if motion_started:
                session.return_home(speed_rad_s=speed_rad_s)
        finally:
            session.disconnect()

    write_timeseries_rows_csv(csv_path, all_rows)

    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "robot": runtime.model.key,
        "ip": ip,
        "duration_s": args.duration,
        "poll_s": args.poll,
        "joint": args.joint,
        "csv": str(csv_path),
        "summaries": [asdict(s) for s in summaries],
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote CSV   : {csv_path}")
    print(f"Wrote JSON  : {json_path}")
    return 0

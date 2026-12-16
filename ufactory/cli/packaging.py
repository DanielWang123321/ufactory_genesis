"""Safe configuration-driven packaging showcase command."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ufactory.cli.args import (
    EXECUTION_MODES,
    EXECUTOR_CHOICES,
    PACKAGING_GRIPPER_CHOICES,
    add_backend_arg,
    add_confirm_real_arg,
    add_gripper_arg,
    add_ip_arg,
    add_robot_arg,
    add_viewer_arg,
    canonical_robot_name,
    resolve_ip,
)
from ufactory.config import dump_runtime_config, load_runtime_config
from ufactory.hardware import XArmTransport
from ufactory.kinematics import get_robot_sn, read_tcp_offset
from ufactory.manipulation.commands import (
    build_packaging_backends as _backends,
)
from ufactory.manipulation.commands import (
    connect as _connect,
)
from ufactory.manipulation.commands import (
    ensure_cartesian_program_start as _ensure_cartesian_program_start,
)
from ufactory.manipulation.commands import (
    ensure_program_start as _ensure_program_start,
)
from ufactory.manipulation.commands import (
    model_and_hashes as _model_and_hashes,
)
from ufactory.manipulation.commands import (
    prepare_real_gripper_sender,
    prime_first_movej_sample,
    print_real_execution_summary,
    print_sdk_sim_failures,
    sdk_evidence_path,
    shutdown_real_gripper,
)
from ufactory.manipulation.commands import (
    print_ik_compile_complete as _print_ik_compile_complete,
)
from ufactory.manipulation.commands import (
    print_preflight_complete as _print_preflight_complete,
)
from ufactory.manipulation.commands import (
    print_preflight_start as _print_preflight_start,
)
from ufactory.manipulation.commands import (
    print_preflight_violation_summary as _print_preflight_violation_summary,
)
from ufactory.manipulation.commands import (
    print_summary as _print_summary,
)
from ufactory.manipulation.commands import (
    read_q as _read_q,
)
from ufactory.manipulation.commands import (
    sdk_sim_feedback as _sdk_sim_feedback,
)
from ufactory.manipulation.commands import (
    validate_robot_identity as _validate_robot_identity,
)
from ufactory.manipulation.commands import (
    write_json as _write_json,
)
from ufactory.manipulation.packaging.core import (
    build_packaging_program,
    packaging_layout,
    packaging_scene_sha256,
)
from ufactory.manipulation.tcp import check_controller_tcp_offset, resolve_tool_tcp_spec
from ufactory.manipulation.workflow import (
    CompiledManipulationProgram,
    ManipulationWorkflowHooks,
    ManipulationWorkflowRequest,
    real_gripper_error,
    run_manipulation_workflow,
)
from ufactory.robots.capabilities import (
    gripper_mode_error,
    is_calibrated_adaptive_gripper,
    simulation_section_for_gripper,
)
from ufactory.safety import validate_sdk_simulation
from ufactory.safety.gate import program_sha256
from ufactory.simulation import override_simulation_backend
from ufactory.simulation.compat import require_genesis_capabilities
from ufactory.trajectory.execution import execute_real
from ufactory.trajectory.preflight import create_safety_gate


def _run_sim(args: argparse.Namespace, config: Any) -> int:
    from ufactory.manipulation.packaging.simulation import PackagingSimulationOptions, run_packaging_simulation

    options = PackagingSimulationOptions(
        speed=args.playback_speed,
        executor=args.executor,
        cycles=args.cycles,
        table_height=args.table_height,
        visual=args.visual,
        csv=args.csv,
        sim_report=args.sim_report,
        report=args.report,
        arm_servo_delay=bool(args.arm_servo_delay),
        arm_feedforward=bool(args.arm_feedforward),
        collision_sensitivity=int(args.collision_sensitivity),
        collision_rebound=bool(args.collision_rebound),
    )
    return run_packaging_simulation(options, config)


def _positive_cycles(value: str) -> int:
    cycles = int(value)
    if cycles < 1:
        raise argparse.ArgumentTypeError("cycles must be at least 1")
    return cycles


class _PackagingMirrorSession:
    """Subprocess kinematic mirror lifecycle for real packaging runs."""

    def __init__(self, bridge: Any) -> None:
        self._bridge = bridge

    @property
    def on_tick(self) -> Any:
        return self._bridge.on_tick

    def after_prime(self, program: Any) -> None:
        del program

    def hold_after_execution(self) -> None:
        self._bridge.hold_until_closed()

    def close(self) -> None:
        self._bridge.close()


def _start_real_mirror(
    args: argparse.Namespace,
    config: Any,
    approved: Any,
    urdf: Path,
    *,
    selected_gripper: str | None,
    cli_overrides: dict[str, Any],
) -> _PackagingMirrorSession:
    from ufactory.trajectory.mirror_process import MirrorConfigRequest, PackagingMirrorProcess

    bridge = PackagingMirrorProcess(
        approved.program,
        config_request=MirrorConfigRequest.for_config(
            config,
            task="packaging_showcase",
            gripper=selected_gripper,
            config_path=args.config,
            overrides=cli_overrides,
            backend=args.backend,
        ),
        urdf_path=urdf,
        start_hold_s=0.5,
    )
    bridge.start()
    return _PackagingMirrorSession(bridge)


def _compile_packaging_program(
    executor: str,
    calibration: Path | None,
    config: Any,
    kinematics: Any,
    urdf: Path,
    serial: str | None,
) -> CompiledManipulationProgram:
    if executor == "servo_j":
        from ufactory.trajectory.ik import (
            ArmIKContext,
            compile_cartesian_program_to_joint_stream,
            solve_arm_home_q,
        )

        print(
            "[ik-compile] compiling servo_j trajectory with ArmController...",
            flush=True,
        )
        ik_started = time.perf_counter()
        layout = packaging_layout(config)
        q_home = solve_arm_home_q(
            kinematics,
            layout.home_position_m,
            default_qpos_rad=config.arm.default_qpos_rad,
        )
        ik_ctx = ArmIKContext(
            arm_controller=kinematics,
            robot_key=config.robot.key,
            robot_urdf_path=str(urdf),
            kinematics_yaml_path=str(calibration) if calibration is not None else None,
            kinematics_suffix=serial,
        )
        program = compile_cartesian_program_to_joint_stream(
            build_packaging_program(config, q_home=q_home),
            ik_ctx,
        )
        _print_ik_compile_complete(program, elapsed_s=time.perf_counter() - ik_started)
        return CompiledManipulationProgram(program=program, q_home=q_home)
    return CompiledManipulationProgram(program=build_packaging_program(config, kinematics=kinematics))


def _packaging_home_xyz_m(config: Any) -> np.ndarray:
    return np.asarray(packaging_layout(config).home_position_m, dtype=np.float64)


def _sdk_evidence_path(report: Path | None, robot_key: str) -> Path:
    """Resolve the SDK-simulation evidence path beside ``--report`` (never over it), without an xArm6 default."""

    return sdk_evidence_path(report, default=Path("reports") / f"sdk_sim_{robot_key}_packaging.json")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ufactory-packaging-showcase", allow_abbrev=False)
    add_robot_arg(parser, default="xarm6")
    add_gripper_arg(
        parser,
        choices=PACKAGING_GRIPPER_CHOICES,
        default="default",
        help="Select end-effector variant (robotiq_2f_85, robotiq_2f_140 support xarm5/6/7 and uf850)",
    )
    parser.add_argument("--mode", default="sim", choices=EXECUTION_MODES)
    parser.add_argument("--executor", default="servo_j", choices=EXECUTOR_CHOICES)
    parser.add_argument("--config", type=Path)
    add_backend_arg(
        parser,
        default=None,
        help="Override simulation.backend for Genesis (use cpu without a supported GPU)",
    )
    parser.add_argument("--print-config", action="store_true")
    add_ip_arg(parser)
    parser.add_argument("--calibration", type=Path)
    add_confirm_real_arg(parser)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--sim-report", type=Path)
    parser.add_argument("--position-mm", type=float)
    parser.add_argument("--speed-percent", type=float)
    parser.add_argument("--force-percent", type=float)
    parser.add_argument(
        "--allow-approx-motion",
        action="store_true",
        help="Enable firmware-aligned DLS singularity avoidance (mirrors set_allow_approx_motion(True))",
    )
    parser.add_argument(
        "--sim-rate-hz",
        type=float,
        default=None,
        help="Override Genesis physics simulation step rate in Hz (default: 50.0)",
    )
    add_viewer_arg(parser, default_open=False, help="Sim: hold final viewer frame; real: mirror viewer")
    parser.add_argument("--playback-speed", type=float, default=1.0, help="Simulation-only playback multiplier")
    parser.add_argument("--cycles", type=_positive_cycles, default=None, help="Simulation cycle count (default: 1)")
    parser.add_argument("--table-height", type=float, default=None)
    parser.add_argument(
        "--arm-servo-delay",
        action="store_true",
        help="Sim: enable per-joint servo lag presets (delay_ms + lpf_tau_ms) on JointServoDrive",
    )
    parser.add_argument(
        "--arm-feedforward",
        action="store_true",
        help="Sim: enable ArmController gravity feedforward torque port alongside JointServoDrive",
    )
    parser.add_argument(
        "--collision-sensitivity",
        type=int,
        choices=range(6),
        default=0,
        help="Sim: enable C31 current-dynamics collision detection (0=off, 1..5=sensitivity)",
    )
    parser.add_argument(
        "--collision-rebound",
        action="store_true",
        help="Sim: execute post-collision joint rebound when C31 triggers",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    robot_name = canonical_robot_name(args.robot)
    mode_error = gripper_mode_error("packaging", robot_name, args.gripper, args.mode)
    if mode_error is not None:
        parser.error(mode_error)
    sim_section = simulation_section_for_gripper(args.gripper)
    gripper_overrides = {
        f"simulation.{sim_section}.{name}": getattr(args, name)
        for name in ("position_mm", "speed_percent", "force_percent")
        if getattr(args, name) is not None
    }
    if args.mode != "sim" and (gripper_overrides or args.csv or args.sim_report):
        parser.error("percentage commands and execution records require --mode sim")
    if args.mode != "sim" and (args.collision_sensitivity > 0 or args.collision_rebound):
        parser.error("--collision-sensitivity and --collision-rebound require --mode sim")

    if args.playback_speed <= 0.0:
        parser.error("--playback-speed must be positive")
    if args.mode != "sim" and (args.playback_speed != 1.0 or args.cycles is not None or args.table_height is not None):
        parser.error("--playback-speed/--cycles/--table-height are simulation-only")
    if args.mode == "real" and not args.confirm_real:
        parser.error("real packaging motion requires --confirm-real")
    if args.visual and args.mode in {"dry-run", "sdk-sim"}:
        parser.error("--visual is only supported with --mode sim or --mode real")
    selected_gripper = None if args.gripper == "default" else args.gripper
    cli_overrides: dict[str, Any] = dict(gripper_overrides)
    if args.allow_approx_motion:
        cli_overrides["motion.allow_approx_motion"] = True
    if args.sim_rate_hz is not None:
        cli_overrides["simulation.rate_hz"] = args.sim_rate_hz
    try:
        config = load_runtime_config(
            robot_name,
            task="packaging_showcase",
            gripper=selected_gripper,
            config_path=args.config,
            overrides=cli_overrides,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend is not None:
        config = override_simulation_backend(config, args.backend)
    if args.print_config:
        print(dump_runtime_config(config), end="")
        return 0
    if args.mode == "real":
        gripper_error = real_gripper_error(config, task_label="packaging")
        if gripper_error is not None:
            parser.error(gripper_error)
    if args.mode != "sim" and args.visual:
        require_genesis_capabilities(
            pbr=True,
            deferred_viewer=True,
        )
    if args.mode == "sim":
        if config.gripper is not None and is_calibrated_adaptive_gripper(config.gripper.adapter):
            cfg_section = simulation_section_for_gripper(config.gripper.adapter)
            if getattr(config.simulation, cfg_section).speed_percent <= 0:
                label = "Robotiq" if cfg_section == "robotiq" else "G2"
                parser.error(f"automatic {label} manipulation requires --speed-percent > 0")
        return _run_sim(args, config)

    ip = None
    if args.mode in {"sdk-sim", "real"}:
        ip = resolve_ip(
            args.ip,
            parser=parser,
            required=True,
            message="--ip or XARM_IP is required for sdk-sim/real",
        )
        if args.calibration is None:
            parser.error("--calibration is required for sdk-sim/real")

    request = ManipulationWorkflowRequest(
        config=config,
        task_label="packaging",
        mode=args.mode,
        executor=args.executor,
        ip=ip,
        calibration=args.calibration,
        report=args.report,
        default_sdk_evidence_path=_sdk_evidence_path(None, config.robot.key),
        confirm_real=bool(args.confirm_real),
        visual=bool(args.visual),
        missing_movej_message="approved servo_j packaging program has no MoveJ sample",
    )
    hooks = ManipulationWorkflowHooks(
        build_backends=lambda cfg, urdf: _backends(cfg, urdf),
        compile_program=lambda cfg, kinematics, urdf, serial: _compile_packaging_program(
            args.executor,
            args.calibration,
            cfg,
            kinematics,
            urdf,
            serial,
        ),
        scene_sha256=packaging_scene_sha256,
        home_xyz_m=_packaging_home_xyz_m,
        start_mirror=lambda approved, _kinematics, urdf: _start_real_mirror(
            args,
            config,
            approved,
            urdf,
            selected_gripper=selected_gripper,
            cli_overrides=cli_overrides,
        ),
        print_summary=_print_summary,
        connect=_connect,
        get_robot_sn=get_robot_sn,
        validate_robot_identity=_validate_robot_identity,
        model_and_hashes=_model_and_hashes,
        create_safety_gate=create_safety_gate,
        print_preflight_start=_print_preflight_start,
        print_preflight_complete=_print_preflight_complete,
        print_preflight_violation_summary=_print_preflight_violation_summary,
        write_json=_write_json,
        read_tcp_offset=read_tcp_offset,
        check_controller_tcp_offset=check_controller_tcp_offset,
        resolve_tool_tcp_spec=resolve_tool_tcp_spec,
        transport_factory=XArmTransport,
        ensure_program_start=_ensure_program_start,
        ensure_cartesian_program_start=_ensure_cartesian_program_start,
        sdk_sim_feedback=_sdk_sim_feedback,
        validate_sdk_simulation=validate_sdk_simulation,
        program_sha256=program_sha256,
        resolve_sdk_evidence_path=lambda report, _default: _sdk_evidence_path(report, config.robot.key),
        print_sdk_sim_failures=print_sdk_sim_failures,
        read_q=_read_q,
        prime_first_movej_sample=prime_first_movej_sample,
        prepare_real_gripper_sender=prepare_real_gripper_sender,
        execute_real=execute_real,
        shutdown_real_gripper=shutdown_real_gripper,
        print_real_execution_summary=print_real_execution_summary,
    )
    return run_manipulation_workflow(request, hooks)


if __name__ == "__main__":
    raise SystemExit(main())

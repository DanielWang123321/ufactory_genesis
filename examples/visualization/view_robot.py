"""View any supported robot GLB visual model in Genesis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ufactory.cli.args import (
    CANONICAL_END_EFFECTORS,
    add_backend_arg,
    add_gripper_arg,
    add_gripper_demo_tuning_args,
    add_robot_arg,
    add_viewer_arg,
)
from ufactory.robots.assembly import accessories, ft_sensors, mounting_plate_for
from ufactory.robots.paths import robot_visual_glb_urdf
from ufactory.robots.registry import get_robot_profile
from ufactory.visualization.demo_settings import (
    CALIBRATED_DEMO_GRIPPERS,
    DEFAULT_DEMO_FORCE_PERCENT,
    DEFAULT_DEMO_SPEED_PERCENT,
    check_demo_settings,
    default_demo_position_mm,
)

DEMO_GRIPPERS = ("gripper_g2", "robotiq_2f_85", "robotiq_2f_140", "lite6_gripper", "bio_gripper_g2")
TUNING_FLAGS = ("--position-mm", "--speed-percent", "--speed-mm-s", "--force-percent")
WINDOW_FLAGS = ("--pd", "--show-tcp", "--show-base-axes")
_SUPPORT_ATTRS = {
    "bio_gripper_g2": ("supports_bio_gripper_g2", "Bio Gripper G2"),
    "gripper_g2": ("supports_gripper_g2", "Gripper G2"),
    "robotiq_2f_85": ("supports_robotiq_2f_85", "Robotiq 2F-85"),
    "robotiq_2f_140": ("supports_robotiq_2f_140", "Robotiq 2F-140"),
    "vacuum_gripper": ("supports_vacuum_gripper", "Vacuum Gripper"),
    "lite6_gripper": ("supports_lite6_gripper", "Lite6 Gripper"),
    "lite6_vacuum_gripper": ("supports_lite6_vacuum_gripper", "Lite6 Vacuum Gripper"),
}


def _dest(flag: str) -> str:
    return flag.removeprefix("--").replace("-", "_")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="view-robot", description="View robot GLB visual model", allow_abbrev=False)
    add_robot_arg(parser, default="xarm6")
    add_gripper_arg(
        parser,
        choices=CANONICAL_END_EFFECTORS,
        default=None,
        help="Mount a visual end-effector combo URDF (bare arm when omitted)",
    )
    parser.add_argument(
        "--camera",
        choices=accessories(),
        default=None,
        help="Mount the camera stand (camera_stand) or a camera on it between the flange and the end effector "
        "(all robots; bare arm or any end effector except bio_gripper_g2)",
    )
    parser.add_argument(
        "--ft-sensor",
        nargs="?",
        const="ft_sensor_ai1500",
        default=None,
        choices=tuple(ft_sensors()),
        help="Mount a six-axis F/T sensor on the tool flange (default: ft_sensor_ai1500; xArm5/6/7 and UF850)",
    )
    parser.add_argument(
        "--mounting-plate",
        action="store_true",
        help="Mount the robot's official aluminium mounting plate below link_base",
    )
    parser.add_argument(
        "--movable",
        action="store_true",
        help="No-op, kept for compatibility (grippers always use per-link movable GLBs)",
    )
    parser.add_argument(
        "--gripper-demo",
        action="store_true",
        help="Cycle gripper open/close with a 0.5 s hold at each endpoint (requires --gripper)",
    )
    add_viewer_arg(parser, default_open=True, help="No viewer window")
    add_gripper_demo_tuning_args(
        parser,
        position_help="--gripper-demo closed target (mm; Gripper G2, Robotiq, Bio Gripper G2)",
        speed_percent_help=f"--gripper-demo speed (%%, default {DEFAULT_DEMO_SPEED_PERCENT:g}; Gripper G2, Robotiq, Bio Gripper G2)",
        speed_mm_s_help="--gripper-demo Bio Gripper G2 speed (mm/s, overrides --speed-percent)",
        force_percent_help=f"--gripper-demo force limit (%%, default {DEFAULT_DEMO_FORCE_PERCENT:g}; Gripper G2, Robotiq, Bio Gripper G2)",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Headless STL/GLB link-pose diagnostic (accepts --gripper, --camera, --ft-sensor and --mounting-plate)",
    )
    parser.add_argument(
        "--pd",
        action="store_true",
        help="Joint motion demo (smooth ~0.873 rad/s waypoints; visual only, not stiff PD)",
    )
    parser.add_argument(
        "--show-tcp",
        action="store_true",
        help="Show red DH TCP debug marker on EE flange (default: hidden)",
    )
    parser.add_argument(
        "--show-base-axes",
        action="store_true",
        help="Show temporary robot-base RGB axes at origin (X=red, Y=green, Z=blue)",
    )
    add_backend_arg(parser, default="gpu")
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate the flags; unsupported combinations exit with a usage error."""
    parser = build_parser()
    args = parser.parse_args(argv)

    profile = get_robot_profile(args.robot)
    end_effector: str | None = args.gripper
    if args.gripper_demo and end_effector not in DEMO_GRIPPERS:
        parser.error(
            "--gripper-demo requires --gripper gripper_g2, robotiq_2f_85, robotiq_2f_140, lite6_gripper, or bio_gripper_g2"
        )
    if end_effector is not None:
        attr, label = _SUPPORT_ATTRS[end_effector]
        if not getattr(profile, attr):
            parser.error(f"{args.robot} does not support {label}")
    if args.ft_sensor and not profile.supports_ft_sensor(args.ft_sensor):
        parser.error(f"--ft-sensor {args.ft_sensor} is not supported on {args.robot}")
    if args.camera and not profile.supports_accessory(args.camera, end_effector):
        parser.error(f"--camera {args.camera} does not fit {args.robot} with {end_effector or 'no end effector'}")

    window = [flag for flag in WINDOW_FLAGS if getattr(args, _dest(flag))]
    tuning = [flag for flag in TUNING_FLAGS if getattr(args, _dest(flag)) is not None]
    if args.diagnose:
        unsupported = [*window, *(["--gripper-demo"] if args.gripper_demo else []), *tuning]
        if unsupported:
            parser.error(f"--diagnose does not support {', '.join(unsupported)}")
    if args.headless and window:
        parser.error(f"{', '.join(window)}: requires the viewer window (remove --headless)")
    if tuning:
        if not args.gripper_demo:
            parser.error(f"{', '.join(tuning)}: requires --gripper-demo")
        if end_effector is None or end_effector not in CALIBRATED_DEMO_GRIPPERS:
            parser.error(f"{', '.join(tuning)}: not supported with --gripper {end_effector} (its demo has no settings)")
        if args.speed_mm_s is not None and end_effector != "bio_gripper_g2":
            parser.error("--speed-mm-s is only supported with --gripper bio_gripper_g2")
        try:
            check_demo_settings(
                end_effector,
                position_mm=default_demo_position_mm(end_effector) if args.position_mm is None else args.position_mm,
                speed_percent=DEFAULT_DEMO_SPEED_PERCENT if args.speed_percent is None else args.speed_percent,
                force_percent=DEFAULT_DEMO_FORCE_PERCENT if args.force_percent is None else args.force_percent,
                speed_mm_s=args.speed_mm_s,
            )
        except ValueError as exc:
            parser.error(str(exc))
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # Imported after parsing: the viewer loads Genesis and Torch.
    from ufactory.visualization.robot_viewer import run_glb_diagnose, run_glb_viewer

    profile = get_robot_profile(args.robot)
    gripper_flags = {f"with_{args.gripper}": True} if args.gripper is not None else {}
    urdf_path = robot_visual_glb_urdf(
        args.robot,
        accessory=args.camera,
        mounting_plate=args.mounting_plate,
        ft_sensor=args.ft_sensor,
        **gripper_flags,
    )
    if args.diagnose:
        run_glb_diagnose(profile, urdf_path, backend=args.backend)
        return 0
    floor_z = -mounting_plate_for(profile.key).thickness_m if args.mounting_plate else 0.0
    print(f"Loading: {urdf_path}")
    run_glb_viewer(
        profile,
        urdf_path,
        headless=args.headless,
        pd_demo=args.pd,
        gripper_demo=args.gripper_demo,
        position_mm=args.position_mm,
        speed_percent=DEFAULT_DEMO_SPEED_PERCENT if args.speed_percent is None else args.speed_percent,
        speed_mm_s=args.speed_mm_s,
        force_percent=DEFAULT_DEMO_FORCE_PERCENT if args.force_percent is None else args.force_percent,
        show_tcp=args.show_tcp,
        show_base_axes=args.show_base_axes,
        backend=args.backend,
        floor_z=floor_z,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

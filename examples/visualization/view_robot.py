"""View any supported robot GLB visual model in Genesis."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ufactory.robots.assembly import accessories, ft_sensors, mounting_plate_for
from ufactory.robots.paths import robot_visual_glb_urdf
from ufactory.robots.registry import get_robot_profile, robot_cli_choices
from ufactory.visualization.demo_settings import (
    CALIBRATED_DEMO_GRIPPERS,
    DEFAULT_DEMO_FORCE_PERCENT,
    DEFAULT_DEMO_SPEED_PERCENT,
    check_demo_settings,
    default_demo_position_mm,
)

# End-effector flag destinations, in flag order; each equals the end-effector name.
END_EFFECTORS = (
    "bio_gripper_g2",
    "gripper_g2",
    "robotiq_2f_85",
    "robotiq_2f_140",
    "vacuum_gripper",
    "lite6_gripper",
    "lite6_vacuum_gripper",
)
DEMO_GRIPPERS = ("gripper_g2", "robotiq_2f_85", "robotiq_2f_140", "lite6_gripper", "bio_gripper_g2")
TUNING_FLAGS = ("--position-mm", "--speed-percent", "--speed-mm-s", "--force-percent")
WINDOW_FLAGS = ("--pd", "--show-tcp", "--show-base-axes")


def _dest(flag: str) -> str:
    return flag.removeprefix("--").replace("-", "_")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="View robot GLB visual model")
    parser.add_argument("--robot", required=True, choices=robot_cli_choices())
    parser.add_argument(
        "--bio-gripper-g2",
        action="store_true",
        help="Load Bio Gripper G2 static visual combo URDF",
    )
    parser.add_argument(
        "--lite6-gripper",
        action="store_true",
        help="Load Lite6 parallel gripper visual combo URDF (lite6 only)",
    )
    parser.add_argument(
        "--lite6-vacuum-gripper",
        action="store_true",
        help="Load Lite6 vacuum gripper static visual combo URDF (lite6 only)",
    )
    parser.add_argument(
        "--gripper-g2",
        action="store_true",
        help="Load Gripper G2 visual combo URDF",
    )
    parser.add_argument(
        "--robotiq-2f-85",
        action="store_true",
        help="Load Robotiq 2F-85 visual combo URDF",
    )
    parser.add_argument(
        "--robotiq-2f-140",
        action="store_true",
        help="Load Robotiq 2F-140 visual combo URDF",
    )
    parser.add_argument(
        "--vacuum-gripper",
        action="store_true",
        help="Load xArm/UF850 vacuum gripper static visual combo URDF",
    )
    parser.add_argument(
        "--camera",
        choices=accessories(),
        default=None,
        help="Mount the camera stand (camera_stand) or a camera on it between the flange and the end effector "
        "(all robots; bare arm or any end effector except --bio-gripper-g2)",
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
        help="Cycle gripper open/close with a 0.5 s hold at each endpoint (requires a gripper flag)",
    )
    parser.add_argument("--headless", action="store_true", help="No viewer window")
    parser.add_argument(
        "--position-mm",
        type=float,
        default=None,
        help="--gripper-demo closed target (mm; Gripper G2, Robotiq, Bio Gripper G2)",
    )
    parser.add_argument(
        "--speed-percent",
        type=float,
        default=None,
        help=f"--gripper-demo speed (%%, default {DEFAULT_DEMO_SPEED_PERCENT:g}; Gripper G2, Robotiq, Bio Gripper G2)",
    )
    parser.add_argument(
        "--speed-mm-s",
        type=float,
        default=None,
        help="--gripper-demo Bio Gripper G2 speed (mm/s, overrides --speed-percent)",
    )
    parser.add_argument(
        "--force-percent",
        type=float,
        default=None,
        help=f"--gripper-demo force limit (%%, default {DEFAULT_DEMO_FORCE_PERCENT:g}; Gripper G2, Robotiq, Bio Gripper G2)",
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Headless STL/GLB link-pose diagnostic (accepts the end-effector, --camera, --ft-sensor and "
        "--mounting-plate flags)",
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
    parser.add_argument(
        "--backend",
        choices=("cpu", "gpu"),
        default="gpu",
        help="Genesis backend (use cpu without a supported GPU)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate the flags; unsupported combinations exit with a usage error."""
    parser = build_parser()
    args = parser.parse_args(argv)

    profile = get_robot_profile(args.robot)
    selected = [name for name in END_EFFECTORS if getattr(args, name)]
    if len(selected) > 1:
        parser.error("Only one end-effector flag may be set at a time")
    end_effector = selected[0] if selected else None
    if args.gripper_demo and end_effector not in DEMO_GRIPPERS:
        parser.error(
            "--gripper-demo requires --gripper-g2, --robotiq-2f-85, --robotiq-2f-140, --lite6-gripper, or --bio-gripper-g2"
        )
    if args.bio_gripper_g2 and not profile.supports_bio_gripper_g2:
        parser.error(f"{args.robot} does not support Bio Gripper G2")
    if args.gripper_g2 and not profile.supports_gripper_g2:
        parser.error(f"{args.robot} does not support Gripper G2")
    if args.robotiq_2f_85 and not profile.supports_robotiq_2f_85:
        parser.error(f"{args.robot} does not support Robotiq 2F-85")
    if args.robotiq_2f_140 and not profile.supports_robotiq_2f_140:
        parser.error(f"{args.robot} does not support Robotiq 2F-140")
    if args.vacuum_gripper and not profile.supports_vacuum_gripper:
        parser.error(f"{args.robot} does not support Vacuum Gripper")
    if args.lite6_gripper and not profile.supports_lite6_gripper:
        parser.error(f"{args.robot} does not support Lite6 Gripper")
    if args.lite6_vacuum_gripper and not profile.supports_lite6_vacuum_gripper:
        parser.error(f"{args.robot} does not support Lite6 Vacuum Gripper")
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
            gripper_flag = "--" + str(end_effector).replace("_", "-")
            parser.error(f"{', '.join(tuning)}: not supported with {gripper_flag} (its demo has no settings)")
        if args.speed_mm_s is not None and end_effector != "bio_gripper_g2":
            parser.error("--speed-mm-s is only supported with --bio-gripper-g2")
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
    urdf_path = robot_visual_glb_urdf(
        args.robot,
        with_bio_gripper_g2=args.bio_gripper_g2,
        with_gripper_g2=args.gripper_g2,
        with_robotiq_2f_85=args.robotiq_2f_85,
        with_robotiq_2f_140=args.robotiq_2f_140,
        with_vacuum_gripper=args.vacuum_gripper,
        with_lite6_gripper=args.lite6_gripper,
        with_lite6_vacuum_gripper=args.lite6_vacuum_gripper,
        accessory=args.camera,
        mounting_plate=args.mounting_plate,
        ft_sensor=args.ft_sensor,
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

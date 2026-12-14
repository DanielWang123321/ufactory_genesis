"""CLI entry point for standalone flange tool and mounting plate preview."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ufactory.cli.args import add_backend_arg, add_gripper_demo_tuning_args, add_viewer_arg
from ufactory.robots.capabilities import find_end_effector_capability
from ufactory.visualization.demo_settings import (
    DEFAULT_DEMO_FORCE_PERCENT,
    DEFAULT_DEMO_SPEED_PERCENT,
    check_demo_settings,
    default_demo_position_mm,
)
from ufactory.visualization.standalone_gripper import (
    STANDALONE_TOOL_SPECS,
    StandaloneToolSpec,
    run_standalone_tool,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="view-tool",
        description="View any standalone flange tool or mounting plate in Genesis",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--tool",
        required=True,
        choices=tuple(STANDALONE_TOOL_SPECS),
        help="Flange tool (mounted orientation) or mounting plate (upright on floor) to preview",
    )
    add_viewer_arg(parser, default_open=True, help="Run without viewer window")
    add_backend_arg(parser, default="gpu")
    add_gripper_demo_tuning_args(
        parser,
        position_help="Target jaw opening (mm)",
        speed_percent_help="Gripper speed (%%)",
        speed_mm_s_help="Bio Gripper G2 speed (mm/s, overrides --speed-percent)",
        force_percent_help="Gripper force limit (%%)",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> tuple[StandaloneToolSpec, argparse.Namespace]:
    """Parse CLI arguments for the standalone tool viewer and resolve the matching tool spec."""
    parser = build_parser()
    args = parser.parse_args(argv)

    spec = STANDALONE_TOOL_SPECS[args.tool]
    cap = find_end_effector_capability(spec.name)
    tuning = cap.demo_tuning if cap is not None else None
    gripper_opts = ("--position-mm", "--speed-percent", "--speed-mm-s", "--force-percent")
    if tuning is None:
        bad = [flag for flag in gripper_opts if getattr(args, flag.lstrip("-").replace("-", "_")) is not None]
        if bad:
            parser.error(f"{', '.join(bad)} not supported for --tool {spec.name}")
    else:
        if not tuning.supports_speed_mm_s and args.speed_mm_s is not None:
            parser.error("--speed-mm-s is only supported for --tool bio_gripper_g2")
        if args.position_mm is None:
            args.position_mm = default_demo_position_mm(spec.name)
        if args.speed_percent is None:
            args.speed_percent = DEFAULT_DEMO_SPEED_PERCENT
        if args.force_percent is None:
            args.force_percent = DEFAULT_DEMO_FORCE_PERCENT
        try:
            check_demo_settings(
                spec.name,
                position_mm=args.position_mm,
                speed_percent=args.speed_percent,
                force_percent=args.force_percent,
                speed_mm_s=args.speed_mm_s,
            )
        except ValueError as exc:
            parser.error(str(exc))
    return spec, args


def main(argv: Sequence[str] | None = None, *, headless_steps: int = 600) -> int:
    """Run the standalone tool viewer from CLI flags or ``argv``."""
    spec, args = parse_args(argv)
    run_standalone_tool(
        spec.name,
        backend=args.backend,
        headless=args.headless,
        headless_steps=headless_steps,
        position_mm=args.position_mm,
        speed_percent=args.speed_percent,
        speed_mm_s=args.speed_mm_s,
        force_percent=args.force_percent,
    )
    return 0

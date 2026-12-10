"""CLI entry points for Genesis vs xArm SDK FK/IK validation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from ufactory.cli.args import (
    add_backend_arg,
    add_ip_arg,
    add_kinematics_calibration_args,
    add_robot_arg,
    add_viewer_arg,
    resolve_ip,
)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _build_common_parser(description: str, *, prog: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog, description=description, allow_abbrev=False)
    add_robot_arg(parser, default="xarm6")
    add_ip_arg(parser)
    add_kinematics_calibration_args(
        parser,
        include_dir=True,
        include_force=True,
        include_robot_model=True,
        include_urdf_alias=True,
    )
    add_backend_arg(parser, default="cpu")
    add_viewer_arg(parser, default_open=False)
    return parser


def build_fk_parser() -> argparse.ArgumentParser:
    return _build_common_parser("FK verification: Genesis URDF vs xArm Python SDK", prog="verify-fk")


def build_ik_parser() -> argparse.ArgumentParser:
    parser = _build_common_parser("IK verification: Genesis URDF vs xArm Python SDK", prog="verify-ik")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--samples", type=_positive_int, default=10)
    parser.add_argument("--max-iters", type=int, default=20)
    return parser


def main_fk(argv: Sequence[str] | None = None) -> int:
    parser = build_fk_parser()
    args = parser.parse_args(argv)
    args.ip = resolve_ip(args.ip, parser=parser, required=True, message="--ip or XARM_IP is required")
    from ufactory.kinematics.validation import run_fk_validation

    return run_fk_validation(args)


def main_ik(argv: Sequence[str] | None = None) -> int:
    parser = build_ik_parser()
    args = parser.parse_args(argv)
    args.ip = resolve_ip(args.ip, parser=parser, required=True, message="--ip or XARM_IP is required")
    from ufactory.kinematics.validation import run_ik_validation

    return run_ik_validation(args)

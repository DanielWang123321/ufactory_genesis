"""Shared CLI argument groups, canonical choices, and parsing helpers."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import os
from typing import Final

from ufactory.robots.registry import get_robot_profile, robot_cli_choices

CANONICAL_END_EFFECTORS: Final[tuple[str, ...]] = (
    "gripper_g2",
    "bio_gripper_g2",
    "robotiq_2f_85",
    "robotiq_2f_140",
    "vacuum_gripper",
    "lite6_gripper",
    "lite6_vacuum_gripper",
)

PICK_PLACE_GRIPPER_CHOICES: Final[tuple[str, ...]] = (
    "default",
    "gripper_g2",
    "bio_gripper_g2",
    "lite6_gripper",
    "robotiq_2f_85",
    "robotiq_2f_140",
    "vacuum_gripper",
)

PACKAGING_GRIPPER_CHOICES: Final[tuple[str, ...]] = (
    "default",
    "gripper_g2",
    "lite6_gripper",
    "robotiq_2f_85",
    "robotiq_2f_140",
)

BACKEND_CHOICES: Final[tuple[str, ...]] = ("cpu", "gpu")
EXECUTION_MODES: Final[tuple[str, ...]] = ("sim", "dry-run", "sdk-sim", "real")
EXECUTOR_CHOICES: Final[tuple[str, ...]] = ("servo_j", "servo_cartesian")


def canonical_robot_name(robot: str) -> str:
    """Resolve a CLI robot key or alias (e.g. ``xarm6_1305``) to its canonical robot name."""
    return str(get_robot_profile(robot).robot_name)


def add_robot_arg(
    parser: argparse.ArgumentParser,
    *,
    default: str | None = "xarm6",
    required: bool = False,
    choices: Sequence[str] | None = None,
    help: str | None = None,
) -> None:
    """Add the shared ``--robot`` argument backed by ``robot_cli_choices()``."""
    kwargs: dict[str, object] = {
        "choices": tuple(choices) if choices is not None else robot_cli_choices(),
        "default": default,
        "required": required,
    }
    if help is not None:
        kwargs["help"] = help
    parser.add_argument("--robot", **kwargs)  # type: ignore[arg-type]


def add_gripper_arg(
    parser: argparse.ArgumentParser,
    *,
    choices: Sequence[str],
    default: str | None = None,
    help: str | None = None,
) -> None:
    """Add the shared canonical ``--gripper`` argument."""
    kwargs: dict[str, object] = {
        "choices": tuple(choices),
        "default": default,
    }
    if help is not None:
        kwargs["help"] = help
    parser.add_argument("--gripper", **kwargs)  # type: ignore[arg-type]


def add_backend_arg(
    parser: argparse.ArgumentParser,
    *,
    default: str | None = "gpu",
    help: str | None = None,
) -> None:
    """Add the shared ``--backend {cpu,gpu}`` argument for Genesis execution."""
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default=default,
        help=help or "Genesis backend (use cpu without a supported GPU)",
    )


def add_viewer_arg(
    parser: argparse.ArgumentParser,
    *,
    default_open: bool = False,
    help: str | None = None,
) -> None:
    """Add viewer visibility flag: ``--headless`` when open by default, else ``--visual``."""
    if default_open:
        parser.add_argument("--headless", action="store_true", help=help or "Run without opening viewer window")
    else:
        parser.add_argument("--visual", action="store_true", help=help or "Open Genesis viewer")


def add_ip_arg(parser: argparse.ArgumentParser, *, help: str | None = None) -> None:
    """Add optional ``--ip`` flag (typically resolved with ``XARM_IP`` via :func:`resolve_ip`)."""
    parser.add_argument("--ip", type=str, default=None, help=help or "xArm controller IP (or set XARM_IP)")


def resolve_ip(
    ip: str | None,
    *,
    parser: argparse.ArgumentParser | None = None,
    required: bool = False,
    allow_env: bool = True,
    message: str = "--ip or XARM_IP is required",
) -> str | None:
    """Resolve explicit ``--ip`` or ``XARM_IP`` when ``allow_env=True``; fail cleanly if missing."""
    candidate = ip.strip() if isinstance(ip, str) else ip
    resolved = candidate or (os.environ.get("XARM_IP", "").strip() if allow_env else "") or None
    if required and not resolved:
        if parser is not None:
            parser.error(message)
        raise ValueError(message)
    return resolved


def add_confirm_real_arg(parser: argparse.ArgumentParser, *, help: str | None = None) -> None:
    """Add the safety-critical ``--confirm-real`` hardware confirmation flag."""
    parser.add_argument(
        "--confirm-real",
        action="store_true",
        help=help or "Required confirmation before commanding real hardware",
    )


def add_joint_speed_arg(
    parser: argparse.ArgumentParser,
    *,
    help: str = "Joint speed (rad/s); default from robot profile",
) -> None:
    """Add explicit ``--joint-speed-rad-s`` replacing ambiguous ``--speed``."""
    parser.add_argument("--joint-speed-rad-s", type=float, default=None, help=help)


def add_kinematics_calibration_args(
    parser: argparse.ArgumentParser,
    *,
    include_dir: bool = True,
    include_force: bool = False,
    include_nominal: bool = False,
    include_output_dir: bool = False,
    include_robot_model: bool = True,
    include_urdf_alias: bool = False,
) -> None:
    """Add shared per-unit kinematics calibration and URDF override options."""
    parser.add_argument("--kinematics-suffix", type=str, default=None)
    parser.add_argument("--kinematics-yaml", type=str, default=None)
    if include_dir:
        parser.add_argument("--kinematics-yaml-dir", type=str, default=None)
    if include_force:
        parser.add_argument(
            "--force-kinematics",
            action="store_true",
            help="Use --kinematics-suffix/yaml even when SN rules out factory compensation",
        )
    if include_nominal:
        parser.add_argument(
            "--nominal-urdf",
            action="store_true",
            help="Use nominal URDF only (skip per-unit kinematics YAML even when --ip is set)",
        )
    if include_robot_model:
        parser.add_argument("--robot-model", type=str, default=None)
    if include_urdf_alias:
        parser.add_argument(
            "--urdf",
            type=str,
            default=None,
            help="Alias for --robot-model" if include_robot_model else "Override robot URDF path",
        )
    if include_output_dir:
        parser.add_argument("--calibrated-output-dir", type=str, default=None)


def add_gripper_demo_tuning_args(
    parser: argparse.ArgumentParser,
    *,
    position_help: str,
    speed_percent_help: str,
    speed_mm_s_help: str | None = None,
    force_percent_help: str,
) -> None:
    """Add calibrated gripper demo target, speed, and force options."""
    parser.add_argument("--position-mm", type=float, default=None, help=position_help)
    parser.add_argument("--speed-percent", type=float, default=None, help=speed_percent_help)
    if speed_mm_s_help is not None:
        parser.add_argument("--speed-mm-s", type=float, default=None, help=speed_mm_s_help)
    parser.add_argument("--force-percent", type=float, default=None, help=force_percent_help)

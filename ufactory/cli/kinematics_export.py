#!/usr/bin/env python3
"""Export per-unit kinematic calibration from an xArm controller.

The joint origins are identified from the controller's own forward kinematics
(read-only ``get_forward_kinematics`` queries: the zero pose and single-joint
sweeps, then 100 random configurations to verify the result). Nothing is
enabled or moved. The file is written only if it reproduces the controller FK
within the FK validation limits (1 mm, 0.5 deg).

Output: the strict calibration format, bound to the full robot serial number:
  joints.joint1..N: {x, y, z, roll, pitch, yaw}  (meters, radians)

SN eligibility (no compensation file expected):
  - xArm 5/6/7: SN positions 3-6 < 1304
  - Lite6: SN positions 3-6 < 1006
  - UF850: all units have compensation

Usage:
    ufactory-gen-kinematics-params --ip <robot-ip> [--kinematics-suffix SUFFIX] [--output-dir DIR]
    ufactory-gen-kinematics-params --ip <robot-ip> --force

When --kinematics-suffix is omitted, defaults to the last 6 characters of the robot SN.
"""

from __future__ import annotations

import argparse
import ipaddress
import math
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from yaml import dump

from ufactory.cli.args import add_ip_arg, resolve_ip
from ufactory.kinematics.calibration import (
    get_robot_sn,
    has_per_unit_kinematics_calibration,
    kinematics_suffix_from_sn,
    log_kinematics_sn_status,
    parse_sn_model_code,
)
from ufactory.kinematics.controller_fk import (
    CalibrationIdentificationError,
    controller_flange_fk,
    identify_from_controller_fk,
    load_nominal_chain,
)
from ufactory.kinematics.tcp_offset import read_tcp_offset
from ufactory.robots.paths import kinematics_user_dir
from ufactory.robots.registry import get_robot_profile, joint_names, robot_name_for_controller
from ufactory.types import FloatArray


def _validate_robot_ipv4(value: str, *, parser: argparse.ArgumentParser) -> str:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        parser.error(f"invalid IPv4 address {value!r}; use dotted-decimal form, e.g. 192.168.1.65")
    if address.version != 4:
        parser.error(f"invalid robot IPv4 address {value!r}; IPv6 is not supported by the xArm controller")
    return str(address)


def _read_world_offset(arm: Any, timeout_s: float = 2.0, poll_s: float = 0.05) -> FloatArray:
    """``arm.world_offset`` once the rich report has delivered it (all-zero until then)."""
    deadline = time.monotonic() + timeout_s
    offset = np.zeros(6)
    while time.monotonic() < deadline:
        offset = np.asarray(arm.world_offset, dtype=np.float64).reshape(-1)
        if np.any(np.abs(offset) > 1e-6):
            return offset
        time.sleep(poll_s)
    return offset


def _export(arm: Any, args: argparse.Namespace) -> int:
    axis, device_type = int(arm.axis), int(arm.device_type)
    robot_name = robot_name_for_controller(axis, device_type)
    if robot_name is None:
        print(f"[Failed] controller reports axis={axis}, device_type={device_type}: not a registered robot model")
        return 1
    profile = get_robot_profile(robot_name)
    sn = get_robot_sn(arm)
    if not sn:
        print("[Failed] controller did not report a serial number")
        return 1
    print(f"robot_name     : {robot_name}")
    if not args.force and not has_per_unit_kinematics_calibration(sn, robot_name):
        log_kinematics_sn_status(sn, robot_name)
        print(
            "[Skipped] SN model code {} indicates no per-unit kinematics compensation. "
            "Use nominal URDF without --kinematics-suffix. Pass --force to export anyway.".format(
                parse_sn_model_code(sn)
            )
        )
        return 2

    if not args.kinematics_suffix:
        args.kinematics_suffix = kinematics_suffix_from_sn(sn)
        print(f"kinematics_suffix: {args.kinematics_suffix} (auto from SN {sn})")

    log_kinematics_sn_status(
        sn,
        robot_name,
        kinematics_suffix=args.kinematics_suffix,
        allow_sn_override=args.force,
        kinematics_yaml_dir=args.output_dir,
    )

    try:
        tcp_offset = read_tcp_offset(arm)
    except RuntimeError as exc:
        print(f"[Failed] {exc}; no file written")
        return 1
    world_offset = _read_world_offset(arm)
    if np.any(np.abs(world_offset) > 1e-6):
        print(
            f"[Failed] controller world_offset {world_offset.tolist()} is not zero; the export reads FK in the "
            "robot base frame. Set the world offset to 0 in UFACTORY Studio, export, then restore it."
        )
        return 1
    print(f"tcp_offset     : {tcp_offset.tolist()} (removed from controller FK)")

    chain = load_nominal_chain(profile.assets_dir / profile.default_urdf, joint_names(profile))
    if chain.ee_link != profile.ee_link:
        print(f"[Failed] URDF chain ends at {chain.ee_link}, expected {profile.ee_link}")
        return 1
    try:
        result = identify_from_controller_fk(controller_flange_fk(arm, tcp_offset), chain)
    except (CalibrationIdentificationError, RuntimeError) as exc:
        print(f"[Failed] {exc}; no file written")
        return 1
    print(
        f"controller FK  : rigid chain to {result.rigid_chain_error_m * 1e6:.2f} um "
        f"({result.identification_samples} identification + {result.verification_samples} held-out samples)"
    )
    print(
        f"calibration    : held-out error mean {result.mean_position_error_m * 1e3:.4f} mm, "
        f"max {result.max_position_error_m * 1e3:.4f} mm / {math.degrees(result.max_rotation_error_rad):.4f} deg"
    )
    print(
        f"flange         : {result.flange_axis_offset_m * 1e6:.1f} um off and "
        f"{math.degrees(result.flange_axis_tilt_rad) * 1e3:.2f} mdeg tilted from the last axis "
        "(exact at last joint 0)"
    )

    output_dir = Path(args.output_dir).resolve() if args.output_dir else kinematics_user_dir(robot_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{profile.kinematics_prefix}_kinematics_{args.kinematics_suffix}.yaml"
    data = {
        "format_version": 1,
        "robot_key": profile.key,
        "serial_number": sn,
        "units": {"position": "m", "angle": "rad"},
        "joints": result.joints(chain.joint_names),
    }
    with open(output_file, "w", encoding="utf-8") as f:
        dump(data, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
    print(f"[Success] save to {output_file}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ufactory-gen-kinematics-params",
        description="Export per-unit kinematics YAML from the controller FK",
        allow_abbrev=False,
    )
    add_ip_arg(parser, help="Robot IPv4 address in dotted-decimal form, e.g. 192.168.1.65 (or set XARM_IP)")
    parser.add_argument(
        "--kinematics-suffix",
        type=str,
        default=None,
        help="Suffix for output YAML filename (default: last 6 characters of SN)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output directory (default: robot kinematics/user directory)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Export even when SN indicates no factory compensation (e.g. POE calibration in firmware)",
    )
    return parser


def _default_arm_factory(ip: str) -> Any:
    from xarm.wrapper import XArmAPI

    return XArmAPI(ip, is_radian=True)


def main(
    argv: Sequence[str] | None = None,
    *,
    arm_factory: Callable[[str], Any] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    raw_ip = resolve_ip(args.ip, parser=parser, required=True, message="--ip or XARM_IP is required")
    assert raw_ip is not None
    robot_ip = _validate_robot_ipv4(raw_ip, parser=parser)

    factory = _default_arm_factory if arm_factory is None else arm_factory
    arm = None
    try:
        try:
            arm = factory(robot_ip)
        except Exception as exc:
            print(
                f"[Failed] cannot connect to {robot_ip}: {exc}. "
                "Check the IP, controller power, and host network settings."
            )
            return 1
        if not getattr(arm, "connected", False):
            print(f"[Failed] cannot connect to {robot_ip}. Check the IP, controller power, and host network settings.")
            return 1
        return _export(arm, args)
    finally:
        if arm is not None:
            try:
                arm.disconnect()
            except Exception:
                pass

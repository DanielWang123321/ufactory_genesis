"""Application service joining runtime config, assets, and trajectory checking."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from ufactory.config import ResolvedRuntimeConfig, discover_asset_locator
from ufactory.robots.assembly import resolve_robot_urdf
from ufactory.safety import CollisionBackend, KinematicsBackend, SafetyChecker, TrajectoryCheckReport
from ufactory.trajectory.segments import Program


def load_joint_position_limits(
    urdf_path: str | Path, joint_names: tuple[str, ...]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Load exact lower/upper limits for every configured joint."""

    try:
        root = ET.parse(str(urdf_path)).getroot()
    except (OSError, ET.ParseError) as exc:
        raise ValueError(f"cannot parse URDF joint limits: {exc}") from exc
    joints = {joint.get("name", ""): joint for joint in root.findall("joint")}
    lower: list[float] = []
    upper: list[float] = []
    for name in joint_names:
        joint = joints.get(name)
        limit = None if joint is None else joint.find("limit")
        if limit is None or limit.get("lower") is None or limit.get("upper") is None:
            raise ValueError(f"URDF is missing finite position limits for {name}")
        try:
            lo, hi = float(limit.get("lower", "")), float(limit.get("upper", ""))
        except ValueError as exc:
            raise ValueError(f"URDF has invalid position limits for {name}") from exc
        lower.append(lo)
        upper.append(hi)
    return tuple(lower), tuple(upper)


def create_safety_checker(
    config: ResolvedRuntimeConfig,
    *,
    kinematics: KinematicsBackend | None,
    collision: CollisionBackend | None,
    urdf_path: str | Path | None = None,
) -> SafetyChecker:
    locator = discover_asset_locator()
    path = (
        Path(urdf_path)
        if urdf_path is not None
        else resolve_robot_urdf(
            config.robot.key,
            config.robot.urdf,
            assets_dir=config.robot.assets_dir,
            locator=locator,
            ft_sensor=getattr(config.robot, "ft_sensor", None),
        )
    )
    lower, upper = load_joint_position_limits(path, config.robot.joint_names)
    return SafetyChecker(
        config,
        joint_lower_rad=lower,
        joint_upper_rad=upper,
        kinematics=kinematics,
        collision=collision,
    )


def check_trajectory(
    program: Program,
    config: ResolvedRuntimeConfig,
    *,
    executor: str,
    kinematics: KinematicsBackend | None,
    collision: CollisionBackend | None,
    urdf_path: str | Path | None = None,
) -> TrajectoryCheckReport:
    """Return the full trajectory check report for ``program``."""

    checker = create_safety_checker(
        config,
        kinematics=kinematics,
        collision=collision,
        urdf_path=urdf_path,
    )
    return checker.check_trajectory(program, executor=executor)

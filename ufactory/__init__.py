"""Minimal robot catalog and asset access API."""

from ufactory.config.assets import (
    AssetLayoutError,
    PackageAssetLocator,
    RepositoryAssetLocator,
    discover_asset_locator,
)
from ufactory.control import ArmController
from ufactory.robots.assembly import compose_robot_urdf, supported_end_effectors
from ufactory.robots.paths import robot_assets, robot_urdf, robot_visual_glb_urdf
from ufactory.robots.registry import (
    PROJECT_ROOT,
    ROBOT_PROFILES,
    RobotModelSpec,
    get_robot_profile,
    robot_cli_choices,
)

__all__ = [
    "PROJECT_ROOT",
    "ROBOT_PROFILES",
    "RobotModelSpec",
    "ArmController",
    "AssetLayoutError",
    "PackageAssetLocator",
    "compose_robot_urdf",
    "RepositoryAssetLocator",
    "discover_asset_locator",
    "get_robot_profile",
    "robot_assets",
    "robot_cli_choices",
    "robot_urdf",
    "robot_visual_glb_urdf",
    "supported_end_effectors",
]

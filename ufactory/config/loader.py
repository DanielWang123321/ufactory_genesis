"""Strict layered YAML loader for runtime configuration."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, cast

import yaml

from ufactory.config.assets import AssetLocator, discover_asset_locator
from ufactory.config.models import (
    DYNAMICS_PROFILE_COMPENSATED,
    VALID_DYNAMICS_PROFILES,
    ArmControlProfile,
    ArmDynamicsSpec,
    DynamicsDomainRandomization,
    G2SimulationConfig,
    GripperProfile,
    JointDynamicsValues,
    MotionConfig,
    ResolvedRuntimeConfig,
    RobotiqSimulationConfig,
    RobotSpec,
    SimulationConfig,
    TaskProfile,
    resolve_firmware_control_rate_hz,
)
from ufactory.config.safety_policy import CollisionExemption, SafetyPolicy
from ufactory.robots.assembly import (
    AssemblyError,
    parse_assembly_ref,
    supports_ft_sensor,
    validate_assembly,
    validate_robot_urdf,
)
from ufactory.robots.capabilities import (
    find_end_effector_capability,
    get_end_effector_capability,
    resolve_end_effector_name,
    validate_carrier_combination,
)
from ufactory.robots.registry import get_profile_key_for_robot_name


class ConfigError(ValueError):
    """A source configuration failed strict validation."""


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigError(f"failed to read configuration {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"configuration root must be a mapping: {path}")
    if raw.get("format_version") != 1:
        raise ConfigError(f"{path}: format_version must be 1")
    return cast(dict[str, Any], raw)


def _merge_strict(base: dict[str, Any], override: Mapping[str, Any], *, path: str = "") -> None:
    for key, value in override.items():
        if key == "format_version":
            continue
        dotted = f"{path}.{key}" if path else str(key)
        if key not in base:
            raise ConfigError(f"unknown configuration field: {dotted}")
        original = base[key]
        if isinstance(original, dict):
            if not isinstance(value, Mapping):
                raise ConfigError(f"{dotted} must be a mapping")
            _merge_strict(original, value, path=dotted)
        else:
            base[key] = value


def _validate_finite(value: Any, path: str = "config") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            _validate_finite(item, f"{path}.{key}")
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _validate_finite(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ConfigError(f"{path} must be finite")


def _tuple_floats(value: Any, *, field: str, size: int | None = None) -> tuple[float, ...]:
    if not isinstance(value, list | tuple):
        raise ConfigError(f"{field} must be a sequence")
    result = tuple(float(item) for item in value)
    if size is not None and len(result) != size:
        raise ConfigError(f"{field} expected {size} values, got {len(result)}")
    if not all(math.isfinite(item) for item in result):
        raise ConfigError(f"{field} must contain only finite values")
    return result


def _positive(value: Any, *, field: str, allow_zero: bool = False) -> float:
    number = float(value)
    if not math.isfinite(number) or (number < 0.0 if allow_zero else number <= 0.0):
        relation = "non-negative" if allow_zero else "positive"
        raise ConfigError(f"{field} must be finite and {relation}")
    return number


def _strict_bool(value: Any, *, field: str) -> bool:
    if not isinstance(value, bool):
        raise ConfigError(f"{field} must be a boolean")
    return value


def _strict_optional_bool(value: Any, *, field: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ConfigError(f"{field} must be a boolean or null")
    return value


def _plain(value: Any) -> Any:
    if is_dataclass(value):
        return {item.name: _plain(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, frozenset | set):
        return sorted(_plain(item) for item in value)
    if isinstance(value, tuple | list):
        return [_plain(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value


def _canonical_payload(config: ResolvedRuntimeConfig | dict[str, Any]) -> dict[str, Any]:
    if isinstance(config, dict):
        return config
    payload = cast(dict[str, Any], _plain(config))
    payload.pop("sources", None)
    payload.pop("sha256", None)
    if config.carrier is None:
        payload.pop("carrier", None)
    if config.robot.ft_sensor is None:
        payload["robot"].pop("ft_sensor", None)
    payload["robot"]["capabilities"] = sorted(config.robot.capabilities)
    if config.gripper is not None:
        payload["gripper"]["allowed_contact_links"] = sorted(config.gripper.allowed_contact_links)
    payload["task"]["parameters"] = dict(config.task.parameters)
    payload["task"]["allowed_contacts"] = dict(config.task.allowed_contacts)
    return payload


def config_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def replace_runtime_config(config: ResolvedRuntimeConfig, **changes: Any) -> ResolvedRuntimeConfig:
    """Return a copy of ``config`` with updated fields and a recomputed canonical ``sha256``."""
    if "sha256" in changes:
        raise ValueError("sha256 is computed automatically and cannot be overridden directly")
    updated = replace(config, **changes)
    digest = config_sha256(_canonical_payload(updated))
    if digest == updated.sha256:
        return updated
    return replace(updated, sha256=digest)


def _parse_joint_dynamics_values(raw: Any, *, field: str, dof: int) -> JointDynamicsValues:
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{field} must be a mapping")
    armature = _tuple_floats(raw["armature"], field=f"{field}.armature", size=dof)
    damping = _tuple_floats(raw["damping"], field=f"{field}.damping", size=dof)
    frictionloss = _tuple_floats(raw["frictionloss"], field=f"{field}.frictionloss", size=dof)
    for name, vals in (("armature", armature), ("damping", damping), ("frictionloss", frictionloss)):
        if any(v < 0.0 for v in vals):
            raise ConfigError(f"{field}.{name} values must be non-negative")
    return JointDynamicsValues(armature=armature, damping=damping, frictionloss=frictionloss)


def _parse_arm_dynamics(raw: Any, *, dof: int) -> ArmDynamicsSpec:
    if not isinstance(raw, Mapping):
        raise ConfigError("arm.dynamics must be a mapping")
    kt = _tuple_floats(raw["kt_output_nm_per_a"], field="arm.dynamics.kt_output_nm_per_a", size=dof)
    if any(v <= 0.0 for v in kt):
        raise ConfigError("arm.dynamics.kt_output_nm_per_a values must be positive")
    profiles_raw = raw["profiles"]
    if not isinstance(profiles_raw, Mapping):
        raise ConfigError("arm.dynamics.profiles must be a mapping")
    compensated = _parse_joint_dynamics_values(
        profiles_raw["compensated"], field="arm.dynamics.profiles.compensated", dof=dof
    )
    raw_profile = _parse_joint_dynamics_values(profiles_raw["raw"], field="arm.dynamics.profiles.raw", dof=dof)
    dr_raw = raw["domain_randomization"]
    if not isinstance(dr_raw, Mapping):
        raise ConfigError("arm.dynamics.domain_randomization must be a mapping")
    ranges: dict[str, tuple[float, float]] = {}
    for key in ("armature_rel_range", "damping_rel_range", "frictionloss_rel_range"):
        pair = _tuple_floats(dr_raw[key], field=f"arm.dynamics.domain_randomization.{key}", size=2)
        if pair[0] <= 0.0 or pair[0] > pair[1]:
            raise ConfigError(f"arm.dynamics.domain_randomization.{key} must satisfy 0 < low <= high")
        ranges[key] = (pair[0], pair[1])
    dr = DynamicsDomainRandomization(
        armature_rel_range=ranges["armature_rel_range"],
        damping_rel_range=ranges["damping_rel_range"],
        frictionloss_rel_range=ranges["frictionloss_rel_range"],
    )
    return ArmDynamicsSpec(
        kt_output_nm_per_a=kt,
        compensated=compensated,
        raw=raw_profile,
        domain_randomization=dr,
    )


def _parse_arm_control_profile(arm_data: Mapping[str, Any], *, dof: int) -> ArmControlProfile:
    raw_dyn_profile = arm_data.get("dynamics_profile", DYNAMICS_PROFILE_COMPENSATED)
    if not isinstance(raw_dyn_profile, str) or raw_dyn_profile not in VALID_DYNAMICS_PROFILES:
        raise ConfigError(f"arm.dynamics_profile must be one of {VALID_DYNAMICS_PROFILES}, got {raw_dyn_profile!r}")
    arm_dynamics = _parse_arm_dynamics(arm_data["dynamics"], dof=dof) if "dynamics" in arm_data else None
    arm = ArmControlProfile(
        default_qpos_rad=_tuple_floats(arm_data["default_qpos_rad"], field="arm.default_qpos_rad", size=dof),
        kp=_tuple_floats(arm_data["kp"], field="arm.kp", size=dof),
        kv=_tuple_floats(arm_data["kv"], field="arm.kv", size=dof),
        force_lower_nm=_tuple_floats(arm_data["force_lower_nm"], field="arm.force_lower_nm", size=dof),
        force_upper_nm=_tuple_floats(arm_data["force_upper_nm"], field="arm.force_upper_nm", size=dof),
        effort_limits_nm=_tuple_floats(arm_data["effort_limits_nm"], field="arm.effort_limits_nm", size=dof),
        dynamics_profile=raw_dyn_profile,
        dynamics=arm_dynamics,
    )
    if any(lo >= hi for lo, hi in zip(arm.force_lower_nm, arm.force_upper_nm, strict=True)):
        raise ConfigError("each arm force lower bound must be below its upper bound")
    return arm


def _parse_gripper_profile(gripper_data: Mapping[str, Any]) -> GripperProfile:
    geometry_pairs = gripper_data.get("excluded_geometry_pairs", [])
    if not isinstance(geometry_pairs, list) or any(not isinstance(pair, list | tuple) for pair in geometry_pairs):
        raise ConfigError("gripper.excluded_geometry_pairs must be a list of geometry pairs")
    tcp_offset_raw = _tuple_floats(gripper_data["tcp_offset"], field="gripper.tcp_offset", size=6)
    return GripperProfile(
        adapter=str(gripper_data["adapter"]),
        drive_joint=str(gripper_data["drive_joint"]),
        all_joint_names=tuple(map(str, gripper_data["all_joint_names"])),
        finger_link_names=tuple(map(str, gripper_data["finger_link_names"])),
        open_drive=float(gripper_data["open_drive"]),
        closed_drive=float(gripper_data["closed_drive"]),
        open_gap_m=float(gripper_data["open_gap_m"]),
        closed_gap_m=float(gripper_data["closed_gap_m"]),
        kp=float(gripper_data["kp"]),
        kv=float(gripper_data["kv"]),
        force_lower_n=float(gripper_data["force_lower_n"]),
        force_upper_n=float(gripper_data["force_upper_n"]),
        damping=float(gripper_data["damping"]),
        frictionloss=float(gripper_data["frictionloss"]),
        real_command=_strict_bool(gripper_data["real_command"], field="gripper.real_command"),
        feedback=_strict_bool(gripper_data["feedback"], field="gripper.feedback"),
        closed_loop=_strict_bool(gripper_data["closed_loop"], field="gripper.closed_loop"),
        allowed_contact_links=frozenset(map(str, gripper_data["allowed_contact_links"])),
        grasp_table_clearance_m=float(gripper_data["grasp_table_clearance_m"]),
        grasp_height_extra_m=float(gripper_data["grasp_height_extra_m"]),
        excluded_geometry_pairs=tuple(tuple(pair) for pair in geometry_pairs),
        tcp_offset=(
            tcp_offset_raw[0],
            tcp_offset_raw[1],
            tcp_offset_raw[2],
            tcp_offset_raw[3],
            tcp_offset_raw[4],
            tcp_offset_raw[5],
        ),
    )


@lru_cache(maxsize=32)
def _load_arm_control_defaults_cached(root: Path, canonical: str) -> ArmControlProfile:
    yaml_path = root / f"assets/configs/runtime/robots/{canonical}.yaml"
    data = _read_yaml(yaml_path)
    _validate_finite(data)
    dof = int(data["robot"]["dof"])
    return _parse_arm_control_profile(data["arm"], dof=dof)


@lru_cache(maxsize=32)
def _load_default_arm_control_profile(canonical: str) -> ArmControlProfile:
    locator = discover_asset_locator()
    locator.require(f"assets/configs/runtime/robots/{canonical}.yaml")
    return _load_arm_control_defaults_cached(locator.root.resolve(), canonical)


def load_arm_control_defaults(
    robot_key: str,
    *,
    asset_locator: AssetLocator | None = None,
) -> ArmControlProfile:
    """Load default arm control parameters directly from ``assets/configs/runtime/robots/<key>.yaml``."""
    canonical = get_profile_key_for_robot_name(robot_key)
    if asset_locator is None:
        return _load_default_arm_control_profile(canonical)
    asset_locator.require(f"assets/configs/runtime/robots/{canonical}.yaml")
    return _load_arm_control_defaults_cached(asset_locator.root.resolve(), canonical)


@lru_cache(maxsize=32)
def _load_gripper_profile_defaults_cached(root: Path, canonical: str, rel_yaml: str) -> GripperProfile:
    yaml_path = root / rel_yaml
    data = _read_yaml(yaml_path)
    _validate_finite(data)
    if "gripper" not in data or not isinstance(data["gripper"], Mapping):
        raise ConfigError(f"{yaml_path}: missing required 'gripper' section")
    return _parse_gripper_profile(data["gripper"])


@lru_cache(maxsize=32)
def _load_default_gripper_profile(canonical: str) -> GripperProfile:
    cap = get_end_effector_capability(canonical)
    locator = discover_asset_locator()
    locator.require(cap.config_yaml)
    return _load_gripper_profile_defaults_cached(locator.root.resolve(), canonical, cap.config_yaml)


def load_gripper_profile_defaults(
    gripper: str,
    *,
    asset_locator: AssetLocator | None = None,
) -> GripperProfile:
    """Load default gripper parameters directly from ``assets/configs/runtime/grippers/<name>.yaml``."""
    try:
        canonical = resolve_end_effector_name(gripper)
    except KeyError as exc:
        raise ConfigError(f"unknown gripper: {gripper}") from exc
    if asset_locator is None:
        return _load_default_gripper_profile(canonical)
    cap = get_end_effector_capability(canonical)
    asset_locator.require(cap.config_yaml)
    return _load_gripper_profile_defaults_cached(asset_locator.root.resolve(), canonical, cap.config_yaml)


def _load_arm_dynamics_spec_from_root(root: Path, canonical: str) -> tuple[str, ArmDynamicsSpec] | None:
    rel = f"assets/configs/runtime/robots/{canonical}.yaml"
    yaml_path = root / rel
    if not yaml_path.is_file():
        return None
    arm = _load_arm_control_defaults_cached(root.resolve(), canonical)
    if arm.dynamics is None:
        return None
    return arm.dynamics_profile, arm.dynamics


@lru_cache(maxsize=32)
def _load_default_arm_dynamics_spec(canonical: str) -> tuple[str, ArmDynamicsSpec] | None:
    locator = discover_asset_locator()
    return _load_arm_dynamics_spec_from_root(locator.root, canonical)


def load_arm_dynamics_spec(
    robot_key: str,
    *,
    asset_locator: AssetLocator | None = None,
) -> tuple[str, ArmDynamicsSpec] | None:
    """Load the model-level default dynamics profile name and spec from robot YAML."""
    canonical = get_profile_key_for_robot_name(robot_key)
    if asset_locator is None:
        return _load_default_arm_dynamics_spec(canonical)
    return _load_arm_dynamics_spec_from_root(asset_locator.root, canonical)


def _build_resolved(
    data: dict[str, Any],
    sources: tuple[str, ...],
    *,
    asset_root: Path | None = None,
) -> ResolvedRuntimeConfig:
    _validate_finite(data)
    robot_data = data["robot"]
    dof = int(robot_data["dof"])
    urdf_ref_str = str(robot_data["urdf"])
    try:
        parsed_urdf_ref = parse_assembly_ref(urdf_ref_str)
    except AssemblyError as exc:
        raise ConfigError(str(exc)) from exc
    raw_ft_sensor = robot_data.get("ft_sensor")
    if raw_ft_sensor is not None:
        if isinstance(raw_ft_sensor, bool) or not isinstance(raw_ft_sensor, str) or not raw_ft_sensor.strip():
            raise ConfigError("robot.ft_sensor must be a non-empty string or null")
        raw_ft_sensor = raw_ft_sensor.strip()
    ref_ft_sensor = parsed_urdf_ref.ft_sensor if parsed_urdf_ref is not None else None
    if parsed_urdf_ref is not None and raw_ft_sensor is not None and raw_ft_sensor != ref_ft_sensor:
        raise ConfigError(f"robot.ft_sensor ({raw_ft_sensor!r}) conflicts with assembly urdf ({urdf_ref_str!r})")
    resolved_ft_sensor = ref_ft_sensor if parsed_urdf_ref is not None else raw_ft_sensor
    robot_key_str = str(robot_data["key"])
    if resolved_ft_sensor is not None and not supports_ft_sensor(robot_key_str, resolved_ft_sensor, root=asset_root):
        raise ConfigError(f"robot {robot_key_str} does not support ft_sensor {resolved_ft_sensor!r}")
    robot = RobotSpec(
        key=robot_key_str,
        robot_name=str(robot_data["robot_name"]),
        variant=str(robot_data["variant"]),
        dof=dof,
        joint_names=tuple(map(str, robot_data["joint_names"])),
        ee_link=str(robot_data["ee_link"]),
        assets_dir=str(robot_data["assets_dir"]),
        urdf=urdf_ref_str,
        capabilities=frozenset(map(str, robot_data["capabilities"])),
        environment_contact_pairs=tuple(
            (str(pair[0]), str(pair[1])) for pair in robot_data["environment_contact_pairs"]
        ),
        ft_sensor=resolved_ft_sensor,
    )
    arm = _parse_arm_control_profile(data["arm"], dof=dof)
    task_data = data["task"]
    task_name = str(task_data["name"])
    gripper_data = None if task_name == "reach" else data.get("gripper")
    gripper = _parse_gripper_profile(gripper_data) if gripper_data is not None else None
    task_parameters = task_data["parameters"]
    if not isinstance(task_parameters, Mapping):
        raise ConfigError("task.parameters must be a mapping")
    if task_name in {"pick_place", "packaging_showcase"}:
        object_size = _tuple_floats(
            task_parameters["object_size_m"],
            field="task.parameters.object_size_m",
            size=3,
        )
        if any(value <= 0.0 for value in object_size):
            raise ConfigError("task.parameters.object_size_m values must be positive")
        _positive(task_parameters["object_mass_kg"], field="task.parameters.object_mass_kg")
        for field_name in ("fixed_object_position_m", "fixed_target_position_m", "default_ee_position_m"):
            _tuple_floats(
                task_parameters[field_name],
                field=f"task.parameters.{field_name}",
                size=3,
            )
    if task_name == "pick_place":
        if gripper is None:
            raise ConfigError("pick_place requires a configured gripper")
        _positive(task_parameters["episode_length_s"], field="task.parameters.episode_length_s")
        _positive(task_parameters["control_dt_s"], field="task.parameters.control_dt_s")
        _positive(
            task_parameters["place_object_bottom_clearance_m"],
            field="task.parameters.place_object_bottom_clearance_m",
            allow_zero=True,
        )
        ws_lower = _tuple_floats(
            task_parameters["workspace_lower_m"],
            field="task.parameters.workspace_lower_m",
            size=3,
        )
        ws_upper = _tuple_floats(
            task_parameters["workspace_upper_m"],
            field="task.parameters.workspace_upper_m",
            size=3,
        )
        if any(lower >= upper for lower, upper in zip(ws_lower, ws_upper, strict=True)):
            raise ConfigError("task.parameters.workspace_lower_m must be below workspace_upper_m on every axis")
    if task_name == "reach":
        _positive(task_parameters["episode_length_s"], field="task.parameters.episode_length_s")
        _positive(task_parameters["control_dt_s"], field="task.parameters.control_dt_s")
        _positive(task_parameters["success_distance_m"], field="task.parameters.success_distance_m")
        _positive(task_parameters["action_scale_rad"], field="task.parameters.action_scale_rad")
        _positive(task_parameters["action_clip"], field="task.parameters.action_clip")
        _positive(task_parameters["servo_speed_rad_s"], field="task.parameters.servo_speed_rad_s")
        target_lower = _tuple_floats(
            task_parameters["target_position_lower_m"],
            field="task.parameters.target_position_lower_m",
            size=3,
        )
        target_upper = _tuple_floats(
            task_parameters["target_position_upper_m"],
            field="task.parameters.target_position_upper_m",
            size=3,
        )
        if any(lower >= upper for lower, upper in zip(target_lower, target_upper, strict=True)):
            raise ConfigError(
                "task.parameters.target_position_lower_m must be below target_position_upper_m on every axis"
            )
    if task_name == "packaging_showcase":
        table_size = _tuple_floats(task_parameters["table_size_m"], field="task.parameters.table_size_m", size=3)
        box_size = _tuple_floats(task_parameters["box_outer_size_m"], field="task.parameters.box_outer_size_m", size=3)
        if any(value <= 0.0 for value in (*table_size, *box_size)):
            raise ConfigError("packaging table and box dimensions must be positive")
        table_center = _tuple_floats(task_parameters["table_center_m"], field="task.parameters.table_center_m", size=3)
        box_center = _tuple_floats(task_parameters["box_center_xy_m"], field="task.parameters.box_center_xy_m", size=2)
        wall = _positive(task_parameters["box_wall_thickness_m"], field="task.parameters.box_wall_thickness_m")
        if wall * 2.0 >= min(box_size[0], box_size[1]):
            raise ConfigError("box wall thickness leaves no inner opening")
        for field_name in (
            "box_floor_top_z_m",
            "pregrasp_clearance_m",
            "release_object_bottom_clearance_m",
            "grasp_gap_m",
            "grasp_settle_s",
            "pre_release_settle_s",
            "post_release_settle_s",
            "simulation_release_duration_s",
            "simulation_home_settle_s",
            "lift_success_clearance_m",
            "home_success_distance_m",
        ):
            _positive(task_parameters[field_name], field=f"task.parameters.{field_name}", allow_zero=False)
        _positive(
            task_parameters["simulation_pre_release_relax_duration_s"],
            field="task.parameters.simulation_pre_release_relax_duration_s",
            allow_zero=True,
        )
        collision_margin = float(data["safety"]["min_collision_distance_m"])
        if (
            object_size[0] + 2.0 * (wall + collision_margin) >= box_size[0]
            or object_size[1] + 2.0 * (wall + collision_margin) >= box_size[1]
        ):
            raise ConfigError("configured object plus safety margin does not fit through the box opening")
        if gripper is None:
            raise ConfigError("packaging_showcase requires a configured gripper")
        grasp_gap = float(task_parameters["grasp_gap_m"])
        relax_gap = float(task_parameters["simulation_pre_release_relax_gap_m"])
        for field_name, gap in (("grasp_gap_m", grasp_gap), ("simulation_pre_release_relax_gap_m", relax_gap)):
            if not gripper.closed_gap_m <= gap <= gripper.open_gap_m:
                raise ConfigError(
                    f"task.parameters.{field_name} must be within the configured gripper gap range "
                    f"[{gripper.closed_gap_m}, {gripper.open_gap_m}]"
                )

        object_position = _tuple_floats(
            task_parameters["fixed_object_position_m"],
            field="task.parameters.fixed_object_position_m",
            size=3,
        )
        target_position = _tuple_floats(
            task_parameters["fixed_target_position_m"],
            field="task.parameters.fixed_target_position_m",
            size=3,
        )
        table_top_z = table_center[2] + table_size[2] / 2.0
        object_support_z = object_position[2] - object_size[2] / 2.0
        if not math.isclose(object_support_z, table_top_z, rel_tol=0.0, abs_tol=1e-9):
            raise ConfigError("fixed object must rest on the configured table top")
        floor_top_z = _positive(task_parameters["box_floor_top_z_m"], field="task.parameters.box_floor_top_z_m")
        if floor_top_z <= table_top_z:
            raise ConfigError("box floor top must be above the configured table top")
        floor_thickness = floor_top_z - table_top_z
        if floor_thickness >= box_size[2]:
            raise ConfigError("box floor thickness must be smaller than the box height")
        expected_target_z = floor_top_z + object_size[2] / 2.0
        if not math.isclose(target_position[2], expected_target_z, rel_tol=0.0, abs_tol=1e-9):
            raise ConfigError("fixed target Z must equal box floor top plus half the object height")

        inner_x = box_size[0] - 2.0 * wall
        inner_y = box_size[1] - 2.0 * wall
        if abs(target_position[0] - box_center[0]) + object_size[0] / 2.0 + collision_margin >= inner_x / 2.0:
            raise ConfigError("fixed target X footprint is outside the box opening")
        if abs(target_position[1] - box_center[1]) + object_size[1] / 2.0 + collision_margin >= inner_y / 2.0:
            raise ConfigError("fixed target Y footprint is outside the box opening")

        table_min_x = table_center[0] - table_size[0] / 2.0
        table_max_x = table_center[0] + table_size[0] / 2.0
        table_min_y = table_center[1] - table_size[1] / 2.0
        table_max_y = table_center[1] + table_size[1] / 2.0

        def require_on_table(name: str, center_x: float, center_y: float, size_x: float, size_y: float) -> None:
            if (
                center_x - size_x / 2.0 < table_min_x
                or center_x + size_x / 2.0 > table_max_x
                or center_y - size_y / 2.0 < table_min_y
                or center_y + size_y / 2.0 > table_max_y
            ):
                raise ConfigError(f"configured {name} footprint is outside the table")

        require_on_table("object", object_position[0], object_position[1], object_size[0], object_size[1])
        require_on_table("box", box_center[0], box_center[1], box_size[0], box_size[1])
    task = TaskProfile(
        name=task_name,
        parameters=task_parameters,
        allowed_contacts=task_data["allowed_contacts"],
    )
    motion_data = data["motion"]
    raw_allow_approx = _strict_bool(motion_data.get("allow_approx_motion", False), field="motion.allow_approx_motion")
    motion = MotionConfig(
        rate_hz=_positive(motion_data["rate_hz"], field="motion.rate_hz"),
        joint_speed_rad_s=_positive(motion_data["joint_speed_rad_s"], field="motion.joint_speed_rad_s"),
        joint_acceleration_rad_s2=_positive(
            motion_data["joint_acceleration_rad_s2"], field="motion.joint_acceleration_rad_s2"
        ),
        cartesian_speed_m_s=_positive(motion_data["cartesian_speed_m_s"], field="motion.cartesian_speed_m_s"),
        cartesian_acceleration_m_s2=_positive(
            motion_data["cartesian_acceleration_m_s2"], field="motion.cartesian_acceleration_m_s2"
        ),
        gripper_duration_s=_positive(motion_data["gripper_duration_s"], field="motion.gripper_duration_s"),
        allow_approx_motion=raw_allow_approx,
    )
    simulation_data = data["simulation"]
    expected_sim_rate = resolve_firmware_control_rate_hz(has_ft_sensor=robot.has_ft_sensor)
    raw_sim_rate = simulation_data.get("rate_hz")
    if raw_sim_rate is None:
        simulation_rate_hz = expected_sim_rate
    else:
        if isinstance(raw_sim_rate, bool):
            raise ConfigError("simulation.rate_hz must be finite and positive")
        try:
            simulation_rate_hz = _positive(raw_sim_rate, field="simulation.rate_hz")
        except (TypeError, ValueError) as exc:
            raise ConfigError("simulation.rate_hz must be finite and positive") from exc
        if not math.isclose(simulation_rate_hz, expected_sim_rate, rel_tol=1e-9, abs_tol=1e-9):
            ft_label = "with" if robot.has_ft_sensor else "without"
            raise ConfigError(
                f"simulation.rate_hz must match official firmware rate {expected_sim_rate:g} Hz "
                f"({ft_label} F/T sensor), got {raw_sim_rate}"
            )
    raw_simulation_substeps = simulation_data["substeps"]
    if isinstance(raw_simulation_substeps, bool) or not isinstance(raw_simulation_substeps, int):
        raise ConfigError("simulation.substeps must be a positive integer")
    simulation_substeps = int(raw_simulation_substeps)
    if simulation_substeps < 1:
        raise ConfigError("simulation.substeps must be a positive integer")
    simulation = SimulationConfig(
        backend=str(simulation_data["backend"]),
        precision=str(simulation_data["precision"]),
        seed=int(simulation_data["seed"]),
        substeps=simulation_substeps,
        constraint_solver=str(simulation_data["constraint_solver"]),
        solver_iterations=int(simulation_data["solver_iterations"]),
        noslip_iterations=int(simulation_data["noslip_iterations"]),
        friction_cone=str(simulation_data["friction_cone"]),
        contact_resolution=str(simulation_data["contact_resolution"]),
        constraint_time_constant_s=_positive(
            simulation_data["constraint_time_constant_s"],
            field="simulation.constraint_time_constant_s",
        ),
        use_gjk_collision=_strict_optional_bool(
            simulation_data["use_gjk_collision"], field="simulation.use_gjk_collision"
        ),
        show_viewer=_strict_bool(simulation_data.get("show_viewer", False), field="simulation.show_viewer"),
        g2=G2SimulationConfig(**simulation_data["g2"]),
        robotiq=RobotiqSimulationConfig(**simulation_data["robotiq"]),
        rate_hz=simulation_rate_hz,
    )
    if gripper is not None:
        gripper_cap = find_end_effector_capability(gripper.adapter)
        if gripper_cap is not None and gripper_cap.sim_section == "robotiq":
            max_gap_mm = gripper.open_gap_m * 1000.0
            if not 0.0 <= simulation.robotiq.position_mm <= max_gap_mm + 1e-9:
                raise ConfigError(
                    f"simulation.robotiq.position_mm ({simulation.robotiq.position_mm}) exceeds {gripper.adapter} range [0, {max_gap_mm:g}]"
                )
    safety_data = data["safety"]
    exemptions = tuple(CollisionExemption(**item) for item in safety_data.get("exemptions", []))
    workspace_lower = _tuple_floats(safety_data["workspace_lower_m"], field="safety.workspace_lower_m", size=3)
    workspace_upper = _tuple_floats(safety_data["workspace_upper_m"], field="safety.workspace_upper_m", size=3)
    safety = SafetyPolicy(
        format_version=int(safety_data["format_version"]),
        joint_limit_margin_rad=float(safety_data["joint_limit_margin_rad"]),
        workspace_lower_m=(workspace_lower[0], workspace_lower[1], workspace_lower[2]),
        workspace_upper_m=(workspace_upper[0], workspace_upper[1], workspace_upper[2]),
        z_min_m=float(safety_data["z_min_m"]),
        min_collision_distance_m=float(safety_data["min_collision_distance_m"]),
        max_ik_jump_rad=float(safety_data["max_ik_jump_rad"]),
        max_orientation_step_rad=float(safety_data["max_orientation_step_rad"]),
        max_shadow_joint_error_rad=float(safety_data["max_shadow_joint_error_rad"]),
        max_shadow_ee_error_m=float(safety_data["max_shadow_ee_error_m"]),
        minor_lateness_ratio=float(safety_data["minor_lateness_ratio"]),
        minor_lateness_limit_per_s=int(safety_data["minor_lateness_limit_per_s"]),
        feedback_stale_periods=float(safety_data["feedback_stale_periods"]),
        require_kinematics=_strict_bool(safety_data["require_kinematics"], field="safety.require_kinematics"),
        require_collision=_strict_bool(safety_data["require_collision"], field="safety.require_collision"),
        exemptions=exemptions,
    )
    provisional = ResolvedRuntimeConfig(
        format_version=1,
        robot=robot,
        arm=arm,
        gripper=gripper,
        task=task,
        motion=motion,
        simulation=simulation,
        safety=safety,
        sources=sources,
        sha256="0" * 64,
    )
    digest = config_sha256(_canonical_payload(provisional))
    return ResolvedRuntimeConfig(**{**provisional.__dict__, "sha256": digest})


def load_runtime_config(
    robot_key: str,
    *,
    task: str = "pick_place",
    gripper: str | None = None,
    carrier: str | None = None,
    config_path: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
    asset_locator: AssetLocator | None = None,
) -> ResolvedRuntimeConfig:
    """Load defaults, an optional user YAML, and explicit dotted overrides.

    ``XARM_IP`` is intentionally absent: connection details are runtime input
    and never influence the reproducibility hash.
    """

    locator = asset_locator or discover_asset_locator()
    canonical = get_profile_key_for_robot_name(robot_key)
    robot_path = locator.require(f"assets/configs/runtime/robots/{canonical}.yaml")
    shared_base_paths = (
        locator.require("assets/configs/runtime/motion/default.yaml"),
        locator.require("assets/configs/runtime/simulation/default.yaml"),
        locator.require("assets/configs/runtime/safety/default.yaml"),
    )
    task_path = locator.require(f"assets/configs/runtime/tasks/{task}.yaml")
    data: dict[str, Any] = {"format_version": 1}
    sources: list[str] = []

    robot_layer = _read_yaml(robot_path)
    robot_gripper_override: Mapping[str, Any] | None = None
    for key, value in robot_layer.items():
        if key == "format_version":
            continue
        if key == "gripper":
            if not isinstance(value, Mapping):
                raise ConfigError("gripper must be a mapping")
            robot_gripper_override = value
            continue
        data[key] = value
    sources.append(str(robot_path.relative_to(locator.root)))

    if task != "reach":
        default_urdf = str(data.get("robot", {}).get("urdf", ""))
        try:
            default_ref = parse_assembly_ref(default_urdf)
        except AssemblyError as exc:
            raise ConfigError(str(exc)) from exc
        default_ee = default_ref.end_effector if default_ref is not None else None
        if default_ee is not None:
            default_cap = get_end_effector_capability(default_ee)
            gripper_layer = _read_yaml(locator.require(default_cap.config_yaml))
            if "gripper" not in gripper_layer or not isinstance(gripper_layer["gripper"], Mapping):
                raise ConfigError(f"{default_cap.config_yaml}: missing required 'gripper' section")
            merged_gripper = copy.deepcopy(dict(gripper_layer["gripper"]))
            if robot_gripper_override is not None:
                _merge_strict(merged_gripper, robot_gripper_override, path="gripper")
            data["gripper"] = merged_gripper
            sources.append(default_cap.config_yaml)
        elif robot_gripper_override is not None:
            data["gripper"] = copy.deepcopy(dict(robot_gripper_override))

    for path in shared_base_paths:
        layer = _read_yaml(path)
        if "simulation" in layer and task != "reach":
            base_cap = find_end_effector_capability(data.get("gripper", {}).get("adapter"))
            if base_cap is not None and base_cap.simulation_override is not None:
                layer["simulation"]["constraint_time_constant_s"] = (
                    base_cap.simulation_override.constraint_time_constant_s
                )
                layer["simulation"]["noslip_iterations"] = base_cap.simulation_override.noslip_iterations
        for key, value in layer.items():
            if key != "format_version":
                if key in data:
                    raise ConfigError(f"duplicate default configuration section: {key}")
                data[key] = value
        sources.append(str(path.relative_to(locator.root)))
    if isinstance(data.get("robot"), dict):
        data["robot"].setdefault("ft_sensor", None)
    task_layer = _read_yaml(task_path)
    if "task" not in task_layer:
        raise ConfigError(f"{task_path}: missing required 'task' section")
    data["task"] = task_layer["task"]
    task_overrides = {key: value for key, value in task_layer.items() if key not in {"format_version", "task"}}
    if task_overrides:
        _merge_strict(data, task_overrides)
    sources.append(str(task_path.relative_to(locator.root)))
    for relative in (
        f"assets/configs/runtime/tasks/robots/{canonical}_{task}.yaml",
        f"assets/configs/runtime/safety/robots/{canonical}.yaml",
    ):
        path = locator.root / relative
        if path.is_file():
            _merge_strict(data, _read_yaml(path))
            sources.append(relative)
    normalized_gripper = None if gripper in (None, "default") else str(gripper)
    if normalized_gripper is not None:
        if task == "reach":
            raise ConfigError("reach task does not support gripper configuration")
        default_adapter = str(data.get("gripper", {}).get("adapter", ""))
        cap = find_end_effector_capability(normalized_gripper)
        if cap is None:
            raise ConfigError(f"unknown gripper: {normalized_gripper}")
        if cap.is_base_default_adapter:
            if default_adapter != cap.adapter_key:
                raise ConfigError(f"robot {canonical} does not support gripper {normalized_gripper}")
        else:
            try:
                validate_assembly(canonical, cap.name, root=locator.root)
            except AssemblyError as exc:
                raise ConfigError(str(exc)) from exc
            _merge_strict(data, _read_yaml(locator.require(cap.config_yaml)))
            sources.append(cap.config_yaml)
            if cap.simulation_override is not None:
                data["simulation"]["constraint_time_constant_s"] = cap.simulation_override.constraint_time_constant_s
                data["simulation"]["noslip_iterations"] = cap.simulation_override.noslip_iterations
    if carrier is not None:
        urdf_ref = parse_assembly_ref(str(data.get("robot", {}).get("urdf", "")))
        try:
            validate_carrier_combination(
                canonical,
                carrier,
                mounting_plate=bool(urdf_ref is not None and urdf_ref.mounting_plate),
            )
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
    if config_path is not None:
        user_path = Path(config_path).expanduser().resolve()
        user_layer = _read_yaml(user_path)
        if task == "reach" and "gripper" in user_layer:
            raise ConfigError("reach task does not support gripper configuration")
        _merge_strict(data, user_layer)
        sources.append(str(user_path))
    for dotted, value in (overrides or {}).items():
        dotted_str = str(dotted)
        if task == "reach" and (dotted_str == "gripper" or dotted_str.startswith("gripper.")):
            raise ConfigError(f"reach task does not support gripper configuration override: {dotted_str}")
        keys = dotted_str.split(".")
        target: dict[str, Any] = data
        for key in keys[:-1]:
            current = target.get(key)
            if not isinstance(current, dict):
                raise ConfigError(f"unknown configuration override: {dotted}")
            target = current
        leaf = keys[-1]
        if leaf not in target or isinstance(target[leaf], dict):
            raise ConfigError(f"unknown scalar configuration override: {dotted}")
        target[leaf] = value
    resolved = _build_resolved(data, tuple(sources), asset_root=locator.root)
    if resolved.robot.key != canonical:
        raise ConfigError(f"requested robot {canonical}, but configuration identifies {resolved.robot.key}")
    try:
        validate_robot_urdf(
            resolved.robot.key,
            resolved.robot.urdf,
            assets_dir=resolved.robot.assets_dir,
            locator=locator,
            ft_sensor=resolved.robot.ft_sensor,
        )
    except AssemblyError as exc:
        raise ConfigError(str(exc)) from exc
    return resolved


def resolve_runtime_config_sources(
    config: ResolvedRuntimeConfig,
    locator: AssetLocator | None = None,
) -> tuple[Path, ...]:
    """Resolve both built-in asset paths and user-supplied absolute config override files."""
    asset_locator = locator or discover_asset_locator()
    resolved: list[Path] = []
    seen: set[Path] = set()
    for source in config.sources:
        candidate = Path(source)
        if candidate.is_absolute():
            path = candidate.resolve()
            if not path.is_file():
                raise ConfigError(f"runtime configuration source does not exist: {path}")
        else:
            path = asset_locator.require(source)
        if path not in seen:
            seen.add(path)
            resolved.append(path)
    return tuple(resolved)


def runtime_config_dict(config: ResolvedRuntimeConfig, *, include_provenance: bool = True) -> dict[str, Any]:
    payload = _canonical_payload(config)
    if include_provenance:
        payload["sources"] = list(config.sources)
        payload["sha256"] = config.sha256
    return payload


def dump_runtime_config(config: ResolvedRuntimeConfig) -> str:
    """Return stable, human-readable YAML without initializing any backend."""

    return yaml.safe_dump(runtime_config_dict(config), sort_keys=False, allow_unicode=True)

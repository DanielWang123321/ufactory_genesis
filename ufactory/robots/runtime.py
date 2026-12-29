"""Typed runtime parameters for supported UFACTORY robot profiles."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

from ufactory.config.models import (
    DYNAMICS_PROFILE_COMPENSATED,
    ArmDynamicsSpec,
    JointDynamicsValues,
)
from ufactory.robots.capabilities import (
    END_EFFECTOR_CAPABILITIES,
    find_end_effector_capability,
    get_end_effector_capability,
)
from ufactory.robots.registry import RobotModelSpec, get_robot_profile, joint_names

FloatTuple = tuple[float, ...]
NamedPoseTuple = tuple[tuple[str, FloatTuple], ...]

# ≈ 40°/s; all real-robot motion APIs use rad / rad/s (see real_robot_session).
DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S = math.radians(40.0)


@dataclass(frozen=True)
class ArmControlParams:
    """Runtime arm-control parameters derived from a robot profile."""

    joint_names: tuple[str, ...]
    ee_link: str
    home_qpos: FloatTuple
    default_qpos: FloatTuple
    kp: FloatTuple
    kv: FloatTuple
    force_lower: FloatTuple
    force_upper: FloatTuple
    effort_limits: FloatTuple
    dynamics_profile: str = DYNAMICS_PROFILE_COMPENSATED
    dynamics: ArmDynamicsSpec | None = None

    def resolve_joint_dynamics(self, profile_name: str | None = None) -> JointDynamicsValues | None:
        if self.dynamics is None:
            return None
        chosen = self.dynamics_profile if profile_name is None else str(profile_name)
        return self.dynamics.profile(chosen)


@dataclass(frozen=True)
class DynamicsValidationParams:
    """Per-robot dynamics validation parameters."""

    default_configs: NamedPoseTuple
    stress_configs: NamedPoseTuple = ()
    abs_err_limits: FloatTuple = ()
    l2_err_limit: float = 5.0
    rel_err_limit: float = 0.15
    default_z_min_mm: float = 50.0
    default_move_speed_rad_s: float = DEFAULT_DYNAMICS_MOVE_SPEED_RAD_S
    supports_hardware_validation: bool = False
    # Layered static analysis (L2/L3); L1 uses abs_err_limits / l2_err_limit.
    genesis_internal_abs_limits: FloatTuple = ()
    genesis_internal_l2_limit: float = 0.8
    pd_vs_ref_abs_limits: FloatTuple = ()
    pd_vs_ref_l2_limit: float = 5.0
    mass_rel_fro_limit_warn: float = 0.05
    mass_rel_fro_limit_fail: float = 0.15
    ref_vs_real_abs_scale: float = 1.5


@dataclass(frozen=True)
class GripperControlParams:
    """Optional gripper-control parameters for task and showcase examples.

    ``open_pos``/``close_pos`` are the Genesis drive-DOF values (native units:
    radians for Gripper G2's angled ``drive_joint``, metres for Lite6's
    prismatic ``finger_joint1``) at the fully-open/fully-closed physical
    two-finger gap. ``closed_gap_m``/``open_gap_m`` describe that physical gap
    range. G2 uses its linkage geometry; Lite6 uses linear prismatic travel.
    Increasing the joint value closes G2 and opens Lite6.
    """

    family: str
    drive_joint: str | None
    all_joint_names: tuple[str, ...]
    finger_link_names: tuple[str, ...]
    open_pos: float
    close_pos: float
    closed_gap_m: float
    open_gap_m: float
    kp: float
    kv: float
    force_lower: float
    force_upper: float
    damping: float
    frictionloss: float
    tool_tip_link: str | None = None
    tcp_offset_mm_deg: tuple[float, float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def has_actuated_joints(self) -> bool:
        return bool(self.drive_joint and self.all_joint_names)

    @property
    def has_finger_links(self) -> bool:
        return len(self.finger_link_names) >= 2


@dataclass(frozen=True)
class TaskProfile:
    """Task-level defaults and capability flags."""

    pick_place_supported: bool = False
    showcase_supported: bool = False


@dataclass(frozen=True)
class RobotRuntimeProfile:
    """Resolved profile plus runtime parameters used by examples and validators."""

    model: RobotModelSpec
    arm: ArmControlParams
    dynamics: DynamicsValidationParams
    gripper: GripperControlParams | None = None
    task: TaskProfile = field(default_factory=TaskProfile)


ABS_ERR_FRACTION = 0.10

_HARDWARE_DYNAMICS_KEYS = frozenset({"xarm5_1305", "xarm6_1305", "uf850", "lite6", "xarm7_1305"})


@lru_cache(maxsize=32)
def _gripper_control_params_cached(canonical: str) -> GripperControlParams:
    from ufactory.config.loader import load_gripper_profile_defaults

    cap = get_end_effector_capability(canonical)
    profile = load_gripper_profile_defaults(cap.name)
    # Match canonical family key used across scene/executor paths (e.g. ``bio_gripper_g2`` vs adapter ``bio_g2``).
    family = cap.adapter_key if cap.is_base_default_adapter else cap.name
    return GripperControlParams(
        family=family,
        drive_joint=profile.drive_joint or None,
        all_joint_names=profile.all_joint_names,
        finger_link_names=profile.finger_link_names,
        open_pos=profile.open_drive,
        close_pos=profile.closed_drive,
        closed_gap_m=profile.closed_gap_m,
        open_gap_m=profile.open_gap_m,
        kp=profile.kp,
        kv=profile.kv,
        force_lower=profile.force_lower_n,
        force_upper=profile.force_upper_n,
        damping=profile.damping,
        frictionloss=profile.frictionloss,
        tool_tip_link=cap.tool_tip_link,
        tcp_offset_mm_deg=profile.tcp_offset,
    )


def get_gripper_control_params(name: str) -> GripperControlParams:
    """Load typed gripper control parameters from the single YAML source of truth."""
    cap = get_end_effector_capability(name)
    return _gripper_control_params_cached(cap.name)


def _tuple(values: Iterable[float]) -> FloatTuple:
    return tuple(map(float, values))


def abs_err_limits_from_efforts(
    efforts: FloatTuple,
    *,
    fraction: float = ABS_ERR_FRACTION,
) -> FloatTuple:
    """Per-joint absolute torque error limits (Nm) as a fraction of URDF effort."""
    return tuple(float(e) * fraction for e in efforts)


def _l2_err_limit_from_abs(abs_limits: FloatTuple) -> float:
    return max(2.0, math.sqrt(sum(v * v for v in abs_limits)))


def _generic_default_configs(profile: RobotModelSpec, default_qpos: FloatTuple) -> NamedPoseTuple:
    home = tuple(0.0 for _ in range(profile.dof))
    small_pos = list(home)
    small_neg = list(home)
    for idx in range(profile.dof):
        small_pos[idx] = 0.15 if idx % 2 == 0 else -0.15
        small_neg[idx] = -small_pos[idx]
    return (
        ("0", _tuple(home)),
        ("1", _tuple(default_qpos)),
        ("2", _tuple(small_pos)),
        ("3", _tuple(small_neg)),
    )


def _arm_params(profile: RobotModelSpec) -> ArmControlParams:
    from ufactory.config.loader import load_arm_control_defaults

    arm_cfg = load_arm_control_defaults(profile.key)
    return ArmControlParams(
        joint_names=joint_names(profile),
        ee_link=profile.ee_link,
        home_qpos=tuple(0.0 for _ in range(profile.dof)),
        default_qpos=arm_cfg.default_qpos_rad,
        kp=arm_cfg.kp,
        kv=arm_cfg.kv,
        force_lower=arm_cfg.force_lower_nm,
        force_upper=arm_cfg.force_upper_nm,
        effort_limits=arm_cfg.effort_limits_nm,
        dynamics_profile=arm_cfg.dynamics_profile,
        dynamics=arm_cfg.dynamics,
    )


def _dynamics_params(profile: RobotModelSpec, arm: ArmControlParams) -> DynamicsValidationParams:
    from ufactory.dynamics.poses import default_configs_named_tuple, stress_configs_for_robot

    internal_abs = tuple(0.5 for _ in arm.effort_limits)
    yaml_default = default_configs_named_tuple(profile.key)
    yaml_stress = stress_configs_for_robot(profile.key)
    default_configs = yaml_default or _generic_default_configs(profile, arm.default_qpos)
    stress_configs = yaml_stress
    abs_limits = abs_err_limits_from_efforts(arm.effort_limits)
    l2_limit = _l2_err_limit_from_abs(abs_limits)
    return DynamicsValidationParams(
        default_configs=default_configs,
        stress_configs=stress_configs,
        abs_err_limits=abs_limits,
        l2_err_limit=l2_limit,
        rel_err_limit=0.15,
        default_z_min_mm=50.0,
        supports_hardware_validation=profile.key in _HARDWARE_DYNAMICS_KEYS,
        genesis_internal_abs_limits=internal_abs,
        genesis_internal_l2_limit=0.8,
        pd_vs_ref_abs_limits=abs_limits,
        pd_vs_ref_l2_limit=l2_limit,
    )


def _task_profile(profile: RobotModelSpec) -> TaskProfile:
    return TaskProfile(
        pick_place_supported=any(
            "pick_place" in cap.tasks and profile.supports(name) for name, cap in END_EFFECTOR_CAPABILITIES.items()
        ),
        showcase_supported=any(
            "packaging_showcase" in cap.tasks and profile.supports(name)
            for name, cap in END_EFFECTOR_CAPABILITIES.items()
        ),
    )


def _gripper_params_for(profile: RobotModelSpec, *, gripper: str | None = None) -> GripperControlParams | None:
    choice = None if gripper in (None, "default") else str(gripper)
    if choice == "bare":
        return None
    if choice is None:
        for name, cap in END_EFFECTOR_CAPABILITIES.items():
            if cap.is_base_default_adapter and profile.supports(name):
                return get_gripper_control_params(name)
        return None
    matched_cap = find_end_effector_capability(choice)
    if matched_cap is None:
        raise ValueError(f"Unknown gripper {choice!r} for robot {profile.key}")
    if not profile.supports(matched_cap.name):
        raise ValueError(f"Robot {profile.key} does not support gripper {choice!r}")
    return get_gripper_control_params(matched_cap.name)


def _build_runtime_profile(profile: RobotModelSpec, *, gripper: str | None = None) -> RobotRuntimeProfile:
    arm = _arm_params(profile)
    return RobotRuntimeProfile(
        model=profile,
        arm=arm,
        dynamics=_dynamics_params(profile, arm),
        gripper=_gripper_params_for(profile, gripper=gripper),
        task=_task_profile(profile),
    )


def get_robot_runtime_profile(robot_key: str, *, gripper: str | None = None) -> RobotRuntimeProfile:
    """Resolve a robot key or alias to typed runtime parameters."""
    return _build_runtime_profile(get_robot_profile(robot_key), gripper=gripper)

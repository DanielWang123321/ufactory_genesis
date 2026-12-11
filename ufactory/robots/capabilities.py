"""Single source of truth for end-effector and carrier capabilities."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Final

ROBOT_DISPLAY_ORDER: Final[tuple[str, ...]] = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")

# Pyramidal friction with DEFAULT_IMPRATIO=100.0 stiffens tangential regularization so held objects
# do not creep under gravity, keeping the post-solve no-slip PGS pass off globally.
G2_CONSTRAINT_TIME_CONSTANT_S: Final[float] = 0.00125
G2_NOSLIP_ITERATIONS: Final[int] = 0

BIO_G2_MIN_SPEED_MM_S: Final[float] = 500.0 * 5.0 / 60.0
BIO_G2_MAX_SPEED_MM_S: Final[float] = 4000.0 * 5.0 / 60.0

_ROBOTIQ_JOINT_SUFFIXES: Final[tuple[str, ...]] = (
    "drive_joint",
    "left_finger_joint",
    "left_inner_knuckle_joint",
    "right_outer_knuckle_joint",
    "right_finger_joint",
    "right_inner_knuckle_joint",
)


def _robotiq_joint_names(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}_{suffix}" for suffix in _ROBOTIQ_JOINT_SUFFIXES)


def _format_or_list(items: tuple[str, ...]) -> str:
    if len(items) <= 1:
        return items[0] if items else ""
    return f"{', '.join(items[:-1])} or {items[-1]}"


class GripperActuationKind(str, Enum):
    """Physical end-effector actuation families modeled in simulation."""

    LINKAGE_SERVO = "linkage_servo"
    LEAD_SCREW_PARALLEL = "lead_screw_parallel"
    PNEUMATIC_BINARY = "pneumatic_binary"
    PNEUMATIC_SUCTION = "pneumatic_suction"


@dataclass(frozen=True)
class SimulationPhysicsOverride:
    """Rigid-solver override applied when a calibrated gripper runs in task simulation."""

    constraint_time_constant_s: float
    noslip_iterations: int


@dataclass(frozen=True)
class DemoTuningSpec:
    """Bounds for interactive gripper demo flags shared by view_robot and view_tool."""

    min_position_mm: float
    max_position_mm: float
    default_position_mm: float
    supports_speed_mm_s: bool = False
    min_speed_mm_s: float | None = None
    max_speed_mm_s: float | None = None


@dataclass(frozen=True)
class GripperControlSpec:
    """Physical and PD defaults used to build :class:`~ufactory.robots.runtime.GripperControlParams`."""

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


@dataclass(frozen=True)
class EndEffectorCapability:
    """Centralized capability and metadata descriptor for one end effector."""

    name: str
    display_name: str
    adapter_key: str
    control: GripperControlSpec
    legacy_visual_flag: str
    aliases: tuple[str, ...] = ()
    is_base_default_adapter: bool = False
    overlay_yaml: str | None = None
    simulation_override: SimulationPhysicsOverride | None = None
    sim_section: str = "g2"
    calibrated_adaptive: bool = False
    contact_collision_backend: str | None = None
    uses_dedicated_sim_pipeline: bool = False
    default_sim_executor: str = "servo_j"
    zero_dof: bool = False
    mirror_disable_carry: bool = False
    supports_viewer_demo: bool = False
    demo_tuning: DemoTuningSpec | None = None
    tasks: frozenset[str] = frozenset()
    supported_modes: frozenset[str] = frozenset()
    blocked_controller_modes: frozenset[str] = frozenset()
    hardware_validated_tasks: frozenset[tuple[str, str]] = frozenset()
    hardware_gate_family: str | None = None
    hardware_gate_label: str = ""
    hardware_gate_note: str = ""
    real_packaging_robots: frozenset[str] = frozenset()
    actuation_kind: GripperActuationKind = GripperActuationKind.LINKAGE_SERVO


@dataclass(frozen=True)
class CarrierCapability:
    """Reserved capability descriptor for base-mounted carriers (e.g. linear rails)."""

    name: str
    display_name: str
    supported_robots: tuple[str, ...]
    joint_names: tuple[str, ...]
    joint_type: str = "prismatic"
    travel_m: tuple[float, float] = (0.0, 0.7)
    mount_z_m: float = 0.0
    mount_yaw_rad: float = 0.0
    mutually_exclusive_with_mounting_plate: bool = True
    dynamic_visual_plugin: str | None = None
    available: bool = False


_G2_CAPABILITY = EndEffectorCapability(
    name="gripper_g2",
    display_name="Gripper G2",
    adapter_key="g2",
    aliases=("g2",),
    legacy_visual_flag="with_gripper_g2",
    is_base_default_adapter=True,
    actuation_kind=GripperActuationKind.LINKAGE_SERVO,
    simulation_override=SimulationPhysicsOverride(G2_CONSTRAINT_TIME_CONSTANT_S, G2_NOSLIP_ITERATIONS),
    sim_section="g2",
    calibrated_adaptive=True,
    contact_collision_backend="g2",
    supports_viewer_demo=True,
    demo_tuning=DemoTuningSpec(min_position_mm=0.0, max_position_mm=84.0, default_position_mm=0.0),
    tasks=frozenset({"pick_place", "packaging_showcase"}),
    supported_modes=frozenset({"sim", "dry-run", "sdk-sim", "real"}),
    hardware_validated_tasks=frozenset({("pick_place", "xarm6"), ("packaging_showcase", "xarm6")}),
    real_packaging_robots=frozenset({"xarm6"}),
    control=GripperControlSpec(
        family="g2",
        drive_joint="drive_joint",
        all_joint_names=(
            "drive_joint",
            "left_finger_joint",
            "left_inner_knuckle_joint",
            "right_outer_knuckle_joint",
            "right_finger_joint",
            "right_inner_knuckle_joint",
        ),
        finger_link_names=("left_finger", "right_finger"),
        open_pos=0.057210812728026743,
        close_pos=0.86509464599328212,
        closed_gap_m=0.0,
        open_gap_m=0.084,
        kp=20.0,
        kv=5.0,
        force_lower=-5.0,
        force_upper=5.0,
        damping=0.1,
        frictionloss=0.0,
        tcp_offset_mm_deg=(0.0, 0.0, 178.6, 0.0, 0.0, 0.0),
    ),
)

_BIO_G2_CAPABILITY = EndEffectorCapability(
    name="bio_gripper_g2",
    display_name="Bio Gripper G2",
    adapter_key="bio_g2",
    aliases=("bio_g2",),
    legacy_visual_flag="with_bio_gripper_g2",
    overlay_yaml="assets/configs/runtime/grippers/bio_gripper_g2.yaml",
    actuation_kind=GripperActuationKind.LEAD_SCREW_PARALLEL,
    uses_dedicated_sim_pipeline=True,
    default_sim_executor="servo_cartesian",
    mirror_disable_carry=True,
    supports_viewer_demo=True,
    demo_tuning=DemoTuningSpec(
        min_position_mm=71.0,
        max_position_mm=150.0,
        default_position_mm=71.0,
        supports_speed_mm_s=True,
        min_speed_mm_s=BIO_G2_MIN_SPEED_MM_S,
        max_speed_mm_s=BIO_G2_MAX_SPEED_MM_S,
    ),
    tasks=frozenset({"pick_place"}),
    supported_modes=frozenset({"sim", "dry-run", "sdk-sim", "real"}),
    blocked_controller_modes=frozenset({"sdk-sim", "real"}),
    hardware_validated_tasks=frozenset({("pick_place", "xarm6")}),
    hardware_gate_family="bio_g2",
    hardware_gate_label="Bio Gripper G2",
    control=GripperControlSpec(
        family="bio_gripper_g2",
        drive_joint="bio_gripper_g2_right_finger_joint",
        all_joint_names=("bio_gripper_g2_right_finger_joint", "bio_gripper_g2_left_finger_joint"),
        finger_link_names=("bio_gripper_g2_left_finger", "bio_gripper_g2_right_finger"),
        open_pos=(150.0 - 71.0) / 2000.0,
        close_pos=0.0,
        closed_gap_m=0.071,
        open_gap_m=0.150,
        kp=16000.0,
        kv=40.0,
        force_lower=-20.0,
        force_upper=20.0,
        damping=0.1,
        frictionloss=0.0,
        tool_tip_link="bio_gripper_g2_tcp_link",
        tcp_offset_mm_deg=(157.64, 0.0, 59.5, 0.0, 0.0, 0.0),
    ),
)

_ROBOTIQ_2F_85_CAPABILITY = EndEffectorCapability(
    name="robotiq_2f_85",
    display_name="Robotiq 2F-85",
    adapter_key="robotiq_2f_85",
    legacy_visual_flag="with_robotiq_2f_85",
    overlay_yaml="assets/configs/runtime/grippers/robotiq_2f_85.yaml",
    actuation_kind=GripperActuationKind.LINKAGE_SERVO,
    simulation_override=SimulationPhysicsOverride(G2_CONSTRAINT_TIME_CONSTANT_S, G2_NOSLIP_ITERATIONS),
    sim_section="robotiq",
    calibrated_adaptive=True,
    contact_collision_backend="robotiq",
    supports_viewer_demo=True,
    demo_tuning=DemoTuningSpec(min_position_mm=0.0, max_position_mm=85.0, default_position_mm=0.0),
    tasks=frozenset({"pick_place", "packaging_showcase"}),
    supported_modes=frozenset({"sim", "dry-run", "sdk-sim", "real"}),
    blocked_controller_modes=frozenset({"sdk-sim", "real"}),
    hardware_validated_tasks=frozenset({("pick_place", "xarm6")}),
    hardware_gate_family="robotiq",
    hardware_gate_label="Robotiq",
    hardware_gate_note="(11 mm flange adapter, controller TCP offset / load set)",
    control=GripperControlSpec(
        family="robotiq_2f_85",
        drive_joint="robotiq_2f_85_drive_joint",
        all_joint_names=_robotiq_joint_names("robotiq_2f_85"),
        finger_link_names=("robotiq_2f_85_left_finger", "robotiq_2f_85_right_finger"),
        open_pos=0.0,
        close_pos=0.8014334346423151,
        closed_gap_m=0.0,
        open_gap_m=0.085,
        kp=120.0,
        kv=10.0,
        force_lower=-30.0,
        force_upper=30.0,
        damping=0.1,
        frictionloss=0.0,
        tcp_offset_mm_deg=(0.0, 0.0, 173.8, 0.0, 0.0, 0.0),
    ),
)

_ROBOTIQ_2F_140_CAPABILITY = EndEffectorCapability(
    name="robotiq_2f_140",
    display_name="Robotiq 2F-140",
    adapter_key="robotiq_2f_140",
    legacy_visual_flag="with_robotiq_2f_140",
    overlay_yaml="assets/configs/runtime/grippers/robotiq_2f_140.yaml",
    actuation_kind=GripperActuationKind.LINKAGE_SERVO,
    simulation_override=SimulationPhysicsOverride(G2_CONSTRAINT_TIME_CONSTANT_S, G2_NOSLIP_ITERATIONS),
    sim_section="robotiq",
    calibrated_adaptive=True,
    contact_collision_backend="robotiq",
    supports_viewer_demo=True,
    demo_tuning=DemoTuningSpec(min_position_mm=0.0, max_position_mm=140.0, default_position_mm=0.0),
    tasks=frozenset({"pick_place", "packaging_showcase"}),
    supported_modes=frozenset({"sim", "dry-run", "sdk-sim", "real"}),
    blocked_controller_modes=frozenset({"sdk-sim", "real"}),
    hardware_validated_tasks=frozenset(),
    hardware_gate_family="robotiq",
    hardware_gate_label="Robotiq",
    hardware_gate_note="(11 mm flange adapter, controller TCP offset / load set)",
    control=GripperControlSpec(
        family="robotiq_2f_140",
        drive_joint="robotiq_2f_140_drive_joint",
        all_joint_names=_robotiq_joint_names("robotiq_2f_140"),
        finger_link_names=("robotiq_2f_140_left_finger", "robotiq_2f_140_right_finger"),
        open_pos=0.0038593285902723817,
        close_pos=0.7665940156296729,
        closed_gap_m=0.0,
        open_gap_m=0.140,
        kp=120.0,
        kv=10.0,
        force_lower=-30.0,
        force_upper=30.0,
        damping=0.1,
        frictionloss=0.0,
        tcp_offset_mm_deg=(0.0, 0.0, 246.1, 0.0, 0.0, 0.0),
    ),
)

_VACUUM_CAPABILITY = EndEffectorCapability(
    name="vacuum_gripper",
    display_name="Vacuum Gripper",
    adapter_key="vacuum_gripper",
    legacy_visual_flag="with_vacuum_gripper",
    overlay_yaml="assets/configs/runtime/grippers/vacuum_gripper.yaml",
    actuation_kind=GripperActuationKind.PNEUMATIC_SUCTION,
    zero_dof=True,
    mirror_disable_carry=True,
    tasks=frozenset({"pick_place"}),
    supported_modes=frozenset({"dry-run", "sdk-sim", "real"}),
    control=GripperControlSpec(
        family="vacuum_gripper",
        drive_joint=None,
        all_joint_names=(),
        finger_link_names=(),
        open_pos=0.0,
        close_pos=0.0,
        closed_gap_m=0.0,
        open_gap_m=0.0,
        kp=0.0,
        kv=0.0,
        force_lower=0.0,
        force_upper=0.0,
        damping=0.0,
        frictionloss=0.0,
        tool_tip_link="vacuum_tcp",
        tcp_offset_mm_deg=(0.0, 0.0, 126.0, 0.0, 0.0, 0.0),
    ),
)

_LITE6_GRIPPER_CAPABILITY = EndEffectorCapability(
    name="lite6_gripper",
    display_name="Lite6 Gripper",
    adapter_key="lite6",
    aliases=("lite6",),
    legacy_visual_flag="with_lite6_gripper",
    is_base_default_adapter=True,
    actuation_kind=GripperActuationKind.PNEUMATIC_BINARY,
    supports_viewer_demo=True,
    tasks=frozenset({"pick_place", "packaging_showcase"}),
    supported_modes=frozenset({"sim", "dry-run", "sdk-sim", "real"}),
    hardware_validated_tasks=frozenset({("pick_place", "lite6"), ("packaging_showcase", "lite6")}),
    real_packaging_robots=frozenset({"lite6"}),
    control=GripperControlSpec(
        family="lite6",
        drive_joint="finger_joint1",
        all_joint_names=("finger_joint1", "finger_joint2"),
        finger_link_names=("uflite_finger1", "uflite_finger2"),
        open_pos=0.0089,
        close_pos=0.0,
        closed_gap_m=0.020,
        open_gap_m=0.038,
        kp=500.0,
        kv=50.0,
        force_lower=-20.0,
        force_upper=20.0,
        damping=0.05,
        frictionloss=0.0,
        tcp_offset_mm_deg=(0.0, 0.0, 75.3, 0.0, 0.0, 0.0),
    ),
)

_LITE6_VACUUM_CAPABILITY = EndEffectorCapability(
    name="lite6_vacuum_gripper",
    display_name="Lite6 Vacuum Gripper",
    adapter_key="lite6_vacuum_gripper",
    legacy_visual_flag="with_lite6_vacuum_gripper",
    actuation_kind=GripperActuationKind.PNEUMATIC_SUCTION,
    zero_dof=True,
    control=GripperControlSpec(
        family="lite6_vacuum_gripper",
        drive_joint=None,
        all_joint_names=(),
        finger_link_names=(),
        open_pos=0.0,
        close_pos=0.0,
        closed_gap_m=0.0,
        open_gap_m=0.0,
        kp=0.0,
        kv=0.0,
        force_lower=0.0,
        force_upper=0.0,
        damping=0.0,
        frictionloss=0.0,
        tool_tip_link="link_tcp",
        tcp_offset_mm_deg=(0.0, 0.0, 61.0, 0.0, 0.0, 0.0),
    ),
)

_CAPABILITY_ENTRIES: Final[tuple[EndEffectorCapability, ...]] = (
    _G2_CAPABILITY,
    _BIO_G2_CAPABILITY,
    _ROBOTIQ_2F_85_CAPABILITY,
    _ROBOTIQ_2F_140_CAPABILITY,
    _VACUUM_CAPABILITY,
    _LITE6_GRIPPER_CAPABILITY,
    _LITE6_VACUUM_CAPABILITY,
)

END_EFFECTOR_CAPABILITIES: Final[Mapping[str, EndEffectorCapability]] = MappingProxyType(
    {cap.name: cap for cap in _CAPABILITY_ENTRIES}
)

# Reserved slot for base-mounted carriers (e.g. AL0700 linear rail). Populated once assets land in assembly.yaml.
CARRIER_CAPABILITIES: Final[Mapping[str, CarrierCapability]] = MappingProxyType({})


def _build_index() -> Mapping[str, EndEffectorCapability]:
    index: dict[str, EndEffectorCapability] = {}
    for cap in _CAPABILITY_ENTRIES:
        keys = (cap.name, cap.adapter_key, *cap.aliases)
        for token in keys:
            existing = index.get(token)
            if existing is not None and existing is not cap:
                raise RuntimeError(f"duplicate end-effector key {token!r} between {existing.name!r} and {cap.name!r}")
            index[token] = cap
    return MappingProxyType(index)


_END_EFFECTOR_INDEX: Final[Mapping[str, EndEffectorCapability]] = _build_index()


def canonical_end_effectors() -> tuple[str, ...]:
    """Return canonical ``assembly.yaml`` end-effector keys in registry order."""
    return tuple(END_EFFECTOR_CAPABILITIES)


def find_end_effector_capability(name: str | None) -> EndEffectorCapability | None:
    """Resolve an end-effector name, adapter key, or alias to its capability, or ``None``."""
    if name in (None, "default", "bare"):
        return None
    return _END_EFFECTOR_INDEX.get(str(name))


def resolve_end_effector_name(name: str) -> str:
    """Resolve an end-effector name, adapter key, or alias to its canonical name."""
    cap = find_end_effector_capability(name)
    if cap is None:
        raise KeyError(f"unknown end effector: {name!r}")
    return cap.name


def get_end_effector_capability(name: str) -> EndEffectorCapability:
    """Return :class:`EndEffectorCapability` for any canonical name, adapter key, or alias."""
    cap = find_end_effector_capability(name)
    if cap is None:
        raise KeyError(f"unknown end effector: {name!r}")
    return cap


def task_gripper_choices(task: str, *, include_default: bool = True) -> tuple[str, ...]:
    """Return CLI ``--gripper`` choices supported by ``task`` in canonical order."""
    matches: list[str] = ["default"] if include_default else []
    # Preserve established CLI choice ordering for pick_place / packaging_showcase.
    preferred = (
        ("gripper_g2", "bio_gripper_g2", "lite6_gripper", "robotiq_2f_85", "robotiq_2f_140", "vacuum_gripper")
        if task == "pick_place"
        else canonical_end_effectors()
    )
    for name in preferred:
        cap = END_EFFECTOR_CAPABILITIES[name]
        if task in cap.tasks and name not in matches:
            matches.append(name)
    for name, cap in END_EFFECTOR_CAPABILITIES.items():
        if task in cap.tasks and name not in matches:
            matches.append(name)
    return tuple(matches)


def viewer_demo_grippers() -> tuple[str, ...]:
    """Return canonical end-effector names supporting ``--gripper-demo``."""
    order = ("gripper_g2", "robotiq_2f_85", "robotiq_2f_140", "lite6_gripper", "bio_gripper_g2")
    ordered = [n for n in order if END_EFFECTOR_CAPABILITIES[n].supports_viewer_demo]
    for name, cap in END_EFFECTOR_CAPABILITIES.items():
        if cap.supports_viewer_demo and name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def calibrated_demo_grippers() -> tuple[str, ...]:
    """Return canonical end-effector names exposing calibrated demo range tuning flags."""
    order = ("gripper_g2", "robotiq_2f_85", "robotiq_2f_140", "bio_gripper_g2")
    ordered = [n for n in order if END_EFFECTOR_CAPABILITIES[n].demo_tuning is not None]
    for name, cap in END_EFFECTOR_CAPABILITIES.items():
        if cap.demo_tuning is not None and name not in ordered:
            ordered.append(name)
    return tuple(ordered)


def calibrated_adaptive_adapters() -> frozenset[str]:
    """Return adapter keys using calibrated adaptive rigid-contact simulation."""
    return frozenset(cap.adapter_key for cap in _CAPABILITY_ENTRIES if cap.calibrated_adaptive)


def is_calibrated_adaptive_gripper(name: str | None) -> bool:
    """Whether ``name`` uses a calibrated adaptive gripper solver path (G2 / Robotiq)."""
    cap = find_end_effector_capability(name)
    return bool(cap is not None and cap.calibrated_adaptive)


def simulation_section_for_gripper(name: str | None) -> str:
    """Return the ``simulation.<section>`` name (``'g2'`` or ``'robotiq'``) for CLI overrides."""
    cap = find_end_effector_capability(name)
    return cap.sim_section if cap is not None else "g2"


def tool_tip_link_for_gripper(name: str | None) -> str | None:
    """Return URDF TCP link override for ``name``, if any."""
    cap = find_end_effector_capability(name)
    return cap.control.tool_tip_link if cap is not None else None


def supported_robot_names_for_end_effector(name: str, *, root: Path | None = None) -> tuple[str, ...]:
    """Resolve compatible short robot names in display order from ``assets/urdf/assembly.yaml``."""
    from ufactory.robots.assembly import get_end_effector
    from ufactory.robots.registry import get_robot_profile

    ee = get_end_effector(resolve_end_effector_name(name), root)
    names = {get_robot_profile(key).robot_name for key in ee.robots}
    ordered = [r for r in ROBOT_DISPLAY_ORDER if r in names]
    ordered.extend(sorted(names - set(ordered)))
    return tuple(ordered)


def hardware_validated_combinations(family: str) -> frozenset[tuple[str, str, str]]:
    """Return validated ``(task, robot_name, canonical_gripper)`` tuples for ``family``."""
    out: set[tuple[str, str, str]] = set()
    for cap in _CAPABILITY_ENTRIES:
        if cap.hardware_gate_family == family:
            for task, robot_name in cap.hardware_validated_tasks:
                out.add((task, robot_name, cap.name))
    return frozenset(out)


def gripper_mode_error(task: str, robot: str, gripper: str | None, mode: str) -> str | None:
    """Return a CLI validation message when ``(task, robot, gripper, mode)`` is blocked, else ``None``."""
    if gripper in (None, "default", "bare"):
        return None
    cap = find_end_effector_capability(gripper)
    if cap is None:
        return None
    from ufactory.robots.registry import get_robot_profile

    robot_name = str(get_robot_profile(robot).robot_name)
    if cap.zero_dof and "sim" not in cap.supported_modes:
        supported_robots = supported_robot_names_for_end_effector(cap.name)
        if robot_name not in supported_robots:
            return f"--gripper {cap.name} requires --robot {_format_or_list(supported_robots)}"
        if mode not in cap.supported_modes:
            return (
                f"{cap.name} {task} does not model suction physics for --mode {mode}; "
                "use --mode dry-run, --mode sdk-sim, or --mode real (optionally with --visual)"
            )
        return None
    if mode in cap.blocked_controller_modes and (task, robot_name) not in cap.hardware_validated_tasks:
        if cap.hardware_gate_family == "robotiq":
            validated_items = sorted(hardware_validated_combinations("robotiq"))
            validated = ", ".join(f"{t} on {r} with {g}" for t, r, g in validated_items)
        else:
            validated = ", ".join(f"{t} on {r}" for t, r in sorted(cap.hardware_validated_tasks))
        note = f" {cap.hardware_gate_note}" if cap.hardware_gate_note else ""
        return (
            f"--gripper {gripper} currently requires --mode sim or dry-run for {task} on {robot}: "
            f"{cap.hardware_gate_label} on a real controller has only been validated on hardware for {validated}{note}"
        )
    return None


def available_carriers() -> tuple[str, ...]:
    """Return registered carrier keys."""
    return tuple(CARRIER_CAPABILITIES)


def validate_carrier_combination(
    robot_key: str,
    carrier: str | None,
    *,
    mounting_plate: bool = False,
    registry: Mapping[str, CarrierCapability] | None = None,
) -> CarrierCapability | None:
    """Validate that ``carrier`` is registered, available, compatible with ``robot_key``, and plate-exclusive."""
    if carrier is None:
        return None
    table = CARRIER_CAPABILITIES if registry is None else registry
    if carrier not in table:
        raise ValueError(f"unknown carrier: {carrier!r} (available: {sorted(table)})")
    spec = table[carrier]
    if not spec.available:
        raise ValueError(f"carrier {carrier!r} is reserved in schema but assets/controller support are not yet enabled")
    from ufactory.robots.registry import get_profile_key_for_robot_name

    canonical = get_profile_key_for_robot_name(robot_key)
    if canonical not in spec.supported_robots:
        raise ValueError(
            f"carrier {carrier!r} is not supported on {canonical}; supported robots: {list(spec.supported_robots)}"
        )
    if mounting_plate and spec.mutually_exclusive_with_mounting_plate:
        raise ValueError(f"carrier {carrier!r} and mounting_plate are mutually exclusive")
    return spec


def render_robot_capability_table(lang: str = "en", *, root: Path | None = None) -> list[str]:
    """Render the Markdown robot/end-effector capability table for ``examples/README*.md``."""
    if lang not in {"en", "zh"}:
        raise ValueError(f"unsupported table language: {lang!r}")
    from ufactory.robots.assembly import supported_end_effectors, supports_accessory
    from ufactory.robots.registry import get_robot_profile

    sep = ", " if lang == "en" else "、"
    if lang == "en":
        lines = [
            "| Robot | End effectors | Camera stand compatibility | Sim & preflight | Real packaging |",
            "|---|---|---|---|---|",
        ]
    else:
        lines = [
            "| 机械臂 | 可用末端 | 相机支架适配 | 仿真与预检 | 真机装箱 |",
            "|---|---|---|---|---|",
        ]
    for robot_name in ROBOT_DISPLAY_ORDER:
        profile = get_robot_profile(robot_name)
        supported_set = set(supported_end_effectors(profile.key, root=root))
        ees = [name for name in END_EFFECTOR_CAPABILITIES if name in supported_set]
        ee_text = sep.join(END_EFFECTOR_CAPABILITIES[ee].display_name for ee in ees)

        cam_ok = [
            END_EFFECTOR_CAPABILITIES[ee].display_name
            for ee in ees
            if supports_accessory(profile.key, "camera_stand", ee, root=root)
        ]
        cam_no = [
            END_EFFECTOR_CAPABILITIES[ee].display_name
            for ee in ees
            if not supports_accessory(profile.key, "camera_stand", ee, root=root)
        ]
        bare_label = "Bare arm" if lang == "en" else "裸臂"
        cam_items = ([bare_label] if supports_accessory(profile.key, "camera_stand", None, root=root) else []) + cam_ok
        cam_text = sep.join(cam_items)
        if cam_no:
            excluded = sep.join(cam_no)
            cam_text += f" (not {excluded})" if lang == "en" else f"（不适配 {excluded}）"

        sim_text = "Yes" if lang == "en" else "支持"
        real_pkg = [
            END_EFFECTOR_CAPABILITIES[ee].display_name
            for ee in ees
            if robot_name in END_EFFECTOR_CAPABILITIES[ee].real_packaging_robots
        ]
        real_text = sep.join(real_pkg) if real_pkg else "—"
        lines.append(f"| `{robot_name}` | {ee_text} | {cam_text} | {sim_text} | {real_text} |")
    return lines

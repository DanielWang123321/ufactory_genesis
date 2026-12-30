"""Scene construction for the trajectory pick-place pipeline.

Robot-generic Genesis scene builder for the pick-place trajectory pipeline
(originally written for xArm6 scripted pick-place demos). Returns a typed
context (entities, dof indices, PD gains, finger offsets, key heights) reused
across xArm5/6/7, UF850 (Gripper G2 / Bio Gripper G2) and Lite6 (parallel gripper). Single
environment, robot base at table height.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ufactory.config import load_runtime_config, resolve_manipulation_object_spec
from ufactory.config.models import resolve_firmware_control_rate_hz
from ufactory.kinematics.calibration import prepare_robot_model_for_verification
from ufactory.kinematics.genesis import solve_home_ik
from ufactory.kinematics.orientation import GRIPPER_DOWN_RPY_RAD
from ufactory.robots.assembly import compose_robot_urdf, get_ft_sensor, supports_ft_sensor
from ufactory.robots.capabilities import find_end_effector_capability
from ufactory.robots.registry import get_profile_key_for_robot_name, joint_names
from ufactory.robots.runtime import GripperControlParams, RobotRuntimeProfile, get_robot_runtime_profile
from ufactory.simulation import (
    DEFAULT_CONSTRAINT_SOLVER,
    DEFAULT_CONSTRAINT_TIMECONST,
    DEFAULT_CONTACT_RESOLUTION,
    DEFAULT_FRICTION_CONE,
    DEFAULT_NOSLIP_ITERATIONS,
    DEFAULT_SOLVER_ITERATIONS,
    GenesisRuntimeManager,
    make_rigid_options,
    validate_g2_contact_substeps,
    validate_robotiq_contact_substeps,
)
from ufactory.simulation.collision import apply_collision_geometry_filters
from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface

if TYPE_CHECKING:
    import torch


def __getattr__(name: str) -> Any:
    if name == "gs":
        import genesis as gs_mod

        globals()["gs"] = gs_mod
        return gs_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _genesis() -> Any:
    existing = globals().get("gs")
    return existing if existing is not None else __getattr__("gs")


TABLE_HEIGHT = 0.4  # meters; robot base sits on the table surface
DEFAULT_ROBOT_BASE_POS = (0.30, 0.00, TABLE_HEIGHT)
# Lite6 has a 440 mm reach (vs. 700-850 mm for the other arms). The installed
# reversed Lite6 gripper has a 20-38 mm physical opening, so the default task
# uses the shared cube with closer-in configured workspace coordinates.

# Default grasp gaps intentionally close past the 30 mm cube faces so Genesis
# rigid contact and friction decide whether the block can be carried. Gripper
# G2 uses a 22 mm target: enough preload for the 30 mm cube while avoiding the
# visible contact chatter caused by stronger 15 mm over-closure. Reversed Lite6
# is limited by its physical 20 mm minimum opening.
DEFAULT_GRIPPER_GRASP_GAP_M = 0.022
LITE6_DEFAULT_GRIPPER_GRASP_GAP_M = 0.020

RIGID_SOLVER_ITERATIONS = DEFAULT_SOLVER_ITERATIONS
RIGID_NOSLIP_ITERATIONS = DEFAULT_NOSLIP_ITERATIONS
RIGID_CONSTRAINT_TIMECONST = DEFAULT_CONSTRAINT_TIMECONST
# Painted wood block and silicone fingertip pads. Size and mass come from the
# shared pick-place runtime configuration; contact stiffness remains code policy.
OBJ_FRICTION = 1.0
FINGER_FRICTION = 1.2
_UNSET: Any = object()


@dataclass
class TrajSceneContext:
    scene: object
    robot: object
    obj: object
    target_marker: object
    ik_link: object
    left_finger: object | None
    right_finger: object | None
    arm_dof_idx: list[int]
    gripper_dof_idx: list[int]
    all_gripper_dof_idx: list[int]
    down_quat: torch.Tensor
    home_qpos: np.ndarray
    base_pos_world: tuple[float, float, float]
    visual_model: str
    finger_z_offset: float
    finger_y_gap: float
    # Key link6 heights in the **robot base frame** (z above the base / table).
    grasp_link6_z: float
    pre_grasp_link6_z: float
    lift_link6_z: float
    base_yaw_rad: float = 0.0
    control_all_gripper_dofs: bool = False
    control_all_gripper_dofs_on_open: bool = False
    gripper_open_dof_idx: list[int] = field(default_factory=list)
    # Optional staged opening: use these DOFs until the measured horizontal
    # finger span grows by ``gripper_initial_open_clearance_m``.
    gripper_initial_open_dof_idx: list[int] = field(default_factory=list)
    gripper_initial_open_clearance_m: float = 0.0
    # Binary grippers receive their final open/close target at command start;
    # the segment duration is retained as their mechanical settle window.
    gripper_binary_commands: bool = False
    robot_urdf_path: str = ""
    kinematics_yaml_path: str | None = None
    kinematics_suffix: str | None = None
    robot_key: str = "xarm6_1305"
    gripper: GripperControlParams | None = None
    home_pos_base: list[float] = field(default_factory=list)
    table_height: float = TABLE_HEIGHT
    obj_xy: tuple[float, float] = (0.0, 0.0)
    place_xy: tuple[float, float] = (0.0, 0.0)
    obj_size: tuple[float, float, float] = (0.0, 0.0, 0.0)
    obj_mass_kg: float = 0.0
    obj_pos_base: tuple[float, float, float] = (0.0, 0.0, 0.0)
    place_pos_base: tuple[float, float, float] = (0.0, 0.0, 0.0)
    g2_settings: object | None = None
    g2_controller: object | None = None
    robotiq_settings: object | None = None
    robotiq_controller: object | None = None
    sim_gripper: object | None = None
    simulation_parameters: dict = field(default_factory=dict)
    sim_rate_hz: float = 250.0
    arm_controller: object | None = None
    arm_servo: object | None = None
    arm_feedforward: bool = False
    arm_collision_monitor: object | None = None
    arm_torque_adapter: object | None = None
    gripper_dof_multipliers: tuple[float, ...] = ()
    tool_tip_link: object | None = None
    tcp_offset_flange_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    left_contact_sensor: object | None = None
    right_contact_sensor: object | None = None

    def base_to_world(self, pos_base) -> list[float]:
        """Convert a base-frame xyz (m) to the Genesis world frame (m)."""
        p = [float(pos_base[0]), float(pos_base[1]), float(pos_base[2])]
        c = math.cos(self.base_yaw_rad)
        s = math.sin(self.base_yaw_rad)
        return [
            self.base_pos_world[0] + c * p[0] - s * p[1],
            self.base_pos_world[1] + s * p[0] + c * p[1],
            self.base_pos_world[2] + p[2],
        ]

    def world_to_base(self, pos_world) -> list[float]:
        """Convert a Genesis world-frame xyz (m) to the robot base frame."""
        dx = float(pos_world[0]) - self.base_pos_world[0]
        dy = float(pos_world[1]) - self.base_pos_world[1]
        dz = float(pos_world[2]) - self.base_pos_world[2]
        c = math.cos(self.base_yaw_rad)
        s = math.sin(self.base_yaw_rad)
        return [c * dx + s * dy, -s * dx + c * dy, dz]

    def get_joints_torque(self, *, dt_s: float | None = None) -> tuple[int, list[float]]:
        """Read firmware-aligned simulated joint torques (Nm) if torque adapter is attached."""
        adapter = getattr(self, "arm_torque_adapter", None)
        if adapter is not None:
            return adapter.get_joints_torque(dt_s=dt_s)
        ctrl = getattr(self, "arm_controller", None)
        if ctrl is not None and callable(getattr(ctrl, "get_joints_torque", None)):
            return ctrl.get_joints_torque()
        raise RuntimeError("TrajSceneContext has neither arm_torque_adapter nor arm_controller")

    def rebind_arm_controller(self, arm_controller: object | None) -> None:
        """Replace ``arm_controller`` and keep ``arm_torque_adapter`` bound to the same controller."""
        from ufactory.simulation import build_arm_torque_adapter

        self.arm_controller = arm_controller
        self.arm_torque_adapter = build_arm_torque_adapter(self.robot, self.arm_dof_idx, arm_controller)


def _base_to_world(base_pos_world: tuple[float, float, float], pos_base) -> list[float]:
    p = [float(pos_base[0]), float(pos_base[1]), float(pos_base[2])]
    return [p[0] + base_pos_world[0], p[1] + base_pos_world[1], p[2] + base_pos_world[2]]


def _robot_urdf_for_visual_model(
    runtime: RobotRuntimeProfile,
    visual_model: str,
    *,
    ft_sensor: str | None = None,
) -> tuple[str, bool]:
    """Resolve the sim URDF for ``robot_key`` at the requested visual fidelity.

    ``glb`` (default): GLB visuals + STL collision, movable gripper included.
    ``stl``: legacy all-STL visuals + collision (xArm6 only; kept for geometry
    alignment checks against the original demo).
    """
    model = str(visual_model).strip().lower()
    profile = runtime.model
    gripper = runtime.gripper
    if model == "stl":
        if profile.key != "xarm6_1305":
            raise ValueError(f"visual_model='stl' is only supported for xarm6_1305, got {profile.key!r}")
        return compose_robot_urdf(profile.key, "gripper_g2", visual="stl", ft_sensor=ft_sensor), False
    if model != "glb":
        raise ValueError("visual_model must be 'glb' or 'stl'")
    if gripper is None:
        from ufactory.robots.paths import robot_visual_glb_urdf

        return robot_visual_glb_urdf(profile.key, ft_sensor=ft_sensor), True
    if gripper.family == "lite6":
        return compose_robot_urdf(profile.key, "lite6_gripper", ft_sensor=ft_sensor), True
    if gripper.family == "g2":
        return compose_robot_urdf(profile.key, "gripper_g2", ft_sensor=ft_sensor), True
    if gripper.family == "bio_gripper_g2":
        return compose_robot_urdf(profile.key, "bio_gripper_g2", ft_sensor=ft_sensor), True
    if gripper.family in {"robotiq_2f_85", "robotiq_2f_140", "vacuum_gripper", "lite6_vacuum_gripper"}:
        return compose_robot_urdf(profile.key, gripper.family, ft_sensor=ft_sensor), True
    raise ValueError(f"{profile.key} has no supported gripper for the trajectory scene")


def gripper_dof_multipliers(gripper: GripperControlParams | None) -> tuple[float, ...]:
    """Return per-DOF sign multipliers aligned with ``gripper.all_joint_names``.

    In ``bio_gripper_g2``, ``bio_gripper_g2_left_finger_joint`` mimics the right
    finger with ``multiplier="-1"`` and joint limits ``[-0.0395, 0]``.
    """
    if gripper is None or not gripper.all_joint_names:
        return ()
    if gripper.family == "bio_gripper_g2":
        from ufactory.grippers.bio_g2 import LEFT_JOINT

        return tuple(-1.0 if name == LEFT_JOINT else 1.0 for name in gripper.all_joint_names)
    return tuple(1.0 for _ in gripper.all_joint_names)


def _resolve_ft_sensor_lift_m(robot_key: str, ft_sensor: str | None) -> float:
    if ft_sensor is None:
        return 0.0
    if not supports_ft_sensor(robot_key, ft_sensor):
        raise ValueError(f"Robot {robot_key} does not support F/T sensor {ft_sensor!r}")
    return float(get_ft_sensor(ft_sensor).tool_lift_m)


def _resolve_runtime_selections(
    robot_key: str | None,
    *,
    gripper: str | None = None,
    ft_sensor: str | None = None,
    runtime_config: Any | None = None,
) -> tuple[str, str | None, str | None]:
    """Resolve ``(robot_key, gripper, ft_sensor)`` consistently with an optional ``runtime_config``."""
    if runtime_config is None:
        return ("xarm6" if robot_key is None else robot_key, gripper, ft_sensor)

    cfg_robot_key = str(runtime_config.robot.key)
    if robot_key is not None:
        canonical = get_profile_key_for_robot_name(robot_key)
        if canonical != cfg_robot_key:
            raise ValueError(f"robot_key ({robot_key!r}) conflicts with runtime_config.robot.key ({cfg_robot_key!r})")
    resolved_robot_key = cfg_robot_key

    cfg_gripper = getattr(runtime_config, "gripper", None)
    cfg_gripper_name = str(cfg_gripper.adapter) if cfg_gripper is not None else "bare"
    if gripper in (None, "default"):
        resolved_gripper_name: str | None = cfg_gripper_name
    elif gripper == "bare":
        resolved_gripper_name = "bare"
    else:
        if cfg_gripper is not None:
            arg_cap = find_end_effector_capability(gripper)
            cfg_cap = find_end_effector_capability(cfg_gripper.adapter)
            if arg_cap is not None and cfg_cap is not None:
                if arg_cap is not cfg_cap:
                    raise ValueError(
                        f"gripper ({gripper!r}) conflicts with runtime_config.gripper ({cfg_gripper.adapter!r})"
                    )
            elif str(gripper) != str(cfg_gripper.adapter):
                raise ValueError(
                    f"gripper ({gripper!r}) conflicts with runtime_config.gripper ({cfg_gripper.adapter!r})"
                )
        resolved_gripper_name = gripper

    cfg_ft = getattr(runtime_config.robot, "ft_sensor", None)
    if ft_sensor is not None and cfg_ft is not None and str(ft_sensor) != str(cfg_ft):
        raise ValueError(f"ft_sensor ({ft_sensor!r}) conflicts with runtime_config.robot.ft_sensor ({cfg_ft!r})")
    resolved_ft_sensor = str(ft_sensor) if ft_sensor is not None else cfg_ft
    return resolved_robot_key, resolved_gripper_name, resolved_ft_sensor


def _robot_defaults(
    robot_key: str,
    *,
    gripper: str | None = None,
    ft_sensor: str | None = None,
    runtime_config: Any | None = None,
) -> dict:
    """Per-robot default scene geometry (object/place xy, TCP offset, key heights).

    When ``runtime_config`` is supplied, all task, arm, and gripper geometry
    values are read directly from it without reloading YAML defaults.
    """
    from ufactory.manipulation.tcp import ToolTcpSpec, resolve_tool_tcp_spec

    resolved_robot_key, resolved_gripper_name, resolved_ft_sensor = _resolve_runtime_selections(
        robot_key,
        gripper=gripper,
        ft_sensor=ft_sensor,
        runtime_config=runtime_config,
    )
    runtime = get_robot_runtime_profile(resolved_robot_key, gripper=resolved_gripper_name)
    is_bare = resolved_gripper_name == "bare" or (runtime_config is not None and runtime_config.gripper is None)
    if runtime_config is not None:
        config = runtime_config
    else:
        config = load_runtime_config(runtime.model.key, gripper=None if is_bare else resolved_gripper_name)
    cfg_ft_sensor = getattr(config.robot, "ft_sensor", None)
    sensor_lift_m = _resolve_ft_sensor_lift_m(runtime.model.key, resolved_ft_sensor)
    params = config.task.parameters
    object_spec = resolve_manipulation_object_spec(config)
    obj_pos_base = tuple(float(value) for value in params["fixed_object_position_m"])
    place_pos_base = tuple(float(value) for value in params["fixed_target_position_m"])
    default_ee = tuple(float(value) for value in params["default_ee_position_m"])
    is_lite6 = runtime.model.key == "lite6"

    if is_bare:
        tool_tcp = ToolTcpSpec(
            tcp_offset_mm_deg=(0.0, 0.0, sensor_lift_m * 1000.0, 0.0, 0.0, 0.0),
            grasp_table_clearance_m=0.010,
            grasp_height_extra_m=0.0,
        )
        grasp_gap_m = 0.0
        excluded_geometry_pairs: tuple[tuple[str, str], ...] = ()
    else:
        gripper_profile = config.gripper
        if gripper_profile is None:
            raise ValueError(f"{runtime.model.key} has no configured gripper geometry")
        tool_tcp = resolve_tool_tcp_spec(config)
        # resolve_tool_tcp_spec(config) already adds ft_sensor tool lift when
        # config.robot.ft_sensor is set; only add sensor_lift_m when ft_sensor
        # was supplied explicitly without being present in config.
        if cfg_ft_sensor is None and sensor_lift_m > 0.0:
            x_mm, y_mm, z_mm, r_deg, p_deg, yaw_deg = tool_tcp.tcp_offset_mm_deg
            tool_tcp = ToolTcpSpec(
                tcp_offset_mm_deg=(x_mm, y_mm, z_mm + sensor_lift_m * 1000.0, r_deg, p_deg, yaw_deg),
                tool_tip_link=tool_tcp.tool_tip_link,
                grasp_table_clearance_m=tool_tcp.grasp_table_clearance_m,
                grasp_height_extra_m=tool_tcp.grasp_height_extra_m,
            )
        grasp_gap_m = (
            0.0
            if not gripper_profile.has_actuated_joints
            else (LITE6_DEFAULT_GRIPPER_GRASP_GAP_M if is_lite6 else DEFAULT_GRIPPER_GRASP_GAP_M)
        )
        excluded_geometry_pairs = gripper_profile.excluded_geometry_pairs

    grasp_flange = tool_tcp.grasp_flange_xyz(obj_pos_base[:2])
    grasp_link6_z = float(grasp_flange[2])
    home_flange_xy = tuple(float(v) for v in tool_tcp.tcp_to_flange_xyz([obj_pos_base[0], obj_pos_base[1], 0.0])[:2])
    raised_z = max(default_ee[2], grasp_link6_z + 0.10) if resolved_ft_sensor is not None else default_ee[2]
    return {
        "base_pos": DEFAULT_ROBOT_BASE_POS,
        "obj_xy": obj_pos_base[:2],
        "place_xy": place_pos_base[:2],
        "home_xy": home_flange_xy,
        "obj_pos_base": obj_pos_base,
        "place_pos_base": place_pos_base,
        "obj_size": object_spec.size_m,
        "obj_mass_kg": object_spec.mass_kg,
        "lift_z": raised_z,
        "home_z": raised_z,
        "grasp_gap_m": grasp_gap_m,
        "grasp_link6_z": grasp_link6_z,
        "grasp_table_clearance_m": tool_tcp.grasp_table_clearance_m,
        "grasp_height_extra_m": tool_tcp.grasp_height_extra_m,
        "excluded_geometry_pairs": excluded_geometry_pairs,
        "default_qpos_rad": config.arm.default_qpos_rad,
        "tcp_offset_flange_m": tool_tcp.tcp_offset_flange_m,
        "tool_tcp": tool_tcp,
    }


@dataclass
class DryHeights:
    """Off-sim height/geometry estimate for the real-path dry-run/mirror flow.

    Mirrors the physically-derived constants :func:`build_scene` resolves at
    runtime (flange-to-TCP Z offset, key link6 heights) without needing a live
    Genesis scene. The real arm uses per-unit calibrated forward kinematics at
    deploy time, so these base-frame heights match the sim plan up to the
    per-arm kinematics offset.
    """

    finger_z_offset: float
    home_pos_base: list[float]
    obj_xy: tuple[float, float]
    place_xy: tuple[float, float]
    grasp_link6_z: float
    pre_grasp_link6_z: float
    lift_link6_z: float
    gripper: GripperControlParams | None


def dry_heights(
    robot_key: str | None = None,
    *,
    gripper: str | None = None,
    ft_sensor: str | None = None,
    runtime_config: Any | None = None,
) -> DryHeights:
    """Build a :class:`DryHeights` for ``robot_key`` or ``runtime_config`` without a Genesis scene."""
    resolved_robot_key, resolved_gripper_name, resolved_ft_sensor = _resolve_runtime_selections(
        robot_key,
        gripper=gripper,
        ft_sensor=ft_sensor,
        runtime_config=runtime_config,
    )
    runtime = get_robot_runtime_profile(resolved_robot_key, gripper=resolved_gripper_name)
    resolved_gripper = resolve_gripper_control_params(runtime.gripper, runtime_config)
    if resolved_gripper is None and resolved_gripper_name != "bare":
        raise ValueError(f"{runtime.model.key} has no supported gripper for the trajectory scene")
    defaults = _robot_defaults(
        runtime.model.key,
        gripper=resolved_gripper_name,
        ft_sensor=resolved_ft_sensor,
        runtime_config=runtime_config,
    )
    obj_xy = defaults["obj_xy"]
    home_xy = defaults["home_xy"]
    finger_z_offset = float(defaults["tcp_offset_flange_m"][2])
    grasp_link6_z = float(defaults["grasp_link6_z"])
    return DryHeights(
        finger_z_offset=finger_z_offset,
        home_pos_base=[home_xy[0], home_xy[1], defaults["home_z"]],
        obj_xy=tuple(obj_xy),
        place_xy=tuple(defaults["place_xy"]),
        grasp_link6_z=grasp_link6_z,
        pre_grasp_link6_z=grasp_link6_z + 0.10,
        lift_link6_z=defaults["lift_z"],
        gripper=resolved_gripper,
    )


def resolve_gripper_control_params(
    base: GripperControlParams | None,
    runtime_config: Any | None,
) -> GripperControlParams | None:
    """Apply configured YAML gripper parameter overrides onto ``base``."""
    if base is None or runtime_config is None:
        return base
    cfg_gripper = getattr(runtime_config, "gripper", None)
    if cfg_gripper is None:
        return base
    base_cap = find_end_effector_capability(base.family)
    cfg_cap = find_end_effector_capability(getattr(cfg_gripper, "adapter", None))
    if base_cap is not None and cfg_cap is not None:
        if base_cap is not cfg_cap:
            return base
    elif str(getattr(cfg_gripper, "adapter", "")) != base.family:
        return base
    tcp = tuple(float(v) for v in cfg_gripper.tcp_offset)
    return replace(
        base,
        open_pos=float(cfg_gripper.open_drive),
        close_pos=float(cfg_gripper.closed_drive),
        open_gap_m=float(cfg_gripper.open_gap_m),
        closed_gap_m=float(cfg_gripper.closed_gap_m),
        kp=float(cfg_gripper.kp),
        kv=float(cfg_gripper.kv),
        force_lower=float(cfg_gripper.force_lower_n),
        force_upper=float(cfg_gripper.force_upper_n),
        damping=float(cfg_gripper.damping),
        frictionloss=float(cfg_gripper.frictionloss),
        tcp_offset_mm_deg=(tcp[0], tcp[1], tcp[2], tcp[3], tcp[4], tcp[5]),
    )


def build_scene(
    *,
    robot_key: str | None = None,
    rate: float | None = None,
    show_viewer: bool | None = None,
    substeps: int | None = None,
    constraint_solver: str | None = None,
    solver_iterations: int | None = None,
    noslip_iterations: int | None = None,
    friction_cone: str | None = None,
    contact_resolution: str | None = None,
    constraint_timeconst: float | None = None,
    use_gjk_collision: bool | None = _UNSET,
    contact_sol_params: tuple[float, float, float, float, float, float, float] | None = None,
    base_pos: tuple[float, float, float] | None = None,
    visual_model: Literal["glb", "stl"] = "glb",
    kinematics_yaml: str | None = None,
    kinematics_suffix: str | None = None,
    kinematics_yaml_dir: str | None = None,
    obj_xy: tuple[float, float] | None = None,
    place_xy: tuple[float, float] | None = None,
    obj_pos_base: tuple[float, float, float] | None = None,
    place_pos_base: tuple[float, float, float] | None = None,
    obj_size: tuple[float, float, float] | None = None,
    obj_mass_kg: float | None = None,
    lift_z: float | None = None,
    home_z: float | None = None,
    calibrated_g2: bool = True,
    g2_settings: object | None = None,
    robotiq_settings: object | None = None,
    gripper: str | None = None,
    excluded_geometry_pairs: tuple[tuple[str, str], ...] | None = None,
    arm_controller: object | None = None,
    home_xy_base: tuple[float, float] | None = None,
    arm_servo_delay: bool = False,
    arm_servo_integral: bool = True,
    arm_feedforward: bool = False,
    dynamics_profile: str | None = None,
    servo_rate_hz: float | None = None,
    allow_approx_motion: bool | None = None,
    collision_sensitivity: int = 0,
    collision_rebound: bool = False,
    ft_sensor: str | None = None,
    runtime_config: Any | None = None,
) -> TrajSceneContext:
    """Build the single-env Genesis scene and configure PD gains + TCP/grasp heights.

    When ``runtime_config`` is provided, every unset parameter (robot, gripper,
    F/T sensor, simulation options, arm/gripper gains, task layout, TCP offset,
    grasp height, and collision exclusion pairs) is derived directly from it
    without reloading YAML defaults; explicit keyword arguments act as local
    overrides. Full base-frame object positions are preferred; legacy
    ``obj_xy``/``place_xy`` inputs remain supported and use half the configured
    object height as their table-resting z coordinate.
    """
    resolved_robot_key, resolved_gripper_name, resolved_ft_sensor = _resolve_runtime_selections(
        robot_key,
        gripper=gripper,
        ft_sensor=ft_sensor,
        runtime_config=runtime_config,
    )
    runtime = get_robot_runtime_profile(resolved_robot_key, gripper=resolved_gripper_name)
    if isinstance(collision_sensitivity, bool) or not isinstance(collision_sensitivity, int):
        raise ValueError("collision_sensitivity must be an integer in [0, 5]")
    if not (0 <= collision_sensitivity <= 5):
        raise ValueError(f"collision_sensitivity must lie in [0, 5], got {collision_sensitivity}")
    if not isinstance(collision_rebound, bool):
        raise TypeError("collision_rebound must be a bool")
    arm_profile_source: Any = runtime_config if runtime_config is not None else runtime
    resolved_dynamics_profile = dynamics_profile or (
        runtime_config.arm.dynamics_profile if runtime_config is not None else runtime.arm.dynamics_profile
    )
    profile = runtime.model
    resolved_gripper = runtime.gripper
    if resolved_gripper is None and resolved_gripper_name != "bare":
        raise ValueError(f"{profile.key} has no supported gripper for the trajectory scene")
    defaults = _robot_defaults(
        profile.key,
        gripper=resolved_gripper_name,
        ft_sensor=resolved_ft_sensor,
        runtime_config=runtime_config,
    )
    gripper_spec = resolve_gripper_control_params(resolved_gripper, runtime_config)
    gripper_family = gripper_spec.family if gripper_spec is not None else None

    cfg_sim = runtime_config.simulation if runtime_config is not None else None
    cfg_motion = runtime_config.motion if runtime_config is not None else None
    resolved_show_viewer = (
        bool(cfg_sim.show_viewer) if show_viewer is None and cfg_sim is not None else bool(show_viewer)
    )
    resolved_substeps = (
        int(cfg_sim.substeps) if substeps is None and cfg_sim is not None else int(2 if substeps is None else substeps)
    )
    resolved_constraint_solver = (
        str(cfg_sim.constraint_solver)
        if constraint_solver is None and cfg_sim is not None
        else str(DEFAULT_CONSTRAINT_SOLVER if constraint_solver is None else constraint_solver)
    )
    resolved_solver_iterations = (
        int(cfg_sim.solver_iterations)
        if solver_iterations is None and cfg_sim is not None
        else int(RIGID_SOLVER_ITERATIONS if solver_iterations is None else solver_iterations)
    )
    resolved_noslip_iterations = (
        int(cfg_sim.noslip_iterations)
        if noslip_iterations is None and cfg_sim is not None
        else int(RIGID_NOSLIP_ITERATIONS if noslip_iterations is None else noslip_iterations)
    )
    resolved_friction_cone = (
        str(cfg_sim.friction_cone)
        if friction_cone is None and cfg_sim is not None
        else str(DEFAULT_FRICTION_CONE if friction_cone is None else friction_cone)
    )
    resolved_contact_resolution = (
        str(cfg_sim.contact_resolution)
        if contact_resolution is None and cfg_sim is not None
        else str(DEFAULT_CONTACT_RESOLUTION if contact_resolution is None else contact_resolution)
    )
    resolved_constraint_timeconst = (
        float(cfg_sim.constraint_time_constant_s)
        if constraint_timeconst is None and cfg_sim is not None
        else float(RIGID_CONSTRAINT_TIMECONST if constraint_timeconst is None else constraint_timeconst)
    )
    resolved_use_gjk: bool | None = (
        cfg_sim.use_gjk_collision
        if use_gjk_collision is _UNSET and cfg_sim is not None
        else (True if use_gjk_collision is _UNSET else use_gjk_collision)
    )
    resolved_g2_settings = cfg_sim.g2 if g2_settings is None and cfg_sim is not None else g2_settings
    resolved_robotiq_settings = (
        cfg_sim.robotiq if robotiq_settings is None and cfg_sim is not None else robotiq_settings
    )
    resolved_rate = (
        float(cfg_sim.rate_hz)
        if rate is None and cfg_sim is not None
        else (
            resolve_firmware_control_rate_hz(has_ft_sensor=resolved_ft_sensor is not None)
            if rate is None
            else float(rate)
        )
    )
    resolved_servo_rate_hz = (
        float(cfg_motion.rate_hz)
        if servo_rate_hz is None and cfg_motion is not None
        else (None if servo_rate_hz is None else float(servo_rate_hz))
    )
    resolved_allow_approx_motion = (
        bool(cfg_motion.allow_approx_motion)
        if allow_approx_motion is None and cfg_motion is not None
        else bool(allow_approx_motion)
    )

    if not math.isfinite(resolved_rate) or resolved_rate <= 0.0:
        raise ValueError(f"rate must be finite and positive, got {resolved_rate}")
    dt = 1.0 / resolved_rate
    if gripper_family == "g2":
        validate_g2_contact_substeps(dt=dt, substeps=resolved_substeps)
    elif gripper_family in {"robotiq_2f_85", "robotiq_2f_140"}:
        validate_robotiq_contact_substeps(dt=dt, substeps=resolved_substeps, variant=gripper_family)

    raw_base = tuple(float(v) for v in (base_pos if base_pos is not None else defaults["base_pos"]))
    if len(raw_base) != 3 or not all(math.isfinite(value) for value in raw_base):
        raise ValueError("base_pos must contain three finite values")
    robot_base: tuple[float, float, float] = (raw_base[0], raw_base[1], raw_base[2])
    explicit_obj_size = obj_size is not None
    raw_obj_size = tuple(float(value) for value in (obj_size if obj_size is not None else defaults["obj_size"]))
    if len(raw_obj_size) != 3 or any(not math.isfinite(value) or value <= 0.0 for value in raw_obj_size):
        raise ValueError("obj_size must contain three positive finite values")
    resolved_obj_size: tuple[float, float, float] = (raw_obj_size[0], raw_obj_size[1], raw_obj_size[2])
    if obj_pos_base is not None and obj_xy is not None:
        raise ValueError("obj_pos_base and obj_xy are mutually exclusive")
    if place_pos_base is not None and place_xy is not None:
        raise ValueError("place_pos_base and place_xy are mutually exclusive")
    rest_center_z = resolved_obj_size[2] / 2.0
    if obj_pos_base is None:
        if obj_xy is not None:
            raw_obj_pos: tuple[float, ...] = (float(obj_xy[0]), float(obj_xy[1]), rest_center_z)
        elif explicit_obj_size:
            default_obj = defaults["obj_pos_base"]
            raw_obj_pos = (float(default_obj[0]), float(default_obj[1]), rest_center_z)
        else:
            default_obj = defaults["obj_pos_base"]
            raw_obj_pos = (float(default_obj[0]), float(default_obj[1]), float(default_obj[2]))
    else:
        raw_obj_pos = tuple(float(value) for value in obj_pos_base)
    if place_pos_base is None:
        if place_xy is not None:
            raw_place_pos: tuple[float, ...] = (float(place_xy[0]), float(place_xy[1]), rest_center_z)
        elif explicit_obj_size:
            default_place = defaults["place_pos_base"]
            raw_place_pos = (float(default_place[0]), float(default_place[1]), rest_center_z)
        else:
            default_place = defaults["place_pos_base"]
            raw_place_pos = (float(default_place[0]), float(default_place[1]), float(default_place[2]))
    else:
        raw_place_pos = tuple(float(value) for value in place_pos_base)
    if len(raw_obj_pos) != 3 or not all(math.isfinite(value) for value in raw_obj_pos):
        raise ValueError("obj_pos_base must contain three finite values")
    if len(raw_place_pos) != 3 or not all(math.isfinite(value) for value in raw_place_pos):
        raise ValueError("place_pos_base must contain three finite values")
    resolved_obj_pos: tuple[float, float, float] = (raw_obj_pos[0], raw_obj_pos[1], raw_obj_pos[2])
    resolved_place_pos: tuple[float, float, float] = (raw_place_pos[0], raw_place_pos[1], raw_place_pos[2])
    resolved_obj_mass_kg = float(defaults["obj_mass_kg"] if obj_mass_kg is None else obj_mass_kg)
    if not math.isfinite(resolved_obj_mass_kg) or resolved_obj_mass_kg <= 0.0:
        raise ValueError("obj_mass_kg must be finite and positive")
    resolved_obj_xy = resolved_obj_pos[:2]
    resolved_place_xy = resolved_place_pos[:2]
    if home_xy_base is not None:
        if len(home_xy_base) != 2 or not all(math.isfinite(float(value)) for value in home_xy_base):
            raise ValueError("home_xy_base must contain two finite values")
        resolved_home_xy = (float(home_xy_base[0]), float(home_xy_base[1]))
    else:
        flange_xy = defaults["tool_tcp"].tcp_to_flange_xyz([resolved_obj_xy[0], resolved_obj_xy[1], 0.0])[:2]
        resolved_home_xy = (float(flange_xy[0]), float(flange_xy[1]))
    resolved_lift_z = float(lift_z) if lift_z is not None else float(defaults["lift_z"])
    resolved_home_z = float(home_z) if home_z is not None else float(defaults["home_z"])

    GenesisRuntimeManager.active()
    robot_urdf_path, use_glb_visual = _robot_urdf_for_visual_model(runtime, visual_model, ft_sensor=resolved_ft_sensor)
    kinematics_yaml_path = None
    if kinematics_yaml is not None or kinematics_suffix is not None:
        robot_urdf_path, kinematics_yaml_path = prepare_robot_model_for_verification(
            None,
            kinematics_yaml,
            kinematics_suffix,
            kinematics_yaml_dir,
            default_base_urdf=robot_urdf_path,
            robot_name=profile.robot_name,
            joint_count=profile.dof,
        )
    is_robotiq = gripper_family in {"robotiq_2f_85", "robotiq_2f_140"}
    is_calibrated_g2 = calibrated_g2 and gripper_family == "g2"
    is_calibrated_robotiq = calibrated_g2 and is_robotiq
    has_finger_links = bool(gripper_spec is not None and gripper_spec.has_finger_links)
    has_actuated_joints = bool(gripper_spec is not None and gripper_spec.has_actuated_joints)
    substep_dt = dt / resolved_substeps
    resolved_constraint_timeconst = max(resolved_constraint_timeconst, 2.0 * substep_dt)
    camera_lookat = _base_to_world(robot_base, (0.30, 0.15, 0.10))
    camera_pos = (camera_lookat[0] + 0.90, camera_lookat[1] - 1.35, camera_lookat[2] + 0.60)
    import torch
    from genesis.utils.geom import xyz_to_quat

    from ufactory.simulation import (
        ArmCollisionMonitor,
        ArmCollisionMonitorConfig,
        JointServoDrive,
        add_contact_force_sensor,
        build_arm_torque_adapter,
        configure_g2_mimic_constraints,
        configure_robotiq_mimic_constraints,
        reset_arm_servo,
        step_arm_servo,
    )

    gs = _genesis()
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt, substeps=resolved_substeps),
        rigid_options=make_rigid_options(
            gs,
            constraint_solver=resolved_constraint_solver,
            friction_cone=resolved_friction_cone,
            contact_resolution=resolved_contact_resolution,
            enable_collision=True,
            enable_joint_limit=True,
            iterations=resolved_solver_iterations,
            noslip_iterations=resolved_noslip_iterations,
            constraint_timeconst=resolved_constraint_timeconst,
            use_gjk_collision=resolved_use_gjk,
        ),
        viewer_options=gs.options.ViewerOptions(
            refresh_rate=50,
            camera_pos=camera_pos,
            camera_lookat=tuple(camera_lookat),
            camera_fov=40,
        ),
        show_viewer=resolved_show_viewer,
    )

    scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))
    scene.add_entity(
        gs.morphs.Box(
            size=(0.5, 0.8, TABLE_HEIGHT),
            pos=(0.45, 0.0, TABLE_HEIGHT / 2),
            fixed=True,
        ),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ColorTexture(color=(0.6, 0.6, 0.6)),
        ),
    )

    robot_morph = gs.morphs.URDF(
        file=robot_urdf_path,
        pos=robot_base,
        fixed=True,
    )
    if use_glb_visual:
        with glb_pbr_surfaces():
            robot = scene.add_entity(robot_morph, surface=glb_view_surface())
    else:
        robot = scene.add_entity(robot_morph)

    obj_pos_world = _base_to_world(robot_base, resolved_obj_pos)
    place_pos_world = _base_to_world(robot_base, resolved_place_pos)
    obj = scene.add_entity(
        gs.morphs.Box(
            size=tuple(resolved_obj_size),
            pos=tuple(obj_pos_world),
            fixed=False,
        ),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ColorTexture(color=(0.9, 0.1, 0.1)),
        ),
    )
    target_marker = scene.add_entity(
        gs.morphs.Sphere(
            radius=0.02,
            pos=tuple(place_pos_world),
            fixed=True,
            collision=False,
        ),
        surface=gs.surfaces.Rough(
            diffuse_texture=gs.textures.ColorTexture(color=(0.0, 1.0, 0.0)),
        ),
    )

    apply_collision_geometry_filters(
        robot, defaults["excluded_geometry_pairs"] if excluded_geometry_pairs is None else excluded_geometry_pairs
    )
    left_finger = robot.get_link(gripper_spec.finger_link_names[0]) if has_finger_links and gripper_spec else None
    right_finger = robot.get_link(gripper_spec.finger_link_names[1]) if has_finger_links and gripper_spec else None
    left_contact_sensor = (
        add_contact_force_sensor(scene, left_finger, keep_entities=(obj,), gs_module=gs)
        if left_finger is not None
        else None
    )
    right_contact_sensor = (
        add_contact_force_sensor(scene, right_finger, keep_entities=(obj,), gs_module=gs)
        if right_finger is not None
        else None
    )
    scene.build(n_envs=1)

    ee_link_name = profile.ee_link
    ik_link = robot.get_link(ee_link_name)
    tool_tip_link = None
    if gripper_spec is not None and gripper_spec.tool_tip_link:
        try:
            tool_tip_link = robot.get_link(gripper_spec.tool_tip_link)
        except Exception:
            tool_tip_link = None

    if gripper_family == "g2":
        configure_g2_mimic_constraints(robot)
    elif is_robotiq and gripper_family is not None:
        configure_robotiq_mimic_constraints(robot, gripper_family)
    if contact_sol_params is not None:
        sol_targets = tuple(item for item in (obj, left_finger, right_finger) if item is not None)
        _set_contact_sol_params(sol_targets, contact_sol_params)

    # Configured painted-wood cube + silicone fingertip pads (μ=1.2).
    # Stiffness: leave default rigid contact sol_params. Set before any stepping.
    obj.set_friction(float(OBJ_FRICTION))
    if left_finger is not None and right_finger is not None:
        left_finger.set_friction(float(FINGER_FRICTION))
        right_finger.set_friction(float(FINGER_FRICTION))
    if hasattr(obj, "set_links_mass"):
        obj.set_links_mass(torch.tensor([resolved_obj_mass_kg], device=gs.device, dtype=gs.tc_float))
    else:
        obj.set_links_inertial_mass(torch.tensor([resolved_obj_mass_kg], device=gs.device, dtype=gs.tc_float))

    jnames = joint_names(profile)
    arm_dof_idx = [robot.get_joint(n).dofs_idx_local[0] for n in jnames]
    if has_actuated_joints and gripper_spec is not None and gripper_spec.drive_joint is not None:
        gripper_dof_idx = [robot.get_joint(gripper_spec.drive_joint).dofs_idx_local[0]]
        all_gripper_dof_idx = [robot.get_joint(n).dofs_idx_local[0] for n in gripper_spec.all_joint_names]
    else:
        gripper_dof_idx = []
        all_gripper_dof_idx = []

    JointServoDrive.configure_entity(
        robot,
        arm_dof_idx,
        runtime_profile=arm_profile_source,
        dynamics_profile=resolved_dynamics_profile,
    )
    if has_actuated_joints and gripper_spec is not None:
        robot.set_dofs_kp(
            torch.tensor([gripper_spec.kp], device=gs.device, dtype=gs.tc_float),
            gripper_dof_idx,
        )
        robot.set_dofs_kv(
            torch.tensor([gripper_spec.kv], device=gs.device, dtype=gs.tc_float),
            gripper_dof_idx,
        )
        robot.set_dofs_force_range(
            torch.tensor([gripper_spec.force_lower], device=gs.device, dtype=gs.tc_float),
            torch.tensor([gripper_spec.force_upper], device=gs.device, dtype=gs.tc_float),
            gripper_dof_idx,
        )
        n_grip = len(all_gripper_dof_idx)
        robot.set_dofs_damping(
            torch.full((n_grip,), gripper_spec.damping, device=gs.device, dtype=gs.tc_float),
            all_gripper_dof_idx,
        )
        robot.set_dofs_frictionloss(
            torch.full((n_grip,), gripper_spec.frictionloss, device=gs.device, dtype=gs.tc_float),
            all_gripper_dof_idx,
        )
        if is_calibrated_g2:
            from ufactory.simulation.g2_adapter import configure_g2_drive

            configure_g2_drive(
                robot,
                kp=gripper_spec.kp,
                kv=gripper_spec.kv,
                damping=gripper_spec.damping,
                frictionloss=gripper_spec.frictionloss,
            )
        elif is_calibrated_robotiq:
            from ufactory.simulation.robotiq_adapter import configure_robotiq_drive

            configure_robotiq_drive(
                robot,
                gripper_spec.family,
                kp=gripper_spec.kp,
                kv=gripper_spec.kv,
                damping=gripper_spec.damping,
                frictionloss=gripper_spec.frictionloss,
            )
        elif gripper_spec.family == "lite6":
            from ufactory.grippers.lite6 import configure_lite6_gripper_drive

            configure_lite6_gripper_drive(
                robot,
                gripper_dof_idx,
                all_gripper_dof_idx,
                kp=gripper_spec.kp,
                kv=gripper_spec.kv,
                force_lower_n=gripper_spec.force_lower,
                force_upper_n=gripper_spec.force_upper,
                damping=gripper_spec.damping,
                frictionloss=gripper_spec.frictionloss,
            )

    dq = xyz_to_quat(
        torch.tensor([GRIPPER_DOWN_RPY_RAD], device=gs.device, dtype=gs.tc_float),
        rpy=True,
        degrees=False,
    )
    home_pos_base = [resolved_home_xy[0], resolved_home_xy[1], resolved_home_z]
    home_pos = _base_to_world(robot_base, home_pos_base)
    home_link6_pos = torch.tensor([home_pos], device=gs.device, dtype=gs.tc_float)
    home_controller = arm_controller
    if home_controller is None and profile.dof == 5:
        from ufactory.control import ArmController

        home_controller = ArmController.from_robot(
            profile.key,
            urdf_path=robot_urdf_path,
            dynamics_profile=resolved_dynamics_profile,
            has_ft_sensor=resolved_ft_sensor is not None,
            allow_approx_motion=resolved_allow_approx_motion,
            **({"servo_rate_hz": resolved_servo_rate_hz} if resolved_servo_rate_hz is not None else {}),
        )
    home_qpos_result = solve_home_ik(
        robot,
        ik_link,
        home_link6_pos,
        dq,
        arm_dof_idx=arm_dof_idx,
        arm_controller=home_controller,
        target_pos_base=home_pos_base,
        default_qpos_rad=(
            runtime_config.arm.default_qpos_rad if runtime_config is not None else defaults["default_qpos_rad"]
        ),
    )
    init_qpos = torch.zeros(1, robot.n_dofs, device=gs.device, dtype=gs.tc_float)
    for i, idx in enumerate(arm_dof_idx):
        init_qpos[:, idx] = home_qpos_result[0, arm_dof_idx[i]]
    multipliers = gripper_dof_multipliers(gripper_spec)
    if has_actuated_joints and gripper_spec is not None:
        for i, idx in enumerate(all_gripper_dof_idx):
            if is_calibrated_g2:
                from ufactory.simulation.g2_model import G2Model

                init_qpos[:, idx] = G2Model.load().linkage.drive_for_gap_m(gripper_spec.open_gap_m)
            elif is_calibrated_robotiq:
                from ufactory.simulation.robotiq_model import RobotiqModel

                init_qpos[:, idx] = RobotiqModel.load(gripper_spec.family).linkage.drive_for_gap_m(
                    gripper_spec.open_gap_m
                )
            else:
                init_qpos[:, idx] = gripper_spec.open_pos * multipliers[i]
    robot.set_qpos(init_qpos)
    scene.step()

    link6_pos = ik_link.get_pos()[0]
    tcp_offset_flange_m = tuple(float(v) for v in defaults["tcp_offset_flange_m"])
    if left_finger is not None and right_finger is not None:
        lf_pos = left_finger.get_pos()[0]
        rf_pos = right_finger.get_pos()[0]
        fc_pos = (lf_pos + rf_pos) / 2
        finger_z_offset = (link6_pos[2] - fc_pos[2]).item()
        # Finger-span across the open gap: fingers separate mainly along y when
        # the gripper points down, so use the larger of |dy|/|dx| as the span.
        finger_y_gap = max(abs(lf_pos[1] - rf_pos[1]).item(), abs(lf_pos[0] - rf_pos[0]).item())
    elif tool_tip_link is not None:
        tip_pos = tool_tip_link.get_pos()[0]
        finger_z_offset = (link6_pos[2] - tip_pos[2]).item()
        finger_y_gap = 0.0
    else:
        finger_z_offset = float(tcp_offset_flange_m[2])
        finger_y_gap = 0.0

    grasp_link6_z = float(defaults["grasp_link6_z"])
    pre_grasp_link6_z = grasp_link6_z + 0.10
    lift_link6_z = resolved_lift_z
    home_qpos_np = init_qpos[0].detach().cpu().numpy().astype(np.float64).copy()
    servo_controller = arm_controller if arm_controller is not None else home_controller
    if servo_controller is None and robot_urdf_path:
        from ufactory.control import ArmController

        servo_controller = ArmController.from_robot(
            profile.key,
            urdf_path=robot_urdf_path,
            check_torque_limits=False,
            dynamics_profile=resolved_dynamics_profile,
            has_ft_sensor=resolved_ft_sensor is not None,
            allow_approx_motion=resolved_allow_approx_motion,
            **({"servo_rate_hz": resolved_servo_rate_hz} if resolved_servo_rate_hz is not None else {}),
        )
    arm_collision_monitor: ArmCollisionMonitor | None = None
    if collision_sensitivity > 0:
        if servo_controller is None:
            raise RuntimeError("collision_sensitivity > 0 requires a configured ArmController")
        arm_collision_monitor = ArmCollisionMonitor(
            robot,
            arm_dof_idx,
            servo_controller,
            ArmCollisionMonitorConfig(
                sensitivity=int(collision_sensitivity),
                rebound_enabled=bool(collision_rebound),
            ),
        )
    arm_torque_adapter = build_arm_torque_adapter(robot, arm_dof_idx, servo_controller)
    arm_servo = JointServoDrive.from_runtime_profile(
        arm_profile_source,
        enable_delay=bool(arm_servo_delay),
        enable_integral=bool(arm_servo_integral),
        num_envs=1,
        device=gs.device,
        dtype=gs.tc_float,
    )
    reset_arm_servo(arm_servo, home_qpos_np[arm_dof_idx], arm_controller=servo_controller)

    ctx = TrajSceneContext(
        scene=scene,
        robot=robot,
        obj=obj,
        target_marker=target_marker,
        ik_link=ik_link,
        left_finger=left_finger,
        right_finger=right_finger,
        arm_dof_idx=arm_dof_idx,
        gripper_dof_idx=gripper_dof_idx,
        all_gripper_dof_idx=all_gripper_dof_idx,
        down_quat=dq,
        home_qpos=home_qpos_np,
        base_pos_world=robot_base,
        visual_model=str(visual_model).strip().lower(),
        robot_urdf_path=robot_urdf_path,
        kinematics_yaml_path=kinematics_yaml_path,
        kinematics_suffix=kinematics_suffix,
        finger_z_offset=finger_z_offset,
        finger_y_gap=finger_y_gap,
        grasp_link6_z=grasp_link6_z,
        pre_grasp_link6_z=pre_grasp_link6_z,
        lift_link6_z=lift_link6_z,
        robot_key=profile.key,
        gripper=gripper_spec,
        home_pos_base=home_pos_base,
        table_height=TABLE_HEIGHT,
        obj_xy=resolved_obj_xy,
        place_xy=resolved_place_xy,
        obj_size=resolved_obj_size,
        obj_mass_kg=resolved_obj_mass_kg,
        obj_pos_base=resolved_obj_pos,
        place_pos_base=resolved_place_pos,
        gripper_binary_commands=gripper_family == "lite6",
        g2_settings=resolved_g2_settings,
        robotiq_settings=resolved_robotiq_settings,
        simulation_parameters={
            "rate_hz": resolved_rate,
            "sim_rate_hz": resolved_rate,
            "substeps": resolved_substeps,
            "constraint_time_constant_s": resolved_constraint_timeconst,
            "constraint_solver": resolved_constraint_solver,
            "solver_iterations": resolved_solver_iterations,
            "noslip_iterations": resolved_noslip_iterations,
            "friction_cone": resolved_friction_cone,
            "contact_resolution": resolved_contact_resolution,
            "use_gjk_collision": resolved_use_gjk,
        },
        sim_rate_hz=resolved_rate,
        arm_controller=servo_controller,
        arm_servo=arm_servo,
        arm_feedforward=bool(arm_feedforward),
        arm_collision_monitor=arm_collision_monitor,
        arm_torque_adapter=arm_torque_adapter,
        gripper_dof_multipliers=multipliers,
        tool_tip_link=tool_tip_link,
        tcp_offset_flange_m=(tcp_offset_flange_m[0], tcp_offset_flange_m[1], tcp_offset_flange_m[2]),
        left_contact_sensor=left_contact_sensor,
        right_contact_sensor=right_contact_sensor,
    )
    zero_qd = np.zeros(len(arm_dof_idx), dtype=np.float64)
    if is_calibrated_g2 or is_calibrated_robotiq:
        robot.set_qpos(init_qpos, zero_velocity=True)
        step_arm_servo(
            robot,
            arm_dof_idx,
            init_qpos[:, arm_dof_idx],
            dt_s=dt,
            arm_servo=arm_servo,
            target_qd=zero_qd,
            arm_controller=servo_controller,
            enable_feedforward=bool(arm_feedforward),
        )
        obj.set_pos(init_qpos.new_tensor([obj_pos_world]), zero_velocity=True)
        if is_calibrated_g2:
            from ufactory.simulation.g2_adapter import G2GenesisController

            adapter: object = G2GenesisController(
                robot,
                left_finger,
                right_finger,
                axis_link=ik_link,
                kp=gripper_spec.kp,
                kv=gripper_spec.kv,
            )
            ctx.g2_controller = adapter
        else:
            from ufactory.simulation.robotiq_adapter import RobotiqGenesisController

            adapter = RobotiqGenesisController(
                robot,
                left_finger,
                right_finger,
                variant=gripper_spec.family,
                axis_link=ik_link,
                kp=gripper_spec.kp,
                kv=gripper_spec.kv,
            )
            ctx.robotiq_controller = adapter
        ctx.sim_gripper = adapter
    elif gripper_family == "lite6" and has_actuated_joints and gripper_spec is not None:
        from ufactory.simulation.pneumatic_gripper import Lite6PneumaticSimGripper

        ctx.sim_gripper = Lite6PneumaticSimGripper(
            robot,
            gripper_dof_idx,
            all_gripper_dof_idx,
            left_finger=left_finger,
            right_finger=right_finger,
            obj=obj,
            left_contact_sensor=left_contact_sensor,
            right_contact_sensor=right_contact_sensor,
            open_pos=gripper_spec.open_pos,
            close_pos=gripper_spec.close_pos,
            open_gap_m=gripper_spec.open_gap_m,
            closed_gap_m=gripper_spec.closed_gap_m,
            open_dof_idx=list(all_gripper_dof_idx),
        )
    elif gripper_family in {"vacuum_gripper", "lite6_vacuum_gripper"}:
        from ufactory.simulation.pneumatic_gripper import VacuumSuctionSimGripper

        ctx.sim_gripper = VacuumSuctionSimGripper(
            robot,
            tool_tip_link or ik_link,
            obj=obj,
            variant=gripper_family,
        )
    return ctx


def drive_for_gap_m(gap_m: float, gripper: GripperControlParams | None) -> float:
    """Convert pad gap (m) using G2/Robotiq geometry or linear prismatic travel."""
    if gripper is None or not getattr(gripper, "has_actuated_joints", bool(getattr(gripper, "all_joint_names", ()))):
        return 0.0
    if gripper.family == "g2":
        from ufactory.grippers.g2 import gripper_g2_gap_m_to_sim_drive

        return gripper_g2_gap_m_to_sim_drive(gap_m)
    if gripper.family == "bio_gripper_g2":
        from ufactory.grippers.bio_g2 import bio_gripper_g2_gap_m_to_sim_drive

        return bio_gripper_g2_gap_m_to_sim_drive(gap_m)
    if gripper.family in {"robotiq_2f_85", "robotiq_2f_140"}:
        from ufactory.grippers.robotiq import robotiq_gap_m_to_sim_drive

        return robotiq_gap_m_to_sim_drive(gripper.family, gap_m)
    closed_gap = float(getattr(gripper, "closed_gap_m", 0.0))
    open_gap = float(gripper.open_gap_m)
    span = open_gap - closed_gap
    if span <= 0.0:
        return float(gripper.close_pos)
    open_fraction = max(0.0, min(1.0, (float(gap_m) - closed_gap) / span))
    return gripper.close_pos + open_fraction * (gripper.open_pos - gripper.close_pos)


def _set_contact_sol_params(entities_or_links, sol_params) -> None:
    """Apply contact solver parameters to selected entities or links."""
    sol = np.asarray(sol_params, dtype=np.float64)
    for item in entities_or_links:
        links = getattr(item, "links", None)
        if links is None:
            links = (item,)
        for link in links:
            for geom in link.geoms:
                geom.set_sol_params(sol)

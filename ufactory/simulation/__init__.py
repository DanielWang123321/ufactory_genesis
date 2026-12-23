"""Genesis runtime lifecycle and scene factories."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.simulation.bio_g2_model import (
    BIO_G2_PHYSICS_PROFILE,
    BioGripperG2Model,
    bio_g2_physics_summary,
)
from ufactory.simulation.compat import (
    forward_kinematics,
    require_batched_motion_planner,
)
from ufactory.simulation.g2_model import (
    G2_MAX_RIGID_SUBSTEP_DT_S,
    G2Model,
    g2_physics_summary,
    validate_g2_contact_substeps,
)
from ufactory.simulation.physics import (
    DEFAULT_CONSTRAINT_SOLVER,
    DEFAULT_CONSTRAINT_TIMECONST,
    DEFAULT_CONTACT_RESOLUTION,
    DEFAULT_FRICTION_CONE,
    DEFAULT_NOSLIP_ITERATIONS,
    DEFAULT_SOLVER_ITERATIONS,
    make_rigid_options,
    make_rigid_vis_options,
    validate_rigid_physics,
)
from ufactory.simulation.robotiq_model import (
    ROBOTIQ_MAX_RIGID_SUBSTEP_DT_S,
    ROBOTIQ_RATE_HZ,
    RobotiqModel,
    robotiq_physics_summary,
    validate_robotiq_contact_substeps,
)
from ufactory.simulation.runtime import (
    BACKEND_INIT_HINT,
    SIMULATION_CACHE_ENV_VARS,
    GenesisRuntimeError,
    GenesisRuntimeManager,
    configure_cache_environment,
    default_simulation_cache_root,
    genesis_backend_constant,
    override_simulation_backend,
)

# Torch-dependent exports are loaded on first access so that importing this
# package (e.g. for ``physics`` or ``runtime``) works without the ``sim`` extra.
_LAZY_EXPORTS = {
    "BinaryGripperCommand": "ufactory.simulation.gripper_protocol",
    "ContinuousGripperCommand": "ufactory.simulation.gripper_protocol",
    "GripperActuationKind": "ufactory.simulation.gripper_protocol",
    "GripperSetpointCommand": "ufactory.simulation.gripper_protocol",
    "GripperSimCapabilities": "ufactory.simulation.gripper_protocol",
    "GripperSimCommand": "ufactory.simulation.gripper_protocol",
    "GripperSimSample": "ufactory.simulation.gripper_protocol",
    "SimGripperProtocol": "ufactory.simulation.gripper_protocol",
    "SuctionCommand": "ufactory.simulation.gripper_protocol",
    "sim_capabilities_for": "ufactory.simulation.gripper_protocol",
    "BioG2ControlOutput": "ufactory.simulation.bio_g2_controller",
    "BioGripperG2Controller": "ufactory.simulation.bio_g2_controller",
    "BioG2GenesisAdapter": "ufactory.simulation.bio_g2_adapter",
    "BioG2GenesisController": "ufactory.simulation.bio_g2_adapter",
    "BIO_G2_CONTACT_SOL_PARAMS": "ufactory.simulation.bio_g2_adapter",
    "BIO_G2_MIMIC_SOL_PARAMS": "ufactory.simulation.bio_g2_adapter",
    "ArmCollisionMonitor": "ufactory.simulation.collision_monitor",
    "ArmCollisionMonitorConfig": "ufactory.simulation.collision_monitor",
    "ArmJointTorqueAdapter": "ufactory.simulation.joint_torque",
    "ArmJointTorqueConfig": "ufactory.simulation.joint_torque",
    "build_arm_torque_adapter": "ufactory.simulation.joint_torque",
    "CollisionMonitorError": "ufactory.simulation.collision_monitor",
    "JointTorqueReading": "ufactory.simulation.joint_torque",
    "JointTorqueRegime": "ufactory.simulation.joint_torque",
    "compute_sim_friction_model_nm": "ufactory.simulation.joint_torque",
    "compute_sim_net_joint_torque_nm": "ufactory.simulation.joint_torque",
    "compute_sim_net_joint_torque_torch": "ufactory.simulation.joint_torque",
    "configure_bio_g2_drive": "ufactory.simulation.bio_g2_adapter",
    "configure_bio_g2_mimic_constraints": "ufactory.simulation.bio_g2_adapter",
    "ControlOutput": "ufactory.simulation.g2_controller",
    "G2Controller": "ufactory.simulation.g2_controller",
    "G2_MIMIC_CONSTRAINT_SOL_PARAMS": "ufactory.simulation.g2_adapter",
    "G2_MIMIC_EQUALITY_NAMES": "ufactory.simulation.g2_adapter",
    "JOINT_SERVO_LAG_PRESETS": "ufactory.simulation.joint_servo",
    "JointServoConfig": "ufactory.simulation.joint_servo",
    "JointServoDrive": "ufactory.simulation.joint_servo",
    "JointServoLagSpec": "ufactory.simulation.joint_servo",
    "JointServoOutput": "ufactory.simulation.joint_servo",
    "Lite6PneumaticSimGripper": "ufactory.simulation.pneumatic_gripper",
    "VacuumSuctionSimGripper": "ufactory.simulation.pneumatic_gripper",
    "reset_arm_servo": "ufactory.simulation.joint_servo",
    "step_arm_servo": "ufactory.simulation.joint_servo",
    "step_batched_arm_firmware_subticks": "ufactory.simulation.firmware_stepper",
    "step_single_arm_firmware_subticks": "ufactory.simulation.firmware_stepper",
    "configure_g2_mimic_constraints": "ufactory.simulation.g2_adapter",
    "add_contact_force_sensor": "ufactory.simulation.contact_sensors",
    "add_contact_sensor": "ufactory.simulation.contact_sensors",
    "contact_sensor_filter_link_ids": "ufactory.simulation.contact_sensors",
    "plan_entity_path": "ufactory.simulation.motion_planner",
    "reset_scene_sensors": "ufactory.simulation.contact_sensors",
    "robot_base_link": "ufactory.simulation.contact_sensors",
    "WristCameraMount": "ufactory.simulation.cameras",
    "apply_stereo_depth_model": "ufactory.simulation.cameras",
    "attach_wrist_camera": "ufactory.simulation.cameras",
    "bind_wrist_camera": "ufactory.simulation.cameras",
    "create_wrist_depth_sensor_options": "ufactory.simulation.cameras",
    "create_wrist_rasterizer_sensor_options": "ufactory.simulation.cameras",
    "read_wrist_depth_m": "ufactory.simulation.cameras",
    "resolve_wrist_camera_mount": "ufactory.simulation.cameras",
    "sync_wrist_camera": "ufactory.simulation.cameras",
    "ROBOTIQ_MIMIC_CONSTRAINT_SOL_PARAMS": "ufactory.simulation.robotiq_adapter",
    "RobotiqContactCollisionBackend": "ufactory.simulation.linkage_collision",
    "RobotiqController": "ufactory.simulation.robotiq_controller",
    "RobotiqGenesisController": "ufactory.simulation.robotiq_adapter",
    "apply_robotiq_batch_control": "ufactory.simulation.robotiq_adapter",
    "configure_robotiq_drive": "ufactory.simulation.robotiq_adapter",
    "configure_robotiq_mimic_constraints": "ufactory.simulation.robotiq_adapter",
    "robotiq_mimic_equality_names": "ufactory.simulation.robotiq_adapter",
}

if TYPE_CHECKING:
    from ufactory.simulation.bio_g2_adapter import (
        BIO_G2_CONTACT_SOL_PARAMS,
        BIO_G2_MIMIC_SOL_PARAMS,
        BioG2GenesisAdapter,
        BioG2GenesisController,
        configure_bio_g2_drive,
        configure_bio_g2_mimic_constraints,
    )
    from ufactory.simulation.cameras import (
        WristCameraMount,
        apply_stereo_depth_model,
        attach_wrist_camera,
        bind_wrist_camera,
        create_wrist_depth_sensor_options,
        create_wrist_rasterizer_sensor_options,
        read_wrist_depth_m,
        resolve_wrist_camera_mount,
        sync_wrist_camera,
    )
    from ufactory.simulation.collision_monitor import (
        ArmCollisionMonitor,
        ArmCollisionMonitorConfig,
        CollisionMonitorError,
    )
    from ufactory.simulation.contact_sensors import (
        add_contact_force_sensor,
        add_contact_sensor,
        contact_sensor_filter_link_ids,
        reset_scene_sensors,
        robot_base_link,
    )
    from ufactory.simulation.firmware_stepper import (
        step_batched_arm_firmware_subticks,
        step_single_arm_firmware_subticks,
    )
    from ufactory.simulation.g2_adapter import (
        G2_MIMIC_CONSTRAINT_SOL_PARAMS,
        G2_MIMIC_EQUALITY_NAMES,
        configure_g2_mimic_constraints,
    )
    from ufactory.simulation.g2_controller import ControlOutput, G2Controller
    from ufactory.simulation.gripper_protocol import (
        BinaryGripperCommand,
        ContinuousGripperCommand,
        GripperActuationKind,
        GripperSetpointCommand,
        GripperSimCapabilities,
        GripperSimCommand,
        GripperSimSample,
        SimGripperProtocol,
        SuctionCommand,
        sim_capabilities_for,
    )
    from ufactory.simulation.joint_servo import (
        JOINT_SERVO_LAG_PRESETS,
        JointServoConfig,
        JointServoDrive,
        JointServoLagSpec,
        JointServoOutput,
        reset_arm_servo,
        step_arm_servo,
    )
    from ufactory.simulation.joint_torque import (
        ArmJointTorqueAdapter,
        ArmJointTorqueConfig,
        JointTorqueReading,
        JointTorqueRegime,
        build_arm_torque_adapter,
        compute_sim_friction_model_nm,
        compute_sim_net_joint_torque_nm,
        compute_sim_net_joint_torque_torch,
    )
    from ufactory.simulation.linkage_collision import RobotiqContactCollisionBackend
    from ufactory.simulation.motion_planner import plan_entity_path
    from ufactory.simulation.pneumatic_gripper import Lite6PneumaticSimGripper, VacuumSuctionSimGripper
    from ufactory.simulation.robotiq_adapter import (
        ROBOTIQ_MIMIC_CONSTRAINT_SOL_PARAMS,
        RobotiqGenesisController,
        apply_robotiq_batch_control,
        configure_robotiq_drive,
        configure_robotiq_mimic_constraints,
        robotiq_mimic_equality_names,
    )
    from ufactory.simulation.robotiq_controller import RobotiqController


def __getattr__(name: str) -> Any:
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = [
    "BinaryGripperCommand",
    "ContinuousGripperCommand",
    "GripperActuationKind",
    "GripperSetpointCommand",
    "GripperSimCapabilities",
    "GripperSimCommand",
    "GripperSimSample",
    "SimGripperProtocol",
    "SuctionCommand",
    "sim_capabilities_for",
    "BACKEND_INIT_HINT",
    "SIMULATION_CACHE_ENV_VARS",
    "ArmCollisionMonitor",
    "ArmCollisionMonitorConfig",
    "ArmJointTorqueAdapter",
    "ArmJointTorqueConfig",
    "build_arm_torque_adapter",
    "BIO_G2_CONTACT_SOL_PARAMS",
    "BIO_G2_MIMIC_SOL_PARAMS",
    "BIO_G2_PHYSICS_PROFILE",
    "BioG2ControlOutput",
    "BioG2GenesisAdapter",
    "BioG2GenesisController",
    "BioGripperG2Controller",
    "BioGripperG2Model",
    "CollisionMonitorError",
    "DEFAULT_CONSTRAINT_SOLVER",
    "DEFAULT_CONSTRAINT_TIMECONST",
    "DEFAULT_CONTACT_RESOLUTION",
    "DEFAULT_FRICTION_CONE",
    "DEFAULT_NOSLIP_ITERATIONS",
    "DEFAULT_SOLVER_ITERATIONS",
    "G2_MAX_RIGID_SUBSTEP_DT_S",
    "G2_MIMIC_CONSTRAINT_SOL_PARAMS",
    "G2_MIMIC_EQUALITY_NAMES",
    "G2_PHYSICS_PROFILE",
    "G2Model",
    "G2Controller",
    "ControlOutput",
    "JOINT_SERVO_LAG_PRESETS",
    "JointServoConfig",
    "JointServoDrive",
    "JointServoLagSpec",
    "JointServoOutput",
    "JointTorqueReading",
    "JointTorqueRegime",
    "compute_sim_friction_model_nm",
    "compute_sim_net_joint_torque_nm",
    "compute_sim_net_joint_torque_torch",
    "Lite6PneumaticSimGripper",
    "VacuumSuctionSimGripper",
    "WristCameraMount",
    "apply_stereo_depth_model",
    "attach_wrist_camera",
    "bind_wrist_camera",
    "create_wrist_depth_sensor_options",
    "create_wrist_rasterizer_sensor_options",
    "read_wrist_depth_m",
    "resolve_wrist_camera_mount",
    "sync_wrist_camera",
    "reset_arm_servo",
    "step_arm_servo",
    "step_batched_arm_firmware_subticks",
    "step_single_arm_firmware_subticks",
    "GenesisRuntimeError",
    "GenesisRuntimeManager",
    "add_contact_force_sensor",
    "add_contact_sensor",
    "contact_sensor_filter_link_ids",
    "bio_g2_physics_summary",
    "configure_bio_g2_drive",
    "configure_bio_g2_mimic_constraints",
    "configure_cache_environment",
    "configure_g2_mimic_constraints",
    "default_simulation_cache_root",
    "g2_physics_summary",
    "forward_kinematics",
    "genesis_backend_constant",
    "make_rigid_options",
    "make_rigid_vis_options",
    "override_simulation_backend",
    "plan_entity_path",
    "require_batched_motion_planner",
    "reset_scene_sensors",
    "robot_base_link",
    "ROBOTIQ_MAX_RIGID_SUBSTEP_DT_S",
    "ROBOTIQ_MIMIC_CONSTRAINT_SOL_PARAMS",
    "ROBOTIQ_RATE_HZ",
    "RobotiqContactCollisionBackend",
    "RobotiqController",
    "RobotiqGenesisController",
    "RobotiqModel",
    "apply_robotiq_batch_control",
    "configure_robotiq_drive",
    "configure_robotiq_mimic_constraints",
    "robotiq_mimic_equality_names",
    "robotiq_physics_summary",
    "validate_robotiq_contact_substeps",
    "validate_g2_contact_substeps",
    "validate_rigid_physics",
]

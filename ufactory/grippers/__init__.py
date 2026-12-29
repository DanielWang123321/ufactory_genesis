"""Gripper control and command-space conversion helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ufactory.grippers.adapters import (
    BioG2Adapter,
    ConfiguredGripperAdapter,
    G2Adapter,
    GripperAdapter,
    GripperCapabilities,
    Lite6Adapter,
    Robotiq2F85Adapter,
    Robotiq2F140Adapter,
    RobotiqAdapter,
    VacuumProfileAdapter,
    create_gripper_adapter,
)
from ufactory.grippers.bio_g2 import (
    BIO_G2_BLOCKED_MODES,
    BIO_G2_CONTROLLER_VALIDATED,
    BIO_G2_JOINT_NAMES,
    BIO_GRIPPER_G2_JOINT_VELOCITY_M_S,
    BIO_GRIPPER_G2_TCP_IN_FLANGE_M,
    BioGripperG2,
    bio_g2_controller_mode_error,
    bio_gripper_g2_defaults,
    bio_gripper_g2_gap_m_to_sdk_pos_mm,
    bio_gripper_g2_gap_m_to_sim_drive,
    bio_gripper_g2_sim_drive_to_gap_m,
    clamp_bio_gripper_g2_gap_m,
)
from ufactory.grippers.g2 import (
    G2_GAP_QUANTIZATION_MM,
    G2_JOINT_NAMES,
    G2_STAGE_A_MEASURED_CYCLE_S,
    G2_STATUS_CAUGHT,
    G2_STATUS_MASK,
    G2_STATUS_MOVING,
    G2_STATUS_STOPPED,
    clamp_gripper_g2_gap_m,
    decode_g2_status,
    g2_gripper_defaults,
    g2_linkage_geometry,
    gripper_g2_gap_m_to_sdk_pos_mm,
    gripper_g2_gap_m_to_sim_drive,
    gripper_g2_sim_drive_to_gap_m,
    is_g2_object_caught,
    quantize_g2_gap_mm,
)
from ufactory.grippers.lite6 import lite6_gripper_defaults
from ufactory.grippers.robotiq import (
    ROBOTIQ_2F_85_JOINT_NAMES,
    ROBOTIQ_2F_85_PREFIX,
    ROBOTIQ_2F_140_JOINT_NAMES,
    ROBOTIQ_2F_140_PREFIX,
    RobotiqLinkageGeometry,
    RobotiqSpec,
    get_robotiq_spec,
    robotiq_gap_m_to_register,
    robotiq_gap_m_to_sim_drive,
    robotiq_joint_names,
    robotiq_percent_to_register,
    robotiq_register_to_gap_m,
    robotiq_sim_drive_to_gap_m,
)
from ufactory.grippers.vacuum import (
    VACUUM_GRIPPER_COM_FLANGE_MM,
    VACUUM_GRIPPER_MASS_KG,
    VacuumGripperAdapter,
    vacuum_controller_mode_error,
    vacuum_gripper_supported_robots,
    vacuum_io_pins,
)

if TYPE_CHECKING:
    VACUUM_GRIPPER_SUPPORTED_ROBOTS: frozenset[str]

__all__ = [
    "BIO_G2_BLOCKED_MODES",
    "BIO_G2_CONTROLLER_VALIDATED",
    "BIO_G2_JOINT_NAMES",
    "BIO_GRIPPER_G2_JOINT_VELOCITY_M_S",
    "BIO_GRIPPER_G2_TCP_IN_FLANGE_M",
    "BioG2Adapter",
    "BioGripperG2",
    "bio_g2_controller_mode_error",
    "bio_gripper_g2_defaults",
    "bio_gripper_g2_gap_m_to_sdk_pos_mm",
    "bio_gripper_g2_gap_m_to_sim_drive",
    "bio_gripper_g2_sim_drive_to_gap_m",
    "clamp_bio_gripper_g2_gap_m",
    "G2_GAP_QUANTIZATION_MM",
    "G2_JOINT_NAMES",
    "G2_STAGE_A_MEASURED_CYCLE_S",
    "G2_STATUS_CAUGHT",
    "G2_STATUS_MASK",
    "G2_STATUS_MOVING",
    "G2_STATUS_STOPPED",
    "clamp_gripper_g2_gap_m",
    "decode_g2_status",
    "g2_gripper_defaults",
    "g2_linkage_geometry",
    "gripper_g2_gap_m_to_sdk_pos_mm",
    "gripper_g2_gap_m_to_sim_drive",
    "gripper_g2_sim_drive_to_gap_m",
    "is_g2_object_caught",
    "lite6_gripper_defaults",
    "quantize_g2_gap_mm",
    "ROBOTIQ_2F_85_JOINT_NAMES",
    "ROBOTIQ_2F_85_PREFIX",
    "ROBOTIQ_2F_140_JOINT_NAMES",
    "ROBOTIQ_2F_140_PREFIX",
    "RobotiqLinkageGeometry",
    "RobotiqSpec",
    "get_robotiq_spec",
    "robotiq_gap_m_to_register",
    "robotiq_gap_m_to_sim_drive",
    "robotiq_joint_names",
    "robotiq_percent_to_register",
    "robotiq_register_to_gap_m",
    "robotiq_sim_drive_to_gap_m",
    "ConfiguredGripperAdapter",
    "G2Adapter",
    "GripperAdapter",
    "GripperCapabilities",
    "Lite6Adapter",
    "RobotiqAdapter",
    "Robotiq2F85Adapter",
    "Robotiq2F140Adapter",
    "VACUUM_GRIPPER_COM_FLANGE_MM",
    "VACUUM_GRIPPER_MASS_KG",
    "VACUUM_GRIPPER_SUPPORTED_ROBOTS",
    "VacuumGripperAdapter",
    "VacuumProfileAdapter",
    "create_gripper_adapter",
    "vacuum_controller_mode_error",
    "vacuum_gripper_supported_robots",
    "vacuum_io_pins",
]


def __getattr__(name: str) -> Any:
    if name == "VACUUM_GRIPPER_SUPPORTED_ROBOTS":
        return vacuum_gripper_supported_robots()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

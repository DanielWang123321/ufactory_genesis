"""Multi-arm Bio Gripper G2 SBS 96-well microplate pick-and-place simulation."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any

import numpy as np

from ufactory.config.loader import config_sha256, runtime_config_dict
from ufactory.config.models import ResolvedRuntimeConfig, resolve_firmware_control_rate_hz
from ufactory.control import ArmController
from ufactory.robots.assembly import compose_robot_urdf
from ufactory.robots.paths import bio_gripper_g2_urdf
from ufactory.safety.gate import program_sha256
from ufactory.simulation import add_contact_force_sensor, add_contact_sensor, step_single_arm_firmware_subticks
from ufactory.simulation.bio_g2_adapter import (
    BIO_G2_CONTACT_SOL_PARAMS as CONTACT_SOL_PARAMS,
)
from ufactory.simulation.bio_g2_adapter import (
    BIO_G2_DT as DT,
)
from ufactory.simulation.bio_g2_adapter import (
    BIO_G2_MIMIC_SOL_PARAMS as MIMIC_SOL_PARAMS,
)
from ufactory.simulation.bio_g2_adapter import (
    DOWN_QUAT_WXYZ,
    base_link_xyz_to_grasp_xyz,
    collision_gripping_planes,
    quaternion_rotation,
    signed_plate_gaps_mm,
)
from ufactory.simulation.bio_g2_adapter import (
    BioG2GenesisAdapter as GenesisAdapter,
)
from ufactory.simulation.bio_g2_adapter import (
    grasp_xyz_to_base_link_xyz as grasp_xyz_to_base_link_xyz,
)
from ufactory.simulation.bio_g2_adapter import (
    to_numpy as numpy,
)
from ufactory.simulation.bio_g2_controller import (
    DEFAULT_SERVO_PARAMETERS,
    ServoParameters,
)
from ufactory.simulation.bio_g2_controller import (
    BioGripperG2Controller as GripperController,
)
from ufactory.simulation.bio_g2_microplate import (
    build_microplate,
    microplate_urdf_path,
    plate_size_m,
)
from ufactory.simulation.bio_g2_model import (
    BIO_G2_SIM_DT,
    BIO_G2_SUBSTEPS,
    MAX_SPEED_MM_S,
    MIN_SPEED_MM_S,
    bounded,
    finger_force_n,
    sha256,
)
from ufactory.simulation.bio_g2_workstation import (
    HOME_POSITION_TOL_MM as HOME_POSITION_TOL_MM,
)
from ufactory.simulation.bio_g2_workstation import (
    HOME_ROTATION_TOL_RAD as HOME_ROTATION_TOL_RAD,
)
from ufactory.simulation.bio_g2_workstation import (
    NEST_SIZE_M as NEST_SIZE_M,
)
from ufactory.simulation.bio_g2_workstation import (
    NEST_TOP_Z as NEST_TOP_Z,
)
from ufactory.simulation.bio_g2_workstation import (
    PICK_XY as PICK_XY,
)
from ufactory.simulation.bio_g2_workstation import (
    PLACE_XY as PLACE_XY,
)
from ufactory.simulation.bio_g2_workstation import (
    REAGENT_KIT_MASS_KG as REAGENT_KIT_MASS_KG,
)
from ufactory.simulation.bio_g2_workstation import (
    ROBOT_BASE_POS as ROBOT_BASE_POS,
)
from ufactory.simulation.bio_g2_workstation import (
    TABLE_TOP_Z as TABLE_TOP_Z,
)
from ufactory.simulation.bio_g2_workstation import (
    TASK_START_TCP_WORLD_M as TASK_START_TCP_WORLD_M,
)
from ufactory.simulation.bio_g2_workstation import (
    TRANSITION_DURATION_S as TRANSITION_DURATION_S,
)
from ufactory.simulation.bio_g2_workstation import (
    TRANSPORT_Z as TRANSPORT_Z,
)
from ufactory.simulation.bio_g2_workstation import (
    BioG2TaskFrames as BioG2TaskFrames,
)
from ufactory.simulation.bio_g2_workstation import (
    pose_components as pose_components,
)
from ufactory.simulation.bio_g2_workstation import (
    pose_matrix as pose_matrix,
)
from ufactory.simulation.bio_g2_workstation import (
    pose_report as pose_report,
)
from ufactory.simulation.bio_g2_workstation import (
    quaternion_slerp as quaternion_slerp,
)
from ufactory.simulation.bio_g2_workstation import (
    rotation_error_rad as rotation_error_rad,
)
from ufactory.trajectory.execution import ExecutionRejected
from ufactory.trajectory.segments import Program, Segment

GLB_FINGER_VISUAL_Y_OFFSET_M = {
    "bio_gripper_g2_left_finger": 0.0069565922021865845,
    "bio_gripper_g2_right_finger": -0.008117303252220154,
}


@lru_cache(maxsize=1)
def combo_model_path() -> Path:
    """Lazily compose/locate the xArm6 + Bio Gripper G2 URDF."""
    return Path(compose_robot_urdf("xarm6_1305", "bio_gripper_g2"))


@lru_cache(maxsize=1)
def standalone_bio_g2_path() -> Path:
    """Lazily locate the standalone Bio Gripper G2 dynamics URDF."""
    return Path(bio_gripper_g2_urdf())


@lru_cache(maxsize=1)
def _xarm6_runtime() -> Any:
    return BioG2TaskFrames.load().runtime


@lru_cache(maxsize=1)
def reagent_kit_size_m() -> tuple[float, float, float]:
    """Lazily load microplate outer dimensions (m)."""
    return plate_size_m()


def reagent_kit_rest_z() -> float:
    """World center Z of the resting microplate on the nest."""
    return NEST_TOP_Z + reagent_kit_size_m()[2] / 2.0


def __getattr__(name: str) -> Any:
    """Lazy compatibility exports to avoid import-time file I/O."""
    lazy_exports = {
        "COMBO_MODEL_PATH": combo_model_path,
        "STANDALONE_BIO_G2_PATH": standalone_bio_g2_path,
        "ARM_JOINT_NAMES": lambda: _xarm6_runtime().arm.joint_names,
        "XARM6_KP": lambda: _xarm6_runtime().arm.kp,
        "XARM6_KV": lambda: _xarm6_runtime().arm.kv,
        "XARM6_EFFORT_LIMITS": lambda: _xarm6_runtime().arm.effort_limits,
        "XARM6_DEFAULT_QPOS": lambda: _xarm6_runtime().arm.default_qpos,
        "REAGENT_KIT_SIZE_M": reagent_kit_size_m,
        "REAGENT_KIT_REST_Z": reagent_kit_rest_z,
    }
    factory = lazy_exports.get(name)
    if factory is not None:
        return factory()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


HOME_GRASP_POS = TASK_START_TCP_WORLD_M  # Legacy name: this is the public task start, not flange home.
TRANSPORT_PHASE_NAMES = ("lift", "transit", "place_descend")
RETURN_PHASE_NAMES = ("retreat_up", "return_home")
TRANSPORT_BLEND_M = 0.020
DEFAULT_TRANSPORT_SPEED_MM_S = 250.0
DEFAULT_PICK_PLACE_SPEED_MM_S = 200.0
GRIPPER_KIT_FRICTION = 0.8
TRANSPORT_RAMP_S = 0.40
DEFAULT_PRECISION = "32"
DEFAULT_SUBSTEPS = BIO_G2_SUBSTEPS
CONSTRAINT_TOLERANCE: float | None = None
CONSTRAINT_ITERATIONS = 100
IK_POS_TOL_M = 1e-5
IK_MAX_POS_ERR_M = 1e-4
IK_ROT_TOL_RAD = 1e-4
ALIGN_TIMEOUT_S = 2.0
ALIGN_GAP_DIFFERENCE_MM = 0.20
ALIGN_EE_ERROR_MM = 0.50
ALIGN_STABLE_STEPS = 3
HOME_SETTLE_MIN_S = 0.30
HOME_SETTLE_TIMEOUT_S = 2.0
GRIP_TIMEOUT_S = 1.60
GRIP_HOLD_DURATION_S = 0.10
GRIP_HOLD_STEPS = round(GRIP_HOLD_DURATION_S / DT)
GRIP_FORCE_THRESHOLD_RATIO = 0.80
GRIP_STEADY_SPEED_TOL_MM_S = 5.0
PICK_PLACE_MIMIC_SOL_PARAMS = [0.005, *MIMIC_SOL_PARAMS[1:]]
EXECUTORS = ("servo_j", "servo_cartesian")


@dataclass(frozen=True)
class PhaseSpec:
    name: str
    duration_s: float
    start_grasp_xyz: tuple[float, float, float]
    end_grasp_xyz: tuple[float, float, float]
    gripper_target_mm: float | None = None


def build_combo_model(robot: str = "xarm6", *, ft_sensor: str | None = None) -> dict:
    """Return provenance metadata for the selected movable GLB URDF."""
    frames = BioG2TaskFrames.load(robot, ft_sensor=ft_sensor)
    root = ET.parse(frames.urdf_path).getroot()
    arm_masses = {}
    gripper_masses = {}
    ft_sensor_masses = {}
    for link in root.findall("link"):
        mass_node = link.find("inertial/mass")
        if mass_node is None:
            continue
        name = link.get("name") or ""
        mass = float(mass_node.get("value"))
        if name.startswith("bio_gripper_g2_"):
            gripper_masses[name] = mass
        elif name.startswith("ft_sensor_"):
            ft_sensor_masses[name] = mass
        else:
            arm_masses[name] = mass
    attach_joint = root.find("joint[@name='bio_gripper_g2_attach']")
    attach_origin = attach_joint.find("origin") if attach_joint is not None else None
    return {
        "robot": frames.runtime.model.key,
        "ft_sensor": frames.ft_sensor,
        "gripper_dynamics_urdf_sha256": sha256(standalone_bio_g2_path()),
        "combo_urdf_sha256": sha256(frames.urdf_path),
        "visual_format": "glb",
        "arm_mass_kg": sum(arm_masses.values()),
        "gripper_mass_kg": sum(gripper_masses.values()),
        "ft_sensor_mass_kg": sum(ft_sensor_masses.values()),
        "total_mass_kg": sum(arm_masses.values()) + sum(gripper_masses.values()) + sum(ft_sensor_masses.values()),
        "attach_origin_xyz": attach_origin.get("xyz") if attach_origin is not None else "0 0 0",
        "attach_origin_rpy": attach_origin.get("rpy") if attach_origin is not None else "0 0 0",
        "glb_finger_visual_y_offset_m": GLB_FINGER_VISUAL_Y_OFFSET_M,
    }


def build_xarm6_combo_model() -> dict:
    """Compatibility entry for the original xArm6 model metadata."""
    manifest = build_combo_model("xarm6")
    return manifest | {"xarm6_bio_glb_urdf_sha256": manifest["combo_urdf_sha256"]}


def smooth_step(alpha: float) -> float:
    """Quintic smoothstep with zero first and second derivatives at endpoints."""
    u = max(0.0, min(1.0, float(alpha)))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def bezier_positions(controls: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    """Evaluate a line or a quintic Bezier segment at the supplied parameters."""
    u = np.asarray(parameters, dtype=np.float64).reshape(-1, 1)
    degree = len(controls) - 1
    return sum(
        math.comb(degree, idx) * (1.0 - u) ** (degree - idx) * u**idx * point for idx, point in enumerate(controls)
    )


def transport_path_segments(phases: tuple[PhaseSpec, ...]) -> tuple[np.ndarray, ...]:
    """Round the two transport corners, trimming 20 mm from each adjacent line."""
    if tuple(phase.name for phase in phases) != TRANSPORT_PHASE_NAMES:
        raise ValueError("Transport requires lift, transit, place_descend in sequence")
    points = np.asarray([phases[0].start_grasp_xyz, *(phase.end_grasp_xyz for phase in phases)])
    deltas = np.diff(points, axis=0)
    lengths = np.linalg.norm(deltas, axis=1)
    if np.any(lengths <= 2.0 * TRANSPORT_BLEND_M):
        raise ValueError("Transport legs must be longer than two corner trims")
    directions = deltas / lengths[:, None]
    segments = []
    start = points[0]
    for idx in (1, 2):
        corner = points[idx]
        incoming, outgoing = directions[idx - 1], directions[idx]
        entry = corner - TRANSPORT_BLEND_M * incoming
        exit_point = corner + TRANSPORT_BLEND_M * outgoing
        segments.append(np.array([start, entry]))
        segments.append(
            np.array(
                [
                    entry,
                    entry + 0.5 * TRANSPORT_BLEND_M * incoming,
                    corner,
                    corner,
                    exit_point - 0.5 * TRANSPORT_BLEND_M * outgoing,
                    exit_point,
                ]
            )
        )
        start = exit_point
    segments.append(np.array([start, points[-1]]))
    return tuple(segments)


def sample_transport_path(phases: tuple[PhaseSpec, ...], progress: np.ndarray) -> np.ndarray:
    """Sample the whole rounded path by normalized arc length, without corner stops."""
    tables = []
    offset = 0.0
    for controls in transport_path_segments(phases):
        u = np.linspace(0.0, 1.0, 1001 if len(controls) == 6 else 2)
        xyz = bezier_positions(controls, u)
        distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        tables.append((controls, u, distances + offset))
        offset += distances[-1]
    requested = np.clip(np.asarray(progress, dtype=np.float64), 0.0, 1.0) * offset
    result = np.empty((len(requested), 3), dtype=np.float64)
    for controls, u, distances in tables:
        mask = (requested >= distances[0]) & (requested <= distances[-1])
        result[mask] = bezier_positions(controls, np.interp(requested[mask], distances, u))
    return result


def line_timing(length_m: float, speed_mm_s: float) -> dict:
    """Quintic velocity ramps and a constant-speed plateau over a straight segment."""
    if not math.isfinite(speed_mm_s) or speed_mm_s <= 0:
        raise ValueError("transport_speed_mm_s must be finite and positive")
    length = float(length_m)
    velocity = speed_mm_s / 1000.0
    ramp_s = min(TRANSPORT_RAMP_S, length / velocity)
    duration_s = math.ceil((length / velocity + ramp_s) / DT) * DT
    if length / velocity >= TRANSPORT_RAMP_S:
        ramp_s = duration_s - length / velocity
    else:
        ramp_s = duration_s / 2.0
        velocity = length / ramp_s
    times = np.arange(1, round(duration_s / DT) + 1) * DT

    def integral(u):
        return u**4 * (2.5 - 3.0 * u + u * u)

    distance = velocity * (times - ramp_s / 2.0)
    speeds = np.full(len(times), velocity)
    ramp_up, ramp_down = times < ramp_s, times > duration_s - ramp_s
    u = times[ramp_up] / ramp_s
    distance[ramp_up] = velocity * ramp_s * integral(u)
    speeds[ramp_up] = velocity * np.array([smooth_step(value) for value in u])
    u = np.maximum(0.0, (duration_s - times[ramp_down]) / ramp_s)
    distance[ramp_down] = length - velocity * ramp_s * integral(u)
    speeds[ramp_down] = velocity * np.array([smooth_step(value) for value in u])
    return {
        "duration_s": duration_s,
        "length_m": length,
        "ramp_s": ramp_s,
        "progress": np.clip(distance / length, 0.0, 1.0),
        "speeds_m_s": speeds,
        "cruise_speed_mm_s": velocity * 1000.0,
    }


def transport_timing(phases: tuple[PhaseSpec, ...], speed_mm_s: float) -> dict:
    """Quintic velocity ramps and a constant-speed plateau over the whole arc."""
    if not math.isfinite(speed_mm_s) or speed_mm_s <= 0:
        raise ValueError("transport_speed_mm_s must be finite and positive")
    lengths = []
    for controls in transport_path_segments(phases):
        points = bezier_positions(controls, np.linspace(0, 1, 1001 if len(controls) == 6 else 2))
        lengths.append(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()))
    profile = line_timing(sum(lengths), speed_mm_s)
    distance = profile["progress"] * profile["length_m"]
    boundaries = [lengths[0] + lengths[1] / 2.0, sum(lengths[:3]) + lengths[3] / 2.0]
    profile["labels"] = np.searchsorted(boundaries, distance, side="right")
    return profile


def default_phases(transport_speed_mm_s: float = DEFAULT_TRANSPORT_SPEED_MM_S) -> tuple[PhaseSpec, ...]:
    rest_z = reagent_kit_rest_z()
    pick_grasp = (PICK_XY[0], PICK_XY[1], rest_z)
    pick_above = (PICK_XY[0], PICK_XY[1], TRANSPORT_Z)
    place_above = (PLACE_XY[0], PLACE_XY[1], TRANSPORT_Z)
    place_grasp = (PLACE_XY[0], PLACE_XY[1], rest_z + 0.0005)
    place_retreat = (PLACE_XY[0], PLACE_XY[1], HOME_GRASP_POS[2])
    phases = (
        PhaseSpec("pregrasp", 0.90, HOME_GRASP_POS, pick_above, gripper_target_mm=150.0),
        PhaseSpec("descend", 0.70, pick_above, pick_grasp, gripper_target_mm=None),
        PhaseSpec("grasp_align", ALIGN_TIMEOUT_S, pick_grasp, pick_grasp, gripper_target_mm=None),
        PhaseSpec("grip", GRIP_TIMEOUT_S, pick_grasp, pick_grasp, gripper_target_mm=71.0),
        PhaseSpec("lift", 0.80, pick_grasp, pick_above, gripper_target_mm=None),
        PhaseSpec("transit", 1.20, pick_above, place_above, gripper_target_mm=None),
        PhaseSpec("place_descend", 0.70, place_above, place_grasp, gripper_target_mm=None),
        PhaseSpec("place_settle", 0.08, place_grasp, place_grasp, gripper_target_mm=None),
        PhaseSpec("release", 0.46, place_grasp, place_grasp, gripper_target_mm=150.0),
        PhaseSpec("retreat_up", 0.70, place_grasp, place_retreat, gripper_target_mm=None),
        PhaseSpec("return_home", 0.90, place_retreat, HOME_GRASP_POS, gripper_target_mm=None),
        PhaseSpec("home_settle", HOME_SETTLE_TIMEOUT_S, HOME_GRASP_POS, HOME_GRASP_POS, gripper_target_mm=None),
    )
    block = tuple(p for p in phases if p.name in TRANSPORT_PHASE_NAMES)
    timing = transport_timing(block, transport_speed_mm_s)
    resolved = []
    for p in phases:
        if p.name in TRANSPORT_PHASE_NAMES:
            dur = float(np.count_nonzero(timing["labels"] == TRANSPORT_PHASE_NAMES.index(p.name))) * DT
            resolved.append(replace(p, duration_s=dur))
        elif p.name in RETURN_PHASE_NAMES:
            seg_len = float(np.linalg.norm(np.asarray(p.end_grasp_xyz) - np.asarray(p.start_grasp_xyz)))
            resolved.append(replace(p, duration_s=line_timing(seg_len, transport_speed_mm_s)["duration_s"]))
        else:
            resolved.append(p)
    return tuple(resolved)


def sample_cartesian_trajectory(
    phases: tuple[PhaseSpec, ...], transport_speed_mm_s: float = DEFAULT_TRANSPORT_SPEED_MM_S
) -> list[dict]:
    """Sample shared world grasp targets; transport remains a single continuous motion block."""
    ticks: list[dict] = []
    phase_idx = 0
    while phase_idx < len(phases):
        block = phases[phase_idx : phase_idx + 1]
        if block[0].name == "lift":
            block = phases[phase_idx : phase_idx + 3]
            if tuple(phase.name for phase in block) != TRANSPORT_PHASE_NAMES:
                raise ValueError("Transport requires lift, transit, place_descend in sequence")
        labels = [(phase, idx) for phase in block for idx in range(max(1, round(phase.duration_s / DT)))]
        progress = np.array([smooth_step((idx + 1) / len(labels)) for idx in range(len(labels))])
        start_xyz = np.asarray(block[0].start_grasp_xyz, dtype=np.float64)
        end_xyz = np.asarray(block[-1].end_grasp_xyz, dtype=np.float64)
        timing = None
        if len(block) == 3:
            timing = transport_timing(block, transport_speed_mm_s)
            progress = timing["progress"]
            counts = [0, 0, 0]
            labels = []
            for label in timing["labels"]:
                labels.append((block[label], counts[label]))
                counts[label] += 1
            xyz_block = sample_transport_path(block, progress)
        else:
            if block[0].name in RETURN_PHASE_NAMES:
                timing = line_timing(float(np.linalg.norm(end_xyz - start_xyz)), transport_speed_mm_s)
                progress = timing["progress"]
                labels = [(block[0], idx) for idx in range(len(progress))]
            xyz_block = start_xyz + progress[:, None] * (end_xyz - start_xyz)
        stationary = float(np.linalg.norm(end_xyz - start_xyz)) < 1e-9
        velocity = np.zeros_like(xyz_block)
        if not stationary and len(labels) > 1:
            velocity = np.gradient(np.vstack((start_xyz, xyz_block)), DT, axis=0)[1:]
            velocity[[0, -1]] = 0.0
        for idx, (phase, phase_step) in enumerate(labels):
            ticks.append(
                {
                    "phase": phase.name,
                    "phase_step": phase_step,
                    "motion_block": phase_idx,
                    "block_step": idx,
                    "block_steps": len(labels),
                    "stationary": stationary,
                    "target_grasp_xyz": xyz_block[idx],
                    "target_grasp_quat_wxyz": DOWN_QUAT_WXYZ.copy(),
                    "target_grasp_velocity_m_s": velocity[idx],
                    "gripper_target_mm": phase.gripper_target_mm if phase_step == 0 else None,
                    "target_speed_mm_s": float(timing["speeds_m_s"][idx] * 1000)
                    if timing is not None
                    else float(np.linalg.norm(velocity[idx]) * 1000),
                }
            )
        phase_idx += len(block)
    return ticks


def sample_task_trajectory(
    frames: BioG2TaskFrames,
    phases: tuple[PhaseSpec, ...],
    transport_speed_mm_s: float = DEFAULT_TRANSPORT_SPEED_MM_S,
) -> list[dict]:
    """Wrap the shared TCP task with smooth home transitions and final flange settling."""
    home_tcp = frames.flange_to_tcp_pose(frames.home_flange(ROBOT_BASE_POS))
    home_xyz, home_quat = pose_components(home_tcp)
    task_xyz, task_quat = np.asarray(TASK_START_TCP_WORLD_M), DOWN_QUAT_WXYZ
    public = sample_cartesian_trajectory(tuple(p for p in phases if p.name != "home_settle"), transport_speed_mm_s)

    def transition(name, start_xyz, end_xyz, start_quat, end_quat, block):
        count = round(TRANSITION_DURATION_S / DT)
        result = []
        for idx in range(count):
            alpha = (idx + 1) / count
            u = smooth_step(alpha)
            xyz = start_xyz + u * (end_xyz - start_xyz)
            velocity = (30 * alpha**2 * (1 - alpha) ** 2 / TRANSITION_DURATION_S) * (end_xyz - start_xyz)
            result.append(
                {
                    "phase": name,
                    "phase_step": idx,
                    "motion_block": block,
                    "block_step": idx,
                    "block_steps": count,
                    "stationary": False,
                    "target_grasp_xyz": xyz,
                    "target_grasp_quat_wxyz": quaternion_slerp(start_quat, end_quat, u),
                    "target_grasp_velocity_m_s": velocity,
                    "gripper_target_mm": None,
                    "target_speed_mm_s": float(np.linalg.norm(velocity) * 1000),
                }
            )
        return result

    ticks = transition("enter_task", home_xyz, task_xyz, home_quat, task_quat, 0)
    for tick in public:
        ticks.append(tick | {"motion_block": tick["motion_block"] + 1})
    block = max(t["motion_block"] for t in ticks) + 1
    ticks.extend(transition("return_flange", task_xyz, home_xyz, task_quat, home_quat, block))
    settle = next((p.duration_s for p in phases if p.name == "home_settle"), HOME_SETTLE_TIMEOUT_S)
    count = max(1, round(settle / DT))
    for idx in range(count):
        ticks.append(
            {
                "phase": "home_settle",
                "phase_step": idx,
                "motion_block": block + 1,
                "block_step": idx,
                "block_steps": count,
                "stationary": True,
                "target_grasp_xyz": home_xyz.copy(),
                "target_grasp_quat_wxyz": home_quat.copy(),
                "target_grasp_velocity_m_s": np.zeros(3),
                "gripper_target_mm": None,
                "target_speed_mm_s": 0.0,
            }
        )
    for idx, tick in enumerate(ticks):
        tick["target_index"] = idx
    return ticks


def arm_joint_limits(robot: str = "xarm6", *, ft_sensor: str | None = None) -> np.ndarray:
    """Read lower/upper position and velocity limits in arm DOF order from the task URDF."""
    frames = BioG2TaskFrames.load(robot, ft_sensor=ft_sensor)
    root = ET.parse(frames.urdf_path).getroot()
    return np.array(
        [
            [float(root.find(f"joint[@name='{name}']/limit").get(key)) for key in ("lower", "upper", "velocity")]
            for name in frames.runtime.arm.joint_names
        ],
        dtype=np.float64,
    )


class IKExecutionError(RuntimeError):
    """An IK failure with the exact failed sample, including a lookahead sample."""

    def __init__(self, tick: dict, reason: str, *, lookahead: bool = False) -> None:
        target = finite_values(tick["target_grasp_xyz"])
        self.report = {
            "phase": tick["phase"],
            "phase_step": tick.get("phase_step", 0),
            "target_grasp_xyz_m": target,
            "target_grasp_quaternion_wxyz": finite_values(tick.get("target_grasp_quat_wxyz", DOWN_QUAT_WXYZ)),
            "target_frame": "world",
            "lookahead": lookahead,
            "reason": reason,
        }
        super().__init__(f"IK failed: phase={tick['phase']} target={target}: {reason}")


class _JointTargetStream:
    """Continuously seed IK and retain one future target for centered velocity feedforward."""

    def __init__(self, solve, home_q: np.ndarray, velocity_limits: np.ndarray) -> None:
        self.solve = solve
        self.previous_q = np.asarray(home_q, dtype=np.float64).copy()
        self.velocity_limits = np.asarray(velocity_limits)
        self.pending_tick: dict | None = None
        self.pending_q: np.ndarray | None = None

    def _solve(self, tick: dict, seed: np.ndarray, *, lookahead: bool = False) -> np.ndarray:
        try:
            q = self.solve(
                tick["target_grasp_xyz"], seed_q=seed, grasp_quat=tick.get("target_grasp_quat_wxyz", DOWN_QUAT_WXYZ)
            )
            speed = np.abs(q - seed) / DT
            if np.any(speed > self.velocity_limits + 1e-9):
                idx = int(np.argmax(speed - self.velocity_limits))
                raise ValueError(
                    f"joint{idx + 1} target velocity {speed[idx]:.6g}rad/s "
                    f"exceeds URDF limit {self.velocity_limits[idx]:.6g}rad/s"
                )
            return q
        except Exception as error:
            raise IKExecutionError(tick, str(error), lookahead=lookahead) from error

    def targets(self, tick: dict, next_tick: dict | None) -> tuple[np.ndarray, np.ndarray]:
        if tick["stationary"]:
            self.pending_tick = self.pending_q = None
            return self.previous_q.copy(), np.zeros_like(self.previous_q)
        q = self.pending_q if self.pending_tick is tick else self._solve(tick, self.previous_q)
        self.pending_tick = self.pending_q = None
        dq = np.zeros_like(q)
        if tick["block_step"] < tick["block_steps"] - 1:
            if next_tick is None or next_tick["motion_block"] != tick["motion_block"]:
                raise ValueError("Missing next sample in motion block")
            next_q = self._solve(next_tick, q, lookahead=True)
            self.pending_tick, self.pending_q = next_tick, next_q
            if tick["block_step"] > 0:
                dq = (next_q - self.previous_q) / (2.0 * DT)
        self.previous_q = q.copy()
        return q, dq


class AlignmentError(RuntimeError):
    pass


class GripTimeoutError(RuntimeError):
    pass


class HomePoseError(RuntimeError):
    pass


class HomePoseGuard:
    """Keep holding at least 0.3 s and require three consecutive in-tolerance flange samples."""

    def __init__(self) -> None:
        self.samples = self.stable_steps = 0
        self.last_row = None

    @property
    def ready(self) -> bool:
        return self.samples >= round(HOME_SETTLE_MIN_S / DT) and self.stable_steps >= ALIGN_STABLE_STEPS

    def update(self, row: dict) -> None:
        self.samples += 1
        self.last_row = row
        position, rotation = row["flange_error_mm"], row["flange_rotation_error_rad"]
        valid = (
            np.all(np.isfinite([position, rotation]))
            and position <= HOME_POSITION_TOL_MM
            and rotation <= HOME_ROTATION_TOL_RAD
        )
        self.stable_steps = self.stable_steps + 1 if valid else 0

    def require_ready(self) -> None:
        if not self.ready:
            row = self.last_row or {}
            raise HomePoseError(
                f"home_settle timeout after {self.samples * DT:.2f}s: "
                f"position={row.get('flange_error_mm', float('nan')):.6f}mm, "
                f"rotation={row.get('flange_rotation_error_rad', float('nan')):.6g}rad"
            )


class AlignmentGuard:
    """Require three consecutive measured aligned samples before closing."""

    def __init__(self) -> None:
        self.stable_steps = 0
        self.samples = 0
        self.last_row: dict | None = None

    @property
    def ready(self) -> bool:
        return self.stable_steps >= ALIGN_STABLE_STEPS

    def update(self, row: dict) -> None:
        self.last_row = row
        self.samples += 1
        values = [row["left_gap_mm"], row["right_gap_mm"], row["ee_error_mm"]]
        aligned = (
            np.all(np.isfinite(values))
            and min(values[:2]) >= 0
            and abs(values[0] - values[1]) <= ALIGN_GAP_DIFFERENCE_MM
            and values[2] <= ALIGN_EE_ERROR_MM
        )
        self.stable_steps = self.stable_steps + 1 if aligned else 0

    def require_ready(self) -> None:
        if not self.ready:
            row = self.last_row or {}
            raise AlignmentError(
                f"grasp_align timeout after {self.samples * DT:.2f}s: "
                f"left_gap={row.get('left_gap_mm', float('nan')):.3f}mm, "
                f"right_gap={row.get('right_gap_mm', float('nan')):.3f}mm, "
                f"ee_error={row.get('ee_error_mm', float('nan')):.3f}mm"
            )


class GripForceGuard:
    """Require bilateral contact force above threshold sustained for GRIP_HOLD_DURATION_S."""

    def __init__(self, expected_force_n: float, hold_duration_s: float = GRIP_HOLD_DURATION_S) -> None:
        self.expected_force_n = float(expected_force_n)
        self.threshold_n = GRIP_FORCE_THRESHOLD_RATIO * self.expected_force_n
        self.hold_steps_required = max(1, int(round(float(hold_duration_s) / DT)))
        self.stable_steps = 0
        self.samples = 0
        self.last_row: dict | None = None

    @property
    def ready(self) -> bool:
        return self.stable_steps >= self.hold_steps_required

    def update(self, row: dict) -> None:
        self.last_row = row
        self.samples += 1
        left_n = float(row["left_normal_n"])
        right_n = float(row["right_normal_n"])
        gap_speed = float(row.get("gap_speed_mm_s", row.get("speed_mm_s", 0.0)))
        clamped = (
            np.isfinite(left_n)
            and np.isfinite(right_n)
            and np.isfinite(gap_speed)
            and min(left_n, right_n) >= self.threshold_n
            and abs(gap_speed) <= GRIP_STEADY_SPEED_TOL_MM_S
        )
        self.stable_steps = self.stable_steps + 1 if clamped else 0

    def require_ready(self) -> None:
        if not self.ready:
            row = self.last_row or {}
            raise GripTimeoutError(
                f"grip timeout after {self.samples * DT:.2f}s: "
                f"left_normal={row.get('left_normal_n', float('nan')):.2f}N, "
                f"right_normal={row.get('right_normal_n', float('nan')):.2f}N, "
                f"threshold={self.threshold_n:.2f}N, "
                f"held={self.stable_steps * DT * 1000:.0f}/{self.hold_steps_required * DT * 1000:.0f}ms"
            )


class PickPlaceAdapter(GenesisAdapter):
    """Share measured joint state within a physics step, never across steps."""

    def __init__(self, entity, scene, parameters: ServoParameters = DEFAULT_SERVO_PARAMETERS) -> None:
        super().__init__(entity, parameters)
        self.scene = scene
        self._sample_step = None

    def initialize(self, q_m: float) -> None:
        super().initialize(q_m)
        self._sample_step = None

    def _refresh(self) -> None:
        step = self.scene.sim.cur_step_global
        if self._sample_step != step:
            self._q = numpy(self.entity.get_dofs_position()).reshape(-1)
            self._v = numpy(self.entity.get_dofs_velocity()).reshape(-1)
            self._sample_step = step

    def positions(self) -> np.ndarray:
        self._refresh()
        return self._q

    def velocities(self) -> np.ndarray:
        self._refresh()
        return self._v

    def state(self) -> tuple[float, float, float, float]:
        self._refresh()
        return (
            float(self._q[self.right]),
            float(self._v[self.right]),
            float(self._q[self.left]),
            float(self._v[self.left]),
        )


class BioG2PickPlaceSimulation:
    """Shared physics task for xArm5/6/7 and UF850 with Bio Gripper G2."""

    def __init__(
        self,
        backend: str = "gpu",
        headless: bool = True,
        parameters: ServoParameters = DEFAULT_SERVO_PARAMETERS,
        substeps: int = DEFAULT_SUBSTEPS,
        transport_speed_mm_s: float = DEFAULT_TRANSPORT_SPEED_MM_S,
        executor: str = "servo_cartesian",
        robot: str = "xarm6",
        has_ft_sensor: bool = False,
        ft_sensor: str | None = None,
    ) -> None:
        if backend not in ("cpu", "gpu"):
            raise ValueError("backend must be cpu or gpu")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if not isinstance(has_ft_sensor, bool):
            raise TypeError("has_ft_sensor must be a bool")
        resolved_ft_sensor: str | None = None
        if ft_sensor is not None:
            if not isinstance(ft_sensor, str) or not ft_sensor.strip():
                raise ValueError("ft_sensor must be a non-empty string or None")
            resolved_ft_sensor = ft_sensor.strip()
        if executor not in EXECUTORS:
            raise ValueError(f"executor must be one of {EXECUTORS}")
        if not math.isfinite(transport_speed_mm_s) or transport_speed_mm_s <= 0:
            raise ValueError("transport_speed_mm_s must be finite and positive")
        self.frames = BioG2TaskFrames.load(robot, ft_sensor=resolved_ft_sensor)
        self.runtime = self.frames.runtime
        self.arm_joint_names = self.runtime.arm.joint_names
        self.plate_urdf = microplate_urdf_path()

        from ufactory.simulation.compat import require_genesis_runtime, require_gpu_fp64_support
        from ufactory.simulation.runtime import GenesisRuntimeManager, configure_cache_environment

        configure_cache_environment()
        owned_runtime: GenesisRuntimeManager | None = None
        if not GenesisRuntimeManager.is_active():
            owned_runtime = GenesisRuntimeManager.for_backend(
                backend,
                precision=DEFAULT_PRECISION,
                seed=0,
                logging_level="warning",
                performance_mode=True,
                require_gpu_device=(backend == "gpu"),
                show_viewer=not headless,
            )
            owned_runtime.__enter__()
        self._owned_runtime = owned_runtime

        try:
            import genesis as gs

            require_genesis_runtime(gs)
            if backend == "gpu":
                if gs.backend == gs.cpu or gs.device.type != "cuda":
                    raise RuntimeError(f"Requested {backend}, got {gs.backend}/{gs.device}; refusing fallback")
            elif gs.backend != gs.cpu:
                raise RuntimeError(f"Requested {backend}, got {gs.backend}/{gs.device}; refusing fallback")
            if np.dtype(gs.np_float) not in (np.dtype("float32"), np.dtype("float64")):
                raise RuntimeError("This simulation requires Genesis precision=32 or 64")
            if backend == "gpu" and np.dtype(gs.np_float) == np.dtype("float64"):
                require_gpu_fp64_support("gpu", "64")

            import torch

            from ufactory.simulation.joint_servo import JointServoDrive

            self.gs, self.backend, self.headless, self.parameters = gs, backend, headless, parameters
            self.executor = executor
            self.substeps, self.transport_speed_mm_s = substeps, transport_speed_mm_s
            self.ft_sensor = resolved_ft_sensor
            self.has_ft_sensor = bool(has_ft_sensor or resolved_ft_sensor is not None)
            self.sim_rate_hz = resolve_firmware_control_rate_hz(has_ft_sensor=self.has_ft_sensor)
            self.sim_dt = 1.0 / self.sim_rate_hz
            self.n_phys_steps = max(1, round(DT / self.sim_dt))
            self.constraint_timeconst_s = max(0.005, 2.0 * (self.sim_dt / self.substeps))
            self.arm_limits = arm_joint_limits(robot, ft_sensor=resolved_ft_sensor)
            self.ik_total_ms = 0.0
            self.ik_calls = 0
            self.arm_controller = ArmController.from_robot(
                self.runtime.model.key,
                urdf_path=self.frames.urdf_path,
                check_torque_limits=False,
                has_ft_sensor=self.has_ft_sensor,
            )
            self.arm_servo = JointServoDrive.from_runtime_profile(
                self.runtime,
                enable_delay=False,
                enable_integral=True,
                velocity_limit_rad_s=None,
                num_envs=1,
                device="cpu",
                dtype=torch.float64,
            )
            self.gripping_planes = collision_gripping_planes(self.frames.urdf_path)
            self.initial_pose = None
            self.cartesian_targets = []
            self.joint_targets = []
            self.joint_rows = []
            self.max_ik_position_error_m = self.max_ik_rotation_error_rad = 0.0
            self.scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=self.sim_dt, substeps=substeps, gravity=(0.0, 0.0, -9.81)),
                rigid_options=gs.options.RigidOptions(
                    enable_self_collision=False,
                    enable_adjacent_collision=False,
                    constraint_timeconst=self.constraint_timeconst_s,
                    iterations=CONSTRAINT_ITERATIONS,
                    tolerance=CONSTRAINT_TOLERANCE,
                    friction_cone=gs.friction_cone.elliptic,
                    impratio=100,
                ),
                viewer_options=gs.options.ViewerOptions(
                    camera_pos=(0.95, -0.75, 0.92),
                    camera_lookat=(0.28, 0.0, TABLE_TOP_Z + 0.08),
                    camera_fov=40,
                    refresh_rate=30,
                    realtime_factor=None,
                ),
                show_viewer=False,
            )

            self.scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.5))
            self.table = self.scene.add_entity(
                gs.morphs.Box(size=(0.65, 0.70, TABLE_TOP_Z), pos=(0.25, 0.0, TABLE_TOP_Z / 2.0), fixed=True),
                material=gs.materials.Rigid(friction=0.6),
                surface=gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=(0.82, 0.84, 0.86))),
            )
            self.pick_nest = self.scene.add_entity(
                gs.morphs.Box(
                    size=NEST_SIZE_M,
                    pos=(PICK_XY[0], PICK_XY[1], TABLE_TOP_Z + NEST_SIZE_M[2] / 2.0),
                    fixed=True,
                ),
                material=gs.materials.Rigid(friction=0.6),
                surface=gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=(0.25, 0.35, 0.48))),
            )
            self.place_nest = self.scene.add_entity(
                gs.morphs.Box(
                    size=NEST_SIZE_M,
                    pos=(PLACE_XY[0], PLACE_XY[1], TABLE_TOP_Z + NEST_SIZE_M[2] / 2.0),
                    fixed=True,
                ),
                material=gs.materials.Rigid(friction=0.6),
                surface=gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=(0.20, 0.55, 0.38))),
            )
            from ufactory.visualization.glb import glb_pbr_surfaces, glb_view_surface

            with glb_pbr_surfaces():
                self.reagent_kit = self.scene.add_entity(
                    gs.morphs.URDF(
                        file=str(self.plate_urdf),
                        pos=(PICK_XY[0], PICK_XY[1], reagent_kit_rest_z()),
                        fixed=False,
                        default_armature=None,
                        merge_fixed_links=False,
                        decimate=False,
                        convexify=True,
                        decompose_robot_error_threshold=float("inf"),
                    ),
                    material=gs.materials.Rigid(friction=GRIPPER_KIT_FRICTION),
                    surface=glb_view_surface(),
                )
                self.robot = self.scene.add_entity(
                    gs.morphs.URDF(
                        file=str(self.frames.urdf_path),
                        pos=ROBOT_BASE_POS,
                        fixed=True,
                        default_armature=None,
                        merge_fixed_links=False,
                        decimate=False,
                        convexify=True,
                        decompose_robot_error_threshold=float("inf"),
                    ),
                    material=gs.materials.Rigid(friction=GRIPPER_KIT_FRICTION),
                    surface=glb_view_surface(),
                )

            self.left_link = self.robot.get_link("bio_gripper_g2_left_finger")
            self.right_link = self.robot.get_link("bio_gripper_g2_right_finger")
            base_link = self.robot.get_link("link_base")
            self.left_kit_force_sensor = add_contact_force_sensor(
                self.scene, self.left_link, keep_entities=(self.reagent_kit,), gs_module=gs
            )
            self.right_kit_force_sensor = add_contact_force_sensor(
                self.scene, self.right_link, keep_entities=(self.reagent_kit,), gs_module=gs
            )
            self.left_nest_contact_sensor = add_contact_sensor(
                self.scene, self.left_link, keep_entities=(self.pick_nest, self.place_nest), gs_module=gs
            )
            self.right_nest_contact_sensor = add_contact_sensor(
                self.scene, self.right_link, keep_entities=(self.pick_nest, self.place_nest), gs_module=gs
            )
            self.table_robot_contact_sensor = add_contact_sensor(
                self.scene, self.table.links[0], keep_entities=(self.robot,), exclude_links=(base_link,), gs_module=gs
            )
            self.pick_nest_robot_contact_sensor = add_contact_sensor(
                self.scene, self.pick_nest.links[0], keep_entities=(self.robot,), gs_module=gs
            )
            self.place_nest_robot_contact_sensor = add_contact_sensor(
                self.scene, self.place_nest.links[0], keep_entities=(self.robot,), gs_module=gs
            )

            self.scene.build()

            for entity in (self.robot, self.reagent_kit, self.pick_nest, self.place_nest):
                for geom in entity.geoms:
                    geom.set_sol_params(CONTACT_SOL_PARAMS)
            for equality in self.robot.equalities:
                equality.set_sol_params(PICK_PLACE_MIMIC_SOL_PARAMS)

            self.arm_dof_idx = [self.robot.get_joint(name).dofs_idx_local[0] for name in self.arm_joint_names]
            JointServoDrive.configure_entity(
                self.robot,
                self.arm_dof_idx,
                runtime_profile=self.runtime,
            )

            self.adapter = PickPlaceAdapter(self.robot, self.scene, parameters)
            self.controller = GripperController(self.adapter, parameters)
            self.gripper_base_link = self.robot.get_link("bio_gripper_g2_base_link")
            self.flange_link = self.robot.get_link(self.runtime.arm.ee_link)
            self.gripper_link_indices = [
                link.idx_local for link in (self.gripper_base_link, self.left_link, self.right_link)
            ]
            self.gripper_poses()
            self.time_s = 0.0
            self.last_arm_q = self.frames.ik_seed.copy()
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        owned_runtime = getattr(self, "_owned_runtime", None)
        if owned_runtime is not None:
            self._owned_runtime = None
            owned_runtime.__exit__(None, None, None)

    def __enter__(self) -> BioG2PickPlaceSimulation:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def solve_arm_ik(
        self,
        grasp_xyz: tuple[float, float, float] | np.ndarray,
        seed_q: np.ndarray | None = None,
        grasp_quat=DOWN_QUAT_WXYZ,
    ) -> np.ndarray:
        """Convert the complete world TCP target and solve on the configured flange link."""
        started = time.perf_counter()
        try:
            return self._solve_arm_ik(grasp_xyz, seed_q, grasp_quat)
        finally:
            self.ik_total_ms += (time.perf_counter() - started) * 1000.0
            self.ik_calls += 1

    def _solve_arm_ik(self, grasp_xyz, seed_q, grasp_quat) -> np.ndarray:
        grasp_xyz = np.asarray(grasp_xyz, dtype=np.float64)
        arm_seed = np.asarray(self.last_arm_q if seed_q is None else seed_q, dtype=np.float64)
        if grasp_xyz.shape != (3,) or not np.all(np.isfinite(grasp_xyz)):
            raise ValueError("IK failed: grasp target must contain three finite coordinates")
        if arm_seed.shape != (len(self.arm_dof_idx),) or not np.all(np.isfinite(arm_seed)):
            raise ValueError(f"IK failed: arm seed must contain {len(self.arm_dof_idx)} finite joint positions")
        try:
            target_flange = self.frames.tcp_to_flange(pose_matrix(grasp_xyz, grasp_quat))
        except ValueError as error:
            raise ValueError(f"IK failed: {error}") from error
        target_flange_xyz, target_flange_quat = pose_components(target_flange)
        init_qpos = np.zeros(self.robot.n_dofs, dtype=np.float64)
        init_qpos[self.arm_dof_idx] = arm_seed
        q_right = self.controller.reference_q_m
        if not math.isfinite(q_right):
            raise ValueError("IK failed: gripper seed is not finite")
        init_qpos[self.adapter.indices] = [q_right, -q_right]
        q_result, pose_error = self.robot.inverse_kinematics(
            link=self.flange_link,
            pos=target_flange_xyz,
            quat=target_flange_quat,
            init_qpos=init_qpos,
            dofs_idx_local=self.arm_dof_idx,
            respect_joint_limit=True,
            max_samples=20,
            max_solver_iters=50,
            damping=0.01,
            pos_tol=IK_POS_TOL_M,
            rot_tol=IK_ROT_TOL_RAD,
            return_error=True,
        )
        q_full = numpy(q_result).reshape(-1)
        error = numpy(pose_error).reshape(-1)
        if q_full.size != self.robot.n_dofs or error.size != 6:
            raise ValueError("IK failed: unexpected joint or pose error shape")
        position_error, rotation_error = np.linalg.norm(error[:3]), np.linalg.norm(error[3:])
        if (
            not np.all(np.isfinite(q_full))
            or not np.all(np.isfinite(error))
            or position_error > IK_MAX_POS_ERR_M
            or rotation_error > IK_ROT_TOL_RAD
        ):
            raise RuntimeError(f"IK failed: position={position_error * 1000:.6f}mm, rotation={rotation_error:.6g}rad")
        arm_q = q_full[self.arm_dof_idx].astype(np.float64).copy()
        outside = (arm_q < self.arm_limits[:, 0]) | (arm_q > self.arm_limits[:, 1])
        if np.any(outside):
            idx = int(np.flatnonzero(outside)[0])
            raise ValueError(f"IK failed: {self.arm_joint_names[idx]} position {arm_q[idx]:.6g}rad exceeds URDF limits")
        self.max_ik_position_error_m = max(self.max_ik_position_error_m, float(position_error))
        self.max_ik_rotation_error_rad = max(self.max_ik_rotation_error_rad, float(rotation_error))
        self.last_arm_q = arm_q
        return arm_q

    def _solve_home(self) -> None:
        xyz, quat = pose_components(self.frames.flange_to_tcp_pose(self.frames.home_flange(ROBOT_BASE_POS)))
        tick = {"phase": "home", "target_grasp_xyz": xyz, "target_grasp_quat_wxyz": quat}
        try:
            self.home_arm_q = self.solve_arm_ik(xyz, seed_q=self.frames.ik_seed, grasp_quat=quat).copy()
        except Exception as error:
            raise IKExecutionError(tick, str(error)) from error

    def _new_joint_stream(self, home_q) -> _JointTargetStream:
        return _JointTargetStream(self.solve_arm_ik, home_q, self.arm_limits[:, 2])

    def compile_trajectory(self, phases: tuple[PhaseSpec, ...]) -> list[dict]:
        """Compile all joint targets before physics execution for servo_j."""
        ticks = sample_task_trajectory(self.frames, phases, self.transport_speed_mm_s)
        self.cartesian_targets = ticks
        self._solve_home()
        stream = self._new_joint_stream(self.home_arm_q)
        self.joint_targets = []
        for idx, tick in enumerate(ticks):
            next_tick = ticks[idx + 1] if idx + 1 < len(ticks) else None
            self.joint_targets.append(stream.targets(tick, next_tick))
        return ticks

    def prepare(self, phases: tuple[PhaseSpec, ...] | None = None, *, program: Program | None = None) -> list[dict]:
        """Prepare the chosen executor, then reset and warm up before opening any window."""
        initial_gap_mm = 150.0
        if program is not None:
            ticks, home_arm_q, initial_gap_mm, precompiled_joint_targets = ticks_from_bio_g2_program(
                self.frames,
                program,
                arm_controller=self.arm_controller,
            )
            self.cartesian_targets = ticks
            if self.executor == "servo_j":
                self.home_arm_q = home_arm_q
                if precompiled_joint_targets is not None:
                    self.joint_targets = precompiled_joint_targets
                else:
                    stream = self._new_joint_stream(self.home_arm_q)
                    self.joint_targets = [
                        stream.targets(tick, ticks[idx + 1] if idx + 1 < len(ticks) else None)
                        for idx, tick in enumerate(ticks)
                    ]
            else:
                self._solve_home()
                if float(np.max(np.abs(self.home_arm_q - home_arm_q))) > 1e-3:
                    self.home_arm_q = home_arm_q
        else:
            resolved_phases = default_phases(self.transport_speed_mm_s) if phases is None else phases
            if self.executor == "servo_j":
                ticks = self.compile_trajectory(resolved_phases)
            else:
                ticks = sample_task_trajectory(self.frames, resolved_phases, self.transport_speed_mm_s)
                self.cartesian_targets = ticks
                self._solve_home()
        self.cartesian_targets = ticks
        self.reset(self.home_arm_q, initial_gap_mm=initial_gap_mm)
        self.initial_pose = self.measured_pose()
        self.require_home_pose(self.initial_pose, "initial")
        self.start_viewer()
        return ticks

    def start_viewer(self) -> None:
        """Wait for the initialized home frame to be presented before task motion."""
        if self.headless:
            return
        from ufactory.visualization.render_patch import is_frame_ready
        from ufactory.visualization.viewer import start_deferred_viewer

        start_deferred_viewer(self.scene)
        viewer = self.scene.visualizer.viewer
        deadline = time.monotonic() + 30.0
        while not is_frame_ready(viewer._pyrender_viewer):
            if not viewer.is_alive():
                raise RuntimeError("Viewer closed before presenting the initial frame")
            if time.monotonic() >= deadline:
                raise RuntimeError("Timed out waiting for the initial viewer frame")
            viewer.update(force=True)
            time.sleep(0.01)

    def reset(self, home_arm_q: np.ndarray, initial_gap_mm: float = 150.0) -> None:
        self.last_arm_q = np.asarray(home_arm_q, dtype=np.float64).copy()
        self._joint_stream = self._new_joint_stream(home_arm_q)
        self.scene.reset()
        for entity in (self.robot, self.reagent_kit):
            for geom in entity.geoms:
                geom.set_friction(GRIPPER_KIT_FRICTION)
        self.reagent_kit.set_pos((PICK_XY[0], PICK_XY[1], reagent_kit_rest_z()))
        self.reagent_kit.set_quat((1.0, 0.0, 0.0, 0.0))
        self.reagent_kit.set_dofs_velocity(np.zeros(6, dtype=np.float64))
        self.robot.set_dofs_position(home_arm_q, self.arm_dof_idx)
        self.robot.set_dofs_velocity(np.zeros(len(self.arm_dof_idx), dtype=np.float64), self.arm_dof_idx)
        self.controller.reset(initial_gap_mm)
        arm_servo = getattr(self, "arm_servo", None)
        if arm_servo is not None:
            from ufactory.simulation.joint_servo import reset_arm_servo

            reset_arm_servo(
                arm_servo,
                home_arm_q,
                arm_controller=getattr(self, "arm_controller", None),
            )
        self.joint_rows = []
        self.time_s = 0.0
        self._prev_arm_target_q = np.asarray(home_arm_q, dtype=np.float64).copy()
        warmup_dt = getattr(self, "sim_dt", BIO_G2_SIM_DT)
        n_phys = getattr(self, "n_phys_steps", 1)
        zero_qd = np.zeros(len(self.arm_dof_idx), dtype=np.float64)
        for _ in range(10 * n_phys):
            self.control_arm(home_arm_q, zero_qd)
            self.controller.apply(warmup_dt)
            self.scene.step(update_visualizer=False)

    def control_arm(self, target_q, target_dq, *, dt_s: float | None = None) -> None:
        step_dt = getattr(self, "sim_dt", BIO_G2_SIM_DT) if dt_s is None else float(dt_s)
        arm_q = np.asarray(self.adapter.positions()[self.arm_dof_idx], dtype=np.float64)
        arm_qd = np.asarray(self.adapter.velocities()[self.arm_dof_idx], dtype=np.float64)
        out = self.arm_servo.step(
            np.asarray(target_q, dtype=np.float64),
            arm_q,
            arm_qd,
            dt_s=step_dt,
            target_qd=np.asarray(target_dq, dtype=np.float64),
        )
        reference = out.position_ref_rad[0].detach().cpu().numpy()
        velocity_ref = out.velocity_ref_rad_s[0].detach().cpu().numpy()
        self.robot.control_dofs_position_velocity(reference, velocity_ref, self.arm_dof_idx)

    def gripper_poses(self):
        positions = numpy(self.robot.get_links_pos(self.gripper_link_indices)).reshape(3, 3)
        quaternions = numpy(self.robot.get_links_quat(self.gripper_link_indices)).reshape(3, 4)
        return positions, quaternions

    def measured_pose(self) -> dict:
        flange = pose_matrix(
            numpy(self.flange_link.get_pos()).reshape(3), numpy(self.flange_link.get_quat()).reshape(4)
        )
        positions, quaternions = self.gripper_poses()
        tcp = pose_matrix(base_link_xyz_to_grasp_xyz(positions[0], quaternions[0]), quaternions[0])
        target = self.frames.home_flange(ROBOT_BASE_POS)
        base_flange = flange.copy()
        base_flange[:3, 3] -= ROBOT_BASE_POS
        return {
            "flange_world": pose_report(flange, "world"),
            "flange_base": pose_report(base_flange, "robot_base"),
            "tcp_world": pose_report(tcp, "world"),
            "flange_position_error_mm": float(np.linalg.norm(flange[:3, 3] - target[:3, 3]) * 1000),
            "flange_rotation_error_rad": rotation_error_rad(pose_components(flange)[1], pose_components(target)[1]),
        }

    @staticmethod
    def require_home_pose(pose: dict, stage: str) -> None:
        if (
            not np.all(np.isfinite([pose["flange_position_error_mm"], pose["flange_rotation_error_rad"]]))
            or pose["flange_position_error_mm"] > HOME_POSITION_TOL_MM
            or pose["flange_rotation_error_rad"] > HOME_ROTATION_TOL_RAD
        ):
            raise HomePoseError(
                f"{stage} flange outside tolerance: "
                f"position={pose['flange_position_error_mm']:.6f}mm, "
                f"rotation={pose['flange_rotation_error_rad']:.6g}rad"
            )

    def contact_telemetry(self, base_quat=None) -> tuple[float, float, int]:
        """Read bilateral finger-kit normal forces and environment contact flags from native sensors."""
        del base_quat
        left_n = float(-numpy(self.left_kit_force_sensor.read()).reshape(-1)[1])
        right_n = float(numpy(self.right_kit_force_sensor.read()).reshape(-1)[1])
        nest_contacts = int(bool(numpy(self.left_nest_contact_sensor.read()).any())) + int(
            bool(numpy(self.right_nest_contact_sensor.read()).any())
        )
        self.last_environment_contacts = {
            "robot_table_contacts": int(bool(numpy(self.table_robot_contact_sensor.read()).any())),
            "robot_nest_contacts": int(bool(numpy(self.pick_nest_robot_contact_sensor.read()).any()))
            + int(bool(numpy(self.place_nest_robot_contact_sensor.read()).any())),
        }
        return left_n, right_n, nest_contacts

    def step(self, tick: dict, speed_mm_s: float, force_percent: float, *, next_tick: dict | None = None) -> dict:
        compute_started = time.perf_counter()
        ik_started_ms, ik_started_calls = self.ik_total_ms, self.ik_calls
        if self.executor == "servo_cartesian":
            target_q, target_dq = self._joint_stream.targets(tick, next_tick)
        else:
            target_q, target_dq = self.joint_targets[tick["target_index"]]
        command_issued = tick["gripper_target_mm"] is not None
        if command_issued:
            target_mm = float(tick["gripper_target_mm"])
            if target_mm > self.controller.position_mm:
                self.controller.pause()
                self.controller.command(
                    position_mm=target_mm,
                    speed_mm_s=speed_mm_s,
                    force_percent=force_percent,
                )
                self.controller.resume()
            else:
                self.controller.command(
                    position_mm=target_mm,
                    speed_mm_s=speed_mm_s,
                    force_percent=force_percent,
                )
        sim_dt = getattr(self, "sim_dt", BIO_G2_SIM_DT)
        n_phys = getattr(self, "n_phys_steps", 1)
        prev_q = getattr(self, "_prev_arm_target_q", None)
        q_prev = target_q if prev_q is None else np.asarray(prev_q, dtype=np.float64)
        step_single_arm_firmware_subticks(
            self.scene,
            getattr(self, "robot", None),
            self.arm_dof_idx,
            q_prev=q_prev,
            q_target=target_q,
            target_qd=target_dq,
            n_phys=n_phys,
            sim_dt=sim_dt,
            arm_step=lambda q_sub, qd_sub, _dt_s: self.control_arm(q_sub, qd_sub),
            actuator_step=self.controller.apply,
            scene_step=lambda: self.scene.step(update_visualizer=False),
        )
        self._prev_arm_target_q = np.asarray(target_q, dtype=np.float64).copy()
        self.time_s += DT

        row = self.controller.telemetry()
        gripper_positions, gripper_quaternions = self.gripper_poses()
        base_pos, base_quat = gripper_positions[0], gripper_quaternions[0]
        left_n, right_n, nest_contacts = self.contact_telemetry(base_quat)
        right_drive, left_drive = self.adapter.drive_force()
        kit_pos = numpy(self.reagent_kit.get_pos()).reshape(3)
        actual_grasp = base_link_xyz_to_grasp_xyz(base_pos, base_quat)
        target_grasp = np.asarray(tick["target_grasp_xyz"], dtype=np.float64)
        ee_error_mm = float(np.linalg.norm(actual_grasp - target_grasp) * 1000.0)
        ee_rotation_error_rad = float(rotation_error_rad(base_quat, tick["target_grasp_quat_wxyz"]))
        target_flange = self.frames.tcp_to_flange(pose_matrix(target_grasp, tick["target_grasp_quat_wxyz"]))
        flange_xyz = numpy(self.flange_link.get_pos()).reshape(3)
        flange_quat = numpy(self.flange_link.get_quat()).reshape(4)
        target_flange_xyz, target_flange_quat = pose_components(target_flange)
        kit_quat = numpy(self.reagent_kit.get_quat()).reshape(4)
        finger_poses = list(zip(gripper_positions[1:], gripper_quaternions[1:], strict=True))
        left_gap, right_gap = signed_plate_gaps_mm(
            self.gripping_planes,
            finger_poses,
            kit_pos,
            kit_quat,
            np.asarray(reagent_kit_size_m()),
        )
        relative = quaternion_rotation(base_quat).T @ (kit_pos - actual_grasp) * 1000.0

        planned_gap = tick.get("planned_gripper_mm")
        if planned_gap is None:
            planned_gap = (
                tick["gripper_target_mm"] if tick.get("gripper_target_mm") is not None else self.controller.position_mm
            )
        row.update(
            time_s=round(self.time_s, 6),
            executor=self.executor,
            robot=self.runtime.model.key,
            target_index=tick["target_index"],
            tcp_frame="world",
            flange_frame="robot_base",
            ik_ms=self.ik_total_ms - ik_started_ms,
            ik_solve_count=self.ik_calls - ik_started_calls,
            phase=tick["phase"],
            planned_gap_mm=float(planned_gap),
            commanded_gap_mm=float(self.controller.position_mm),
            gripper_command_issued=bool(command_issued),
            measured_gap_mm=float(row["gap_mm"]) if "gap_mm" in row else None,
            left_normal_n=left_n,
            right_normal_n=right_n,
            right_drive_n=right_drive,
            left_drive_n=left_drive,
            kit_x_mm=float(kit_pos[0] * 1000.0),
            kit_y_mm=float(kit_pos[1] * 1000.0),
            kit_z_mm=float(kit_pos[2] * 1000.0),
            grasp_x_mm=float(actual_grasp[0] * 1000.0),
            grasp_y_mm=float(actual_grasp[1] * 1000.0),
            grasp_z_mm=float(actual_grasp[2] * 1000.0),
            ee_error_mm=ee_error_mm,
            ee_rotation_error_rad=ee_rotation_error_rad,
            flange_error_mm=float(np.linalg.norm(flange_xyz - target_flange_xyz) * 1000),
            flange_rotation_error_rad=rotation_error_rad(flange_quat, target_flange_quat),
            left_gap_mm=float(left_gap),
            right_gap_mm=float(right_gap),
            gap_difference_mm=float(abs(left_gap - right_gap)),
            relative_x_mm=float(relative[0]),
            relative_y_mm=float(relative[1]),
            relative_z_mm=float(relative[2]),
            target_grasp_x_mm=float(target_grasp[0] * 1000.0),
            target_grasp_y_mm=float(target_grasp[1] * 1000.0),
            target_grasp_z_mm=float(target_grasp[2] * 1000.0),
            target_speed_mm_s=tick["target_speed_mm_s"],
            nest_finger_contacts=nest_contacts,
            position_resets=self.adapter.position_resets,
        )
        row.update(self.last_environment_contacts)
        for idx, axis in enumerate("xyz"):
            row[f"flange_{axis}_mm"] = float((flange_xyz[idx] - ROBOT_BASE_POS[idx]) * 1000)
            row[f"target_flange_{axis}_mm"] = float((target_flange_xyz[idx] - ROBOT_BASE_POS[idx]) * 1000)
            row[f"target_tcp_velocity_{axis}_mm_s"] = float(tick["target_grasp_velocity_m_s"][idx] * 1000)
        for idx, component in enumerate("wxyz"):
            for prefix, quat in (
                ("flange", flange_quat),
                ("target_flange", target_flange_quat),
                ("tcp", base_quat),
                ("target_tcp", tick["target_grasp_quat_wxyz"]),
            ):
                row[f"{prefix}_q{component}"] = float(quat[idx])
        actual_q = self.adapter.positions()
        joint_row = {"target_index": tick["target_index"], "phase": tick["phase"], "time_s": self.time_s}
        for idx, name in enumerate(self.arm_joint_names):
            joint_row[f"target_{name}_rad"] = float(target_q[idx])
            joint_row[f"target_{name}_rad_s"] = float(target_dq[idx])
            joint_row[f"actual_{name}_rad"] = float(actual_q[self.arm_dof_idx[idx]])
        joint_row["right_finger_m"], joint_row["left_finger_m"] = map(float, actual_q[self.adapter.indices])
        self.joint_rows.append(joint_row)
        if not self.headless:
            self.scene.visualizer.viewer.update()
        row["compute_ms"] = (time.perf_counter() - compute_started) * 1000.0
        row["step_over_20ms"] = row["compute_ms"] > DT * 1000.0
        return row


# Preserve the original Python entry names.
XArm6BioG2PickPlaceSimulation = BioG2PickPlaceSimulation
XArm6PickPlaceSimulation = BioG2PickPlaceSimulation


def execute_trajectory(sim, ticks, speed_mm_s: float, force_percent: float):
    """Enforce alignment before closing, sustain contact force before lifting, and pace playback."""
    guard = AlignmentGuard()
    grip_guard = GripForceGuard(finger_force_n(force_percent))
    home_guard = HomePoseGuard()
    saw_home_settle = False
    next_frame_s = time.perf_counter()
    for idx, tick in enumerate(ticks):
        if tick["phase"] == "home_settle":
            saw_home_settle = True
            if home_guard.ready:
                continue
        if tick["phase"] == "grasp_align" and guard.ready:
            continue
        if tick["phase"] == "grip":
            guard.require_ready()
            if grip_guard.ready:
                continue
        if tick["phase"] == "lift":
            grip_guard.require_ready()
        next_tick = ticks[idx + 1] if idx + 1 < len(ticks) else None
        row = sim.step(tick, speed_mm_s=speed_mm_s, force_percent=force_percent, next_tick=next_tick)
        if tick["phase"] == "grasp_align":
            guard.update(row)
        elif tick["phase"] == "grip" and "left_normal_n" in row and "right_normal_n" in row:
            grip_guard.update(row)
        elif tick["phase"] == "home_settle":
            home_guard.update(row)
        yield row
        if not sim.headless:
            next_frame_s += DT
            now = time.perf_counter()
            remaining = next_frame_s - now
            if remaining > 0:
                time.sleep(remaining)
            else:
                next_frame_s = now
    guard.require_ready()
    if saw_home_settle:
        home_guard.require_ready()


def evaluate_run(rows: list[dict], force_percent: float) -> dict:
    """Evaluate pick-and-place physical metrics and pass/fail checks."""
    expected_force_n = finger_force_n(force_percent)
    initial_kit_z_mm = reagent_kit_rest_z() * 1000.0
    grip_rows = [r for r in rows if r["phase"] == "grip"]
    align_rows = [r for r in rows if r["phase"] == "grasp_align"]
    lift_rows = [r for r in rows if r["phase"] == "lift"]
    transit_rows = [r for r in rows if r["phase"] == "transit"]
    transport_rows = [r for r in rows if r["phase"] in TRANSPORT_PHASE_NAMES]
    place_settle_rows = [r for r in rows if r["phase"] == "place_settle"]
    release_rows = [r for r in rows if r["phase"] == "release"]
    retreat_rows = [r for r in rows if r["phase"] == "retreat_up"]
    final_row = rows[-1]

    grip_tail = grip_rows[-GRIP_HOLD_STEPS:] if len(grip_rows) >= GRIP_HOLD_STEPS else grip_rows
    mean_left_n = float(np.mean([r["left_normal_n"] for r in grip_tail]))
    mean_right_n = float(np.mean([r["right_normal_n"] for r in grip_tail]))
    max_lift_gain_mm = max(r["kit_z_mm"] for r in lift_rows + transit_rows) - initial_kit_z_mm
    relative_z_mm = [r["kit_z_mm"] - r["grasp_z_mm"] for r in transport_rows]
    transport_vertical_slip_mm = max(relative_z_mm) - min(relative_z_mm)
    close_start = np.array([align_rows[-1][f"kit_{axis}_mm"] for axis in "xy"])
    closing_push_mm = max(
        float(np.linalg.norm(np.array([r[f"kit_{axis}_mm"] for axis in "xy"]) - close_start)) for r in grip_rows
    )
    relative_xyz = np.array([[r[f"relative_{axis}_mm"] for axis in "xyz"] for r in transport_rows])
    transport_relative_displacement_mm = float(np.linalg.norm(relative_xyz - relative_xyz[0], axis=1).max())
    transport_relative_range_mm = np.ptp(relative_xyz, axis=0)
    aligned = align_rows[-ALIGN_STABLE_STEPS:]
    alignment_passed = len(aligned) == ALIGN_STABLE_STEPS and all(
        min(r["left_gap_mm"], r["right_gap_mm"]) >= 0
        and r["gap_difference_mm"] <= ALIGN_GAP_DIFFERENCE_MM
        and r["ee_error_mm"] <= ALIGN_EE_ERROR_MM
        for r in aligned
    )
    place_xy_error_mm = float(
        math.hypot(
            final_row["kit_x_mm"] - PLACE_XY[0] * 1000.0,
            final_row["kit_y_mm"] - PLACE_XY[1] * 1000.0,
        )
    )
    place_z_error_mm = abs(final_row["kit_z_mm"] - initial_kit_z_mm)
    pre_release_gap_mm = place_settle_rows[-1]["gap_mm"]
    release_first_step_gain_mm = release_rows[0]["gap_mm"] - pre_release_gap_mm
    post_release_force_n = max(abs(release_rows[-1]["left_normal_n"]), abs(release_rows[-1]["right_normal_n"]))
    retreat_z_gain_mm = retreat_rows[-1]["grasp_z_mm"] - release_rows[-1]["grasp_z_mm"]
    retreat_xy_drift_mm = float(
        math.hypot(
            retreat_rows[-1]["grasp_x_mm"] - PLACE_XY[0] * 1000.0,
            retreat_rows[-1]["grasp_y_mm"] - PLACE_XY[1] * 1000.0,
        )
    )
    home_return_error_mm = final_row["flange_error_mm"]
    home_rotation_error_rad = final_row["flange_rotation_error_rad"]
    total_nest_contacts = sum(int(r["nest_finger_contacts"]) for r in rows)
    resets_during_motion = final_row["position_resets"] - rows[0]["position_resets"]
    # The plate is supported during grip, so nest friction can redistribute the
    # two finger forces. Compare steady force only on the straight, level transit
    # segment, where the grasp carries the plate and the commanded speed is constant.
    cruise_speed = max((r.get("target_speed_mm_s", 0.0) for r in transit_rows), default=0.0)
    steady_transport = [
        r
        for r in transit_rows
        if "target_tcp_velocity_z_mm_s" in r
        and abs(r["target_tcp_velocity_z_mm_s"]) <= 1e-3
        and cruise_speed > 0
        and abs(r["target_speed_mm_s"] - cruise_speed) <= 1e-6
    ]
    steady_force_metrics = {}
    if len(steady_transport) >= GRIP_HOLD_STEPS:
        steady_force_metrics = {
            f"transport_steady_{side}_normal_n": float(np.mean([r[f"{side}_normal_n"] for r in steady_transport]))
            for side in ("left", "right")
        }
        steady_force_metrics["transport_steady_sample_count"] = len(steady_transport)

    checks = {
        "preclose_alignment": alignment_passed,
        "closing_horizontal_push_le_0_30mm": closing_push_mm <= 0.30,
        "bilateral_grasp_force": (mean_left_n >= 0.7 * expected_force_n and mean_right_n >= 0.7 * expected_force_n),
        "lift_clearance_ge_70mm": max_lift_gain_mm >= 70.0,
        "transit_vertical_slip_le_3mm": transport_vertical_slip_mm <= 3.0,
        "place_xy_error_le_5mm": place_xy_error_mm <= 5.0,
        "place_z_error_le_2mm": place_z_error_mm <= 2.0,
        "immediate_release_response": release_first_step_gain_mm >= 0.5,
        "clean_release": post_release_force_n <= 0.05 and release_rows[-1]["gap_mm"] >= 145.0,
        "vertical_retreat_before_home": retreat_z_gain_mm >= 70.0 and retreat_xy_drift_mm <= 5.0,
        "return_flange_position_le_0_5mm": home_return_error_mm <= HOME_POSITION_TOL_MM,
        "return_flange_rotation_le_1e_3rad": home_rotation_error_rad <= HOME_ROTATION_TOL_RAD,
        "zero_nest_finger_contacts": total_nest_contacts == 0,
        "zero_robot_table_contacts": sum(r["robot_table_contacts"] for r in rows) == 0,
        "zero_robot_nest_contacts": sum(r["robot_nest_contacts"] for r in rows) == 0,
        "no_joint_teleport_during_motion": resets_during_motion == 0,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "metrics": {
            **steady_force_metrics,
            "expected_single_finger_force_n": expected_force_n,
            "grip_steady_left_normal_n": mean_left_n,
            "grip_steady_right_normal_n": mean_right_n,
            "max_lift_gain_mm": max_lift_gain_mm,
            "transport_vertical_slip_mm": transport_vertical_slip_mm,
            "transport_relative_displacement_3d_mm": transport_relative_displacement_mm,
            "transport_relative_range_xyz_mm": transport_relative_range_mm.tolist(),
            "closing_horizontal_push_mm": closing_push_mm,
            "preclose_left_gap_mm": align_rows[-1]["left_gap_mm"],
            "preclose_right_gap_mm": align_rows[-1]["right_gap_mm"],
            "preclose_gap_difference_mm": align_rows[-1]["gap_difference_mm"],
            "preclose_ee_error_mm": align_rows[-1]["ee_error_mm"],
            "alignment_duration_s": len(align_rows) * DT,
            "grip_duration_s": len(grip_rows) * DT,
            "final_kit_xyz_mm": [final_row["kit_x_mm"], final_row["kit_y_mm"], final_row["kit_z_mm"]],
            "target_place_xyz_mm": [PLACE_XY[0] * 1000.0, PLACE_XY[1] * 1000.0, initial_kit_z_mm],
            "place_xy_error_mm": place_xy_error_mm,
            "place_z_error_mm": place_z_error_mm,
            "release_first_step_gain_mm": release_first_step_gain_mm,
            "post_release_normal_force_n": post_release_force_n,
            "retreat_z_gain_mm": retreat_z_gain_mm,
            "retreat_xy_drift_mm": retreat_xy_drift_mm,
            "home_return_error_mm": home_return_error_mm,
            "home_return_rotation_error_rad": home_rotation_error_rad,
            "home_settle_duration_s": sum(r["phase"] == "home_settle" for r in rows) * DT,
            "total_nest_finger_contacts": total_nest_contacts,
            "sample_count": len(rows),
        },
    }


def compare_substeps(first: dict, second: dict) -> dict:
    """Check numerical agreement of complete runs at two distinct substep counts."""
    s1 = first.get("substeps")
    s2 = second.get("substeps")
    if (
        isinstance(s1, bool)
        or isinstance(s2, bool)
        or not isinstance(s1, int)
        or not isinstance(s2, int)
        or s1 < 1
        or s2 < 1
        or s1 == s2
    ):
        raise ValueError("Comparison requires two distinct positive integer substep counts")
    if first.get("executor", "servo_j") != second.get("executor", "servo_j"):
        raise ValueError("Comparison settings differ: executor")
    if first.get("robot", "xarm6_1305") != second.get("robot", "xarm6_1305"):
        raise ValueError("Comparison settings differ: robot")
    for key in ("backend", "speed_mm_s", "transport_speed_mm_s", "force_percent"):
        if first[key] != second[key]:
            raise ValueError(f"Comparison settings differ: {key}")
    if first["microplate"]["sha256"] != second["microplate"]["sha256"]:
        raise ValueError("Comparison microplate assets differ")
    a, b = first["metrics"], second["metrics"]
    position_difference = float(np.linalg.norm(np.asarray(a["final_kit_xyz_mm"]) - b["final_kit_xyz_mm"]))
    force_prefix = (
        "transport_steady"
        if all(f"transport_steady_{side}_normal_n" in metrics for metrics in (a, b) for side in ("left", "right"))
        else "grip_steady"
    )
    force_difference = [
        abs(a[f"{force_prefix}_{side}_normal_n"] - b[f"{force_prefix}_{side}_normal_n"]) for side in ("left", "right")
    ]
    checks = {
        "both_complete_runs_pass": first["passed"] and second["passed"],
        "final_position_difference_le_0_50mm": position_difference <= 0.50,
        "steady_single_finger_force_difference_le_0_20n": max(force_difference) <= 0.20,
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "position_difference_mm": position_difference,
        "force_comparison_phase": "transit" if force_prefix == "transport_steady" else "grip",
        "force_difference_left_right_n": force_difference,
        "grip_force_difference_left_right_n": [
            abs(a[f"grip_steady_{side}_normal_n"] - b[f"grip_steady_{side}_normal_n"]) for side in ("left", "right")
        ],
    }


def finite_values(values) -> list[float | None]:
    return [float(value) if np.isfinite(value) else None for value in np.asarray(values).flat]


def save_trajectory_artifacts(sim: BioG2PickPlaceSimulation, base_path: Path) -> dict:
    """Save Cartesian targets independently from executor-specific joint targets and observations."""
    base_path.parent.mkdir(parents=True, exist_ok=True)
    target_path = base_path.with_suffix(".targets.json")
    joint_path = base_path.with_suffix(".joints.json")
    samples, public = [], []
    for tick in sim.cartesian_targets:
        flange_report = None
        try:
            tcp = pose_matrix(tick["target_grasp_xyz"], tick["target_grasp_quat_wxyz"])
            tcp_report = pose_report(tcp, "world")
            flange = sim.frames.tcp_to_flange(tcp)
            flange[:3, 3] -= ROBOT_BASE_POS
            flange_report = pose_report(flange, "robot_base")
        except ValueError as error:
            tcp_report = {
                "frame": "world",
                "xyz_mm": finite_values(np.asarray(tick["target_grasp_xyz"]) * 1000),
                "quaternion_wxyz": finite_values(tick["target_grasp_quat_wxyz"]),
                "invalid_pose": str(error),
            }
        common = {
            "phase": tick["phase"],
            "phase_step": tick["phase_step"],
            "tcp": tcp_report,
            "tcp_velocity_m_s": tick["target_grasp_velocity_m_s"].tolist(),
            "speed_mm_s": tick["target_speed_mm_s"],
            "gripper_target_mm": tick["gripper_target_mm"],
        }
        samples.append(common | {"target_index": tick["target_index"], "flange": flange_report})
        if tick["phase"] not in {"enter_task", "return_flange", "home_settle"}:
            public.append(common)
    public_hash = hashlib.sha256(json.dumps(public, sort_keys=True).encode()).hexdigest()
    target_path.write_text(
        json.dumps(
            {"robot": sim.runtime.model.key, "dt_s": DT, "public_tcp_sha256": public_hash, "samples": samples}, indent=2
        )
        + "\n"
    )
    joint_path.write_text(
        json.dumps(
            {
                "robot": sim.runtime.model.key,
                "executor": sim.executor,
                "joint_names": sim.arm_joint_names,
                "initial_arm_q_rad": sim.home_arm_q.tolist() if hasattr(sim, "home_arm_q") else None,
                "compiled": [
                    {"target_index": idx, "q_rad": q.tolist(), "dq_rad_s": dq.tolist()}
                    for idx, (q, dq) in enumerate(sim.joint_targets)
                ],
                "executed": sim.joint_rows,
            },
            indent=2,
        )
        + "\n"
    )
    return {"cartesian_targets": str(target_path), "joint_targets": str(joint_path), "public_tcp_sha256": public_hash}


def _summarize_gripper_phases(rows: list[dict], ticks: list[dict]) -> dict[str, dict[str, Any]]:
    phases: dict[str, dict[str, Any]] = {}
    planned_by_phase: dict[str, list[float]] = {}
    for tick in ticks:
        if (
            tick.get("is_gripper_phase")
            or tick.get("gripper_target_mm") is not None
            or (tick.get("phase") in {"grip", "release"} and tick.get("planned_gripper_mm") is not None)
        ):
            name = str(tick["phase"])
            raw_val = tick.get("planned_gripper_mm")
            if raw_val is None:
                raw_val = tick.get("gripper_target_mm")
            if raw_val is not None:
                planned_by_phase.setdefault(name, []).append(float(raw_val))
    for name, planned in planned_by_phase.items():
        phase_rows = [r for r in rows if str(r.get("phase")) == name]
        issued_targets = [float(r["commanded_gap_mm"]) for r in phase_rows if r.get("gripper_command_issued")]
        phases[name] = {
            "planned_first_mm": planned[0],
            "planned_last_mm": planned[-1],
            "planned_ticks": len(planned),
            "executed_ticks": len(phase_rows),
            "ended_early_by_feedback": len(phase_rows) < len(planned),
            "commanded_targets_mm": issued_targets,
            "issued_count": len(issued_targets),
            "initial_measured_gap_mm": float(phase_rows[0]["gap_mm"]) if phase_rows else None,
            "final_measured_gap_mm": float(phase_rows[-1]["gap_mm"]) if phase_rows else None,
        }
    return phases


def run_bio_g2_pick_place(
    *,
    backend: str = "gpu",
    robot: str = "xarm6",
    headless: bool = True,
    executor: str = "servo_cartesian",
    speed_mm_s: float = DEFAULT_PICK_PLACE_SPEED_MM_S,
    transport_speed_mm_s: float = DEFAULT_TRANSPORT_SPEED_MM_S,
    substeps: int = DEFAULT_SUBSTEPS,
    force_percent: float = 50.0,
    has_ft_sensor: bool = False,
    ft_sensor: str | None = None,
    csv_path: Path | None = None,
    summary_path: Path | None = None,
    program: Program | None = None,
) -> dict:
    """Execute the shared Bio G2 task from and back to the common base-frame flange pose."""
    bounded(speed_mm_s, MIN_SPEED_MM_S, MAX_SPEED_MM_S, "speed_mm_s")
    if executor not in EXECUTORS:
        raise ValueError(f"executor must be one of {EXECUTORS}")
    if not math.isfinite(transport_speed_mm_s) or transport_speed_mm_s <= 0:
        raise ValueError("transport_speed_mm_s must be finite and positive")
    resolved_ft_sensor: str | None = None
    if ft_sensor is not None:
        if not isinstance(ft_sensor, str) or not ft_sensor.strip():
            raise ValueError("ft_sensor must be a non-empty string or None")
        resolved_ft_sensor = ft_sensor.strip()
    resolved_has_ft_sensor = bool(has_ft_sensor or resolved_ft_sensor is not None)
    finger_force_n(force_percent)

    started = time.perf_counter()
    frames = BioG2TaskFrames.load(robot, ft_sensor=resolved_ft_sensor)
    manifest = (
        build_combo_model(robot)
        if resolved_ft_sensor is None
        else build_combo_model(robot, ft_sensor=resolved_ft_sensor)
    )
    plate_manifest = build_microplate()
    sim_kwargs: dict[str, Any] = {
        "robot": robot,
        "backend": backend,
        "headless": headless,
        "executor": executor,
        "substeps": substeps,
        "transport_speed_mm_s": transport_speed_mm_s,
        "has_ft_sensor": resolved_has_ft_sensor,
    }
    if resolved_ft_sensor is not None:
        sim_kwargs["ft_sensor"] = resolved_ft_sensor
    sim = BioG2PickPlaceSimulation(**sim_kwargs)
    try:
        phases = None if program is not None else default_phases(transport_speed_mm_s)

        ticks: list[dict] = []
        rows: list[dict] = []
        last_phase = None
        loop_started = None
        failure = None
        failure_details = None
        failed_check = None
        preparation_ik_ms = 0.0
        preparation_ik_calls = 0
        stream = None
        if csv_path is not None:
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            stream = csv_path.open("w", newline="")
        try:
            writer = None
            try:
                try:
                    ticks = sim.prepare(phases) if program is None else sim.prepare(phases, program=program)
                finally:
                    preparation_ik_ms, preparation_ik_calls = sim.ik_total_ms, sim.ik_calls
                loop_started = time.perf_counter()
                for row in execute_trajectory(sim, ticks, speed_mm_s, force_percent):
                    if stream is not None:
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    rows.append(row)
                    if row["phase"] != last_phase:
                        last_phase = row["phase"]
                        print(
                            f"[{row['time_s']:5.2f}s] phase={row['phase']:<14} "
                            f"gap={row['gap_mm']:6.2f}mm  "
                            f"plate=({row['kit_x_mm']:6.1f}, {row['kit_y_mm']:6.1f}, {row['kit_z_mm']:5.1f})mm  "
                            f"normal L/R={row['left_normal_n']:5.2f}/{row['right_normal_n']:5.2f}N",
                            flush=True,
                        )
            except (IKExecutionError, AlignmentError, GripTimeoutError, HomePoseError) as error:
                failure = str(error)
                failed_check = (
                    "ik_solution_valid"
                    if isinstance(error, IKExecutionError)
                    else "preclose_alignment"
                    if isinstance(error, AlignmentError)
                    else "home_flange_pose_valid"
                    if isinstance(error, HomePoseError)
                    else "grip_force_hold"
                )
                failure_details = {
                    "type": type(error).__name__,
                    "stage": "preparation" if loop_started is None else "execution",
                    **(error.report if isinstance(error, IKExecutionError) else {"reason": str(error)}),
                }
                print(f"FAIL {failure}", flush=True)
        finally:
            if stream is not None:
                stream.close()

        loop_wall_s = time.perf_counter() - loop_started if loop_started is not None else 0.0
        evaluation = (
            evaluate_run(rows, force_percent=force_percent)
            if failure is None
            else {
                "passed": False,
                "checks": {failed_check: False},
                "metrics": {"sample_count": len(rows)},
            }
        )
        if failure is None:
            evaluation["checks"].update(
                {
                    "initial_flange_position_le_0_5mm": sim.initial_pose["flange_position_error_mm"]
                    <= HOME_POSITION_TOL_MM,
                    "initial_flange_rotation_le_1e_3rad": sim.initial_pose["flange_rotation_error_rad"]
                    <= HOME_ROTATION_TOL_RAD,
                }
            )
            evaluation["passed"] = all(evaluation["checks"].values())
            if not evaluation["passed"]:
                failed = [name for name, passed in evaluation["checks"].items() if not passed]
                failure = f"Physical acceptance failed: {', '.join(failed)}"
                failure_details = {"type": "AcceptanceError", "stage": "evaluation", "failed_checks": failed}
        default_sim_rate_hz = resolve_firmware_control_rate_hz(has_ft_sensor=resolved_has_ft_sensor)
        default_sim_dt = 1.0 / default_sim_rate_hz
        default_timeconst_s = max(0.005, 2.0 * (default_sim_dt / max(1, substeps)))
        summary = {
            "passed": evaluation["passed"],
            "backend": backend,
            "headless": headless,
            "executor": sim.executor,
            "robot": frames.runtime.model.key,
            "ft_sensor": resolved_ft_sensor,
            "flange_link": frames.runtime.arm.ee_link,
            "home_flange_target": pose_report(frames.home_flange(), "robot_base"),
            "task_start_tcp_target": pose_report(pose_matrix(TASK_START_TCP_WORLD_M, DOWN_QUAT_WXYZ), "world"),
            "home_tcp_target": pose_report(frames.flange_to_tcp_pose(frames.home_flange(ROBOT_BASE_POS)), "world"),
            "robot_base_world_xyz_m": list(ROBOT_BASE_POS),
            "flange_to_tcp": pose_report(frames.flange_to_tcp, "flange"),
            "initial_pose": sim.initial_pose,
            "final_pose": sim.measured_pose() if sim.initial_pose is not None else None,
            "speed_mm_s": speed_mm_s,
            "transport_speed_mm_s": transport_speed_mm_s,
            "substeps": substeps,
            "dt_s": DT,
            "task_rate_hz": 1.0 / DT,
            "sim_rate_hz": getattr(sim, "sim_rate_hz", default_sim_rate_hz),
            "sim_dt_s": getattr(sim, "sim_dt", default_sim_dt),
            "constraint_timeconst_s": getattr(sim, "constraint_timeconst_s", default_timeconst_s),
            "constraint_tolerance": CONSTRAINT_TOLERANCE,
            "constraint_max_iterations": CONSTRAINT_ITERATIONS,
            "contact_sol_params": list(CONTACT_SOL_PARAMS),
            "mimic_sol_params": list(PICK_PLACE_MIMIC_SOL_PARAMS),
            "viewer_refresh_hz": 30,
            "force_percent": force_percent,
            "elapsed_wall_s": time.perf_counter() - started,
            "loop_wall_s": loop_wall_s,
            "ms_per_step": (loop_wall_s * 1000.0) / max(len(rows), 1),
            "compute_ms_per_step": float(np.mean([r["compute_ms"] for r in rows])) if rows else None,
            "max_compute_ms": max((r["compute_ms"] for r in rows), default=None),
            "steps_over_20ms": sum(r["compute_ms"] > DT * 1000.0 for r in rows),
            "preparation_ik_ms": preparation_ik_ms,
            "preparation_ik_calls": preparation_ik_calls,
            "runtime_ik_total_ms": sim.ik_total_ms - preparation_ik_ms,
            "runtime_ik_calls": sim.ik_calls - preparation_ik_calls,
            "ik_ms_per_step": float(np.mean([r["ik_ms"] for r in rows])) if rows else None,
            "max_ik_ms": max((r["ik_ms"] for r in rows), default=None),
            "max_ee_error_mm": max((r["ee_error_mm"] for r in rows), default=None),
            "rms_ee_error_mm": float(np.sqrt(np.mean([r["ee_error_mm"] ** 2 for r in rows]))) if rows else None,
            "max_ee_rotation_error_rad": max((r["ee_rotation_error_rad"] for r in rows), default=None),
            "realtime_factor": len(rows) * DT / max(loop_wall_s, 1e-9),
            "failure": failure,
            "failure_details": failure_details,
            "combo_model": manifest,
            "microplate": plate_manifest,
            "max_ik_position_error_mm": sim.max_ik_position_error_m * 1000.0,
            "max_ik_rotation_error_rad": sim.max_ik_rotation_error_rad,
            "servo_parameters": asdict(sim.parameters),
            "executed_program_sha256": program_sha256(program) if program is not None else None,
            "gripper_phases": _summarize_gripper_phases(rows, ticks),
            "checks": evaluation["checks"],
            "metrics": evaluation["metrics"],
        }
        artifact_base = summary_path or csv_path
        if artifact_base is not None:
            summary["trajectory_files"] = save_trajectory_artifacts(sim, artifact_base)
        if summary_path is not None:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary
    finally:
        close = getattr(sim, "close", None)
        if callable(close):
            close()


@dataclass(frozen=True)
class BioG2SimContext:
    """Execution context passed through ``execute_sim`` / ``replay_sim`` for Bio G2."""

    backend: str = "gpu"
    headless: bool = True
    preflight_sha256: str | None = None
    has_ft_sensor: bool = False
    ft_sensor: str | None = None


def bio_g2_safety_config(
    base_config: ResolvedRuntimeConfig,
    *,
    transport_speed_mm_s: float = DEFAULT_TRANSPORT_SPEED_MM_S,
) -> ResolvedRuntimeConfig:
    """Derive tightly bounded runtime motion and collision limits for Bio G2 without touching YAMLs."""
    speed_mm_s = float(transport_speed_mm_s)
    if not math.isfinite(speed_mm_s) or speed_mm_s <= 0.0:
        raise ValueError("transport_speed_mm_s must be finite and positive")
    scale = max(1.0, speed_mm_s / DEFAULT_TRANSPORT_SPEED_MM_S)
    motion = replace(
        base_config.motion,
        joint_speed_rad_s=max(base_config.motion.joint_speed_rad_s, 2.0 * scale),
        joint_acceleration_rad_s2=max(base_config.motion.joint_acceleration_rad_s2, 50.0 * scale * scale),
        cartesian_speed_m_s=max(base_config.motion.cartesian_speed_m_s, 0.35 * scale),
        cartesian_acceleration_m_s2=max(base_config.motion.cartesian_acceleration_m_s2, 14.0 * scale * scale),
    )
    safety = replace(base_config.safety, min_collision_distance_m=0.0005)
    updated = replace(base_config, motion=motion, safety=safety)
    return replace(updated, sha256=config_sha256(runtime_config_dict(updated, include_provenance=False)))


def _wxyz_to_xyzw(quat_wxyz: Any) -> np.ndarray:
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def _xyzw_to_wxyz(quat_xyzw: Any) -> np.ndarray:
    q = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def ticks_from_bio_g2_program(
    frames: BioG2TaskFrames,
    program: Program,
    *,
    arm_controller: Any | None = None,
) -> tuple[list[dict], np.ndarray, float, list[tuple[np.ndarray, np.ndarray]] | None]:
    """Reconstruct exact replay ticks (and optional joint stream) from an approved :class:`Program`."""
    if not program.segments:
        raise ValueError("Bio G2 program must contain at least one segment")
    rate = float(program.rate)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("Bio G2 program rate must be finite and positive")
    dt = 1.0 / rate
    base_pos = np.asarray(ROBOT_BASE_POS, dtype=np.float64)

    arm_ctrl = arm_controller

    def _get_arm_ctrl() -> Any:
        nonlocal arm_ctrl
        if arm_ctrl is None:
            arm_ctrl = ArmController.from_robot(
                frames.runtime.model.key,
                urdf_path=frames.urdf_path,
                check_torque_limits=False,
            )
        return arm_ctrl

    segments = list(program.segments)
    home_arm_q: np.ndarray | None = None
    if segments[0].kind == "movej" and segments[0].label == "start" and float(segments[0].duration) == 0.0:
        start_samples, _ = segments[0].samples(rate)
        home_arm_q = np.asarray(start_samples[0], dtype=np.float64).copy()
        segments = segments[1:]
    if home_arm_q is None:
        home_xyz_base, home_quat_wxyz = pose_components(frames.home_flange())
        home_pose_7 = np.concatenate((home_xyz_base, _wxyz_to_xyzw(home_quat_wxyz)))
        home_arm_q = np.asarray(_get_arm_ctrl().inverse(home_pose_7, frames.ik_seed), dtype=np.float64).reshape(-1)

    initial_gap_mm = 150.0
    for seg in segments:
        if seg.kind == "gripper":
            if seg.gap_start is not None:
                initial_gap_mm = float(seg.gap_start) * 1000.0
            else:
                g0, _ = seg.samples(rate)
                initial_gap_mm = float(g0[0, 0]) * 1000.0
            break

    blocks: list[list[Segment]] = []
    idx = 0
    while idx < len(segments):
        seg = segments[idx]
        if seg.kind == "gripper":
            blocks.append([seg])
            idx += 1
            continue
        if seg.label in TRANSPORT_PHASE_NAMES:
            group = [seg]
            idx += 1
            while (
                idx < len(segments) and segments[idx].kind == seg.kind and segments[idx].label in TRANSPORT_PHASE_NAMES
            ):
                group.append(segments[idx])
                idx += 1
            blocks.append(group)
            continue
        blocks.append([seg])
        idx += 1

    current_tcp_xyz, current_tcp_quat_wxyz = pose_components(
        frames.flange_to_tcp_pose(frames.home_flange(ROBOT_BASE_POS))
    )
    current_planned_gap_mm = initial_gap_mm
    last_commanded_gap_mm = initial_gap_mm
    last_q = home_arm_q.copy()
    joint_targets: list[tuple[np.ndarray, np.ndarray]] | None = []
    ticks: list[dict] = []

    for motion_block, block in enumerate(blocks):
        if len(block) == 1 and block[0].kind == "gripper":
            seg = block[0]
            gaps_m, count = seg.samples(rate)
            phase_name = seg.label or "gripper"
            for phase_step in range(count):
                planned_mm = float(gaps_m[phase_step, 0]) * 1000.0
                current_planned_gap_mm = planned_mm
                issue_cmd = (phase_step == 0) or (abs(planned_mm - last_commanded_gap_mm) > 1e-6)
                if issue_cmd:
                    last_commanded_gap_mm = planned_mm
                ticks.append(
                    {
                        "phase": phase_name,
                        "phase_step": phase_step,
                        "motion_block": motion_block,
                        "block_step": phase_step,
                        "block_steps": count,
                        "stationary": True,
                        "target_grasp_xyz": current_tcp_xyz.copy(),
                        "target_grasp_quat_wxyz": current_tcp_quat_wxyz.copy(),
                        "target_grasp_velocity_m_s": np.zeros(3, dtype=np.float64),
                        "gripper_target_mm": planned_mm if issue_cmd else None,
                        "planned_gripper_mm": planned_mm,
                        "is_gripper_phase": True,
                        "target_speed_mm_s": 0.0,
                    }
                )
                if joint_targets is not None:
                    joint_targets.append((last_q.copy(), np.zeros_like(last_q)))
            continue

        entries: list[tuple[str, int, np.ndarray, np.ndarray]] = []
        q_rows: list[np.ndarray] = []
        for seg in block:
            phase_name = seg.label or seg.kind
            arr, _ = seg.samples(rate)
            if seg.kind == "movel":
                joint_targets = None
                for phase_step, row in enumerate(arr):
                    xyz_base = np.asarray(row[:3], dtype=np.float64)
                    if arr.shape[1] == 7:
                        quat_xyzw = np.asarray(row[3:7], dtype=np.float64)
                        quat_xyzw = quat_xyzw / np.linalg.norm(quat_xyzw)
                    else:
                        quat_xyzw = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                    flange_world = pose_matrix(xyz_base + base_pos, _xyzw_to_wxyz(quat_xyzw))
                    g_xyz, g_quat = pose_components(frames.flange_to_tcp_pose(flange_world))
                    entries.append((phase_name, phase_step, g_xyz, g_quat))
            elif seg.kind == "movej":
                ctrl = _get_arm_ctrl()
                for phase_step, q_row in enumerate(arr):
                    q_vec = np.asarray(q_row, dtype=np.float64).reshape(-1)
                    fk = np.asarray(ctrl.forward(q_vec), dtype=np.float64).reshape(-1)
                    flange_world = pose_matrix(fk[:3] + base_pos, _xyzw_to_wxyz(fk[3:7]))
                    g_xyz, g_quat = pose_components(frames.flange_to_tcp_pose(flange_world))
                    entries.append((phase_name, phase_step, g_xyz, g_quat))
                    q_rows.append(q_vec.copy())
            else:
                raise ValueError(f"unsupported Bio G2 segment kind: {seg.kind}")

        xyz_block = np.stack([item[2] for item in entries])
        quat_block = np.stack([item[3] for item in entries])
        max_pos_delta = float(np.max(np.linalg.norm(xyz_block - current_tcp_xyz, axis=1)))
        max_rot_delta = max(rotation_error_rad(q_wxyz, current_tcp_quat_wxyz) for q_wxyz in quat_block)
        stationary = max_pos_delta < 1e-7 and max_rot_delta < 1e-6

        velocity = np.zeros_like(xyz_block)
        if not stationary and len(entries) > 1:
            velocity = np.gradient(np.vstack((current_tcp_xyz, xyz_block)), dt, axis=0)[1:]
            velocity[[0, -1]] = 0.0

        dq_block: np.ndarray | None = None
        if joint_targets is not None and len(q_rows) == len(entries):
            q_arr = np.stack(q_rows)
            dq_block = np.zeros_like(q_arr)
            if not stationary and len(q_arr) > 1:
                for step_i in range(1, len(q_arr) - 1):
                    dq_block[step_i] = (q_arr[step_i + 1] - q_arr[step_i - 1]) / (2.0 * dt)
            last_q = q_arr[-1].copy()

        for step_i, (phase_name, phase_step, g_xyz, g_quat) in enumerate(entries):
            ticks.append(
                {
                    "phase": phase_name,
                    "phase_step": phase_step,
                    "motion_block": motion_block,
                    "block_step": step_i,
                    "block_steps": len(entries),
                    "stationary": stationary,
                    "target_grasp_xyz": g_xyz,
                    "target_grasp_quat_wxyz": g_quat,
                    "target_grasp_velocity_m_s": velocity[step_i],
                    "gripper_target_mm": None,
                    "planned_gripper_mm": current_planned_gap_mm,
                    "target_speed_mm_s": float(np.linalg.norm(velocity[step_i]) * 1000.0),
                }
            )
            if joint_targets is not None and dq_block is not None:
                joint_targets.append((q_rows[step_i], dq_block[step_i]))

        current_tcp_xyz = xyz_block[-1].copy()
        current_tcp_quat_wxyz = quat_block[-1].copy()

    for target_idx, tick in enumerate(ticks):
        tick["target_index"] = target_idx
    return ticks, home_arm_q, initial_gap_mm, joint_targets


def build_bio_g2_program(
    frames: BioG2TaskFrames,
    phases: tuple[PhaseSpec, ...] | None = None,
    *,
    executor: str = "servo_cartesian",
    transport_speed_mm_s: float = DEFAULT_TRANSPORT_SPEED_MM_S,
    speed_mm_s: float = DEFAULT_PICK_PLACE_SPEED_MM_S,
    force_percent: float = 50.0,
    kinematics: Any | None = None,
    substeps: int = DEFAULT_SUBSTEPS,
) -> Program:
    """Build a :class:`Program` representing the Bio G2 microplate workstation task."""
    if executor not in EXECUTORS:
        raise ValueError(f"executor must be one of {EXECUTORS}")
    resolved_phases = default_phases(transport_speed_mm_s) if phases is None else phases
    arm_ctrl = (
        kinematics
        if kinematics is not None
        else ArmController.from_robot(frames.runtime.model.key, urdf_path=frames.urdf_path, check_torque_limits=False)
    )
    home_xyz_base, home_quat_wxyz = pose_components(frames.home_flange())
    home_pose_7 = np.concatenate((home_xyz_base, _wxyz_to_xyzw(home_quat_wxyz)))
    q_home = np.asarray(arm_ctrl.inverse(home_pose_7, frames.ik_seed), dtype=np.float64).reshape(-1)
    rate_hz = 1.0 / DT
    segments: list[Segment] = [
        Segment(
            kind="movej",
            duration=0.0,
            v_max=0.0,
            a_max=0.0,
            label="start",
            q_start=q_home.copy(),
            q_end=q_home.copy(),
            q_samples=q_home[None, :].copy(),
            samples_count=1,
        )
    ]

    ticks = sample_task_trajectory(frames, resolved_phases, transport_speed_mm_s)
    current_gap_m = 0.150
    seed_q = q_home.copy()
    base_pos = np.asarray(ROBOT_BASE_POS, dtype=np.float64)
    flange_to_tcp_inv = np.linalg.inv(frames.flange_to_tcp)

    for phase_name, raw_group in groupby(ticks, key=lambda item: str(item["phase"])):
        group = list(raw_group)
        first_target = group[0]["gripper_target_mm"]
        if (
            first_target is not None
            and all(bool(item["stationary"]) for item in group)
            and abs(float(first_target) / 1000.0 - current_gap_m) > 1e-9
        ):
            target_gap_m = float(first_target) / 1000.0
            duration_s = len(group) * DT
            segments.append(
                Segment(
                    kind="gripper",
                    duration=duration_s,
                    v_max=abs(target_gap_m - current_gap_m) / max(duration_s, DT),
                    a_max=0.0,
                    label=phase_name,
                    gap_start=current_gap_m,
                    gap_end=target_gap_m,
                    gap_samples=np.full((len(group), 1), target_gap_m, dtype=np.float64),
                    samples_count=len(group),
                )
            )
            current_gap_m = target_gap_m
            continue

        poses = np.empty((len(group), 7), dtype=np.float64)
        for idx, tick in enumerate(group):
            xyz = np.asarray(tick["target_grasp_xyz"], dtype=np.float64)
            quat_wxyz = np.asarray(tick["target_grasp_quat_wxyz"], dtype=np.float64)
            if (
                xyz.shape != (3,)
                or quat_wxyz.shape != (4,)
                or not np.all(np.isfinite(np.r_[xyz, quat_wxyz]))
                or np.linalg.norm(quat_wxyz) < 1e-12
            ):
                poses[idx] = np.concatenate((xyz - base_pos, _wxyz_to_xyzw(quat_wxyz)))
                continue
            flange_world = pose_matrix(xyz, quat_wxyz) @ flange_to_tcp_inv
            flange_xyz_base, flange_quat_wxyz = pose_components(flange_world)
            poses[idx, :3] = flange_xyz_base - base_pos
            poses[idx, 3:] = _wxyz_to_xyzw(flange_quat_wxyz)

        deltas = np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1) if len(poses) > 1 else np.zeros(1)
        v_lin = float(np.max(deltas) / DT) if np.all(np.isfinite(deltas)) else 0.0
        a_lin = float(transport_speed_mm_s / 1000.0)
        p_start = poses[0, :3].copy()
        p_end = poses[-1, :3].copy()

        if executor == "servo_j" and np.all(np.isfinite(poses)):
            solved_q: list[np.ndarray] = []
            candidate_seed = seed_q.copy()
            ik_ok = True
            for pose in poses:
                try:
                    q_sol = np.asarray(arm_ctrl.inverse(pose, candidate_seed), dtype=np.float64).reshape(-1)
                except Exception:
                    ik_ok = False
                    break
                solved_q.append(q_sol)
                candidate_seed = q_sol
            if ik_ok:
                q_arr = np.stack(solved_q)
                dq = np.abs(np.diff(q_arr, axis=0)) / DT if len(q_arr) > 1 else np.zeros((1, len(seed_q)))
                segments.append(
                    Segment(
                        kind="movej",
                        duration=len(q_arr) * DT,
                        v_max=float(np.max(dq)),
                        a_max=0.0,
                        label=phase_name,
                        q_start=seed_q.copy(),
                        q_end=q_arr[-1].copy(),
                        q_samples=q_arr,
                        samples_count=len(q_arr),
                    )
                )
                seed_q = q_arr[-1].copy()
                continue

        segments.append(
            Segment(
                kind="movel",
                duration=len(poses) * DT,
                v_max=v_lin,
                a_max=a_lin,
                label=phase_name,
                pose_start=p_start,
                pose_end=p_end,
                pose_samples=poses,
                samples_count=len(poses),
            )
        )

    return Program(
        segments=segments,
        rate=rate_hz,
        robot_key=frames.runtime.model.key,
        metadata={
            "task": "bio_g2_microplate",
            "robot": frames.runtime.model.key,
            "robot_name": frames.runtime.model.robot_name,
            "ft_sensor": frames.ft_sensor,
            "executor": executor,
            "speed_mm_s": float(speed_mm_s),
            "transport_speed_mm_s": float(transport_speed_mm_s),
            "substeps": int(substeps),
            "force_percent": float(force_percent),
        },
    )


def replay_bio_g2(
    program: Program,
    ctx: BioG2SimContext | Any,
    *,
    csv_path: object | None = None,
    sim_report_path: object | None = None,
) -> Any:
    """Execute an approved Bio G2 microplate :class:`Program` through the Bio G2 physics simulator."""
    from ufactory.trajectory.sim_executor import SimReport

    meta = program.metadata
    robot_name = str(meta.get("robot_name") or "xarm6")
    executor = str(meta.get("executor") or "servo_cartesian")
    speed_mm_s = float(meta.get("speed_mm_s", DEFAULT_PICK_PLACE_SPEED_MM_S))  # type: ignore[arg-type]
    transport_speed_mm_s = float(meta.get("transport_speed_mm_s", DEFAULT_TRANSPORT_SPEED_MM_S))  # type: ignore[arg-type]
    substeps = int(meta.get("substeps", DEFAULT_SUBSTEPS))  # type: ignore[call-overload]
    force_percent = float(meta.get("force_percent", 50.0))  # type: ignore[arg-type]
    backend = str(getattr(ctx, "backend", "gpu"))
    headless = bool(getattr(ctx, "headless", True))
    raw_ft_sensor = getattr(ctx, "ft_sensor", None)
    if raw_ft_sensor is None:
        raw_ft_sensor = meta.get("ft_sensor")
    ft_sensor = str(raw_ft_sensor).strip() if raw_ft_sensor is not None else None
    if ft_sensor == "":
        ft_sensor = None
    has_ft_sensor = bool(getattr(ctx, "has_ft_sensor", False) or ft_sensor is not None)
    preflight_sha256 = getattr(ctx, "preflight_sha256", None)
    actual_sha256 = program_sha256(program)
    if preflight_sha256 is not None and actual_sha256 != str(preflight_sha256):
        raise ExecutionRejected("Bio G2 program changed after preflight")

    resolved_csv = Path(csv_path) if csv_path is not None else None  # type: ignore[arg-type]
    resolved_report = Path(sim_report_path) if sim_report_path is not None else None  # type: ignore[arg-type]

    run_kwargs: dict[str, Any] = {
        "backend": backend,
        "robot": robot_name,
        "headless": headless,
        "executor": executor,
        "speed_mm_s": speed_mm_s,
        "transport_speed_mm_s": transport_speed_mm_s,
        "substeps": substeps,
        "force_percent": force_percent,
        "has_ft_sensor": has_ft_sensor,
        "csv_path": resolved_csv,
        "summary_path": resolved_report,
        "program": program,
    }
    if ft_sensor is not None:
        run_kwargs["ft_sensor"] = ft_sensor
    summary = run_bio_g2_pick_place(**run_kwargs)
    summary["executed_program_sha256"] = actual_sha256
    if preflight_sha256 is not None:
        summary["preflight_program_sha256"] = str(preflight_sha256)
    if resolved_report is not None:
        resolved_report.parent.mkdir(parents=True, exist_ok=True)
        resolved_report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    metrics = summary.get("metrics", {})
    place_xy_err = metrics.get("place_xy_error_mm")
    home_drift = metrics.get("home_return_error_mm")
    passed = bool(summary.get("passed", False))
    return SimReport(
        place_error_mm=float(place_xy_err) if place_xy_err is not None else float("nan"),
        home_drift_mm=float(home_drift) if home_drift is not None else float("nan"),
        total_ticks=int(metrics.get("sample_count", program.total_ticks)),
        completed=passed,
        timing_passed=passed,
        transport_passed=passed,
        failure_reason=summary.get("failure"),
        physics_profile="bio_g2_microplate",
        acceptance=dict(summary),
        record_paths=dict(summary.get("trajectory_files", {})),
    )

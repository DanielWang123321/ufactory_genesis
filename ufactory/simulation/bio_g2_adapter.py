"""Genesis integration, symmetric split-drive servo adapter, and grasp geometry for Bio Gripper G2."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from ufactory.simulation.bio_g2_controller import (
    DEFAULT_SERVO_PARAMETERS,
    BioG2ControlOutput,
    BioGripperG2Controller,
    ServoParameters,
)
from ufactory.simulation.bio_g2_model import (
    BIO_G2_DT,
    GRASP_OFFSET_IN_BASE_LINK,
    LEFT_JOINT,
    RIGHT_JOINT,
    BioGripperG2Model,
    gap_to_q,
)
from ufactory.simulation.gripper_protocol import (
    GripperSetpointCommand,
    GripperSimCapabilities,
    GripperSimCommand,
    GripperSimSample,
    sim_capabilities_for,
)

DT = BIO_G2_DT
# Genesis solver tuple: (timeconst, dampratio, dmin, dmax, width, mid, power)
BIO_G2_CONTACT_SOL_PARAMS: tuple[float, ...] = (0.005, 1.0, 0.99, 0.99, 0.001, 0.5, 2.0)
BIO_G2_MIMIC_SOL_PARAMS: tuple[float, ...] = (0.005, 1.0, 0.95, 0.98, 0.001, 0.5, 2.0)
BIO_G2_PICK_PLACE_MIMIC_SOL_PARAMS: tuple[float, ...] = (0.005, 1.0, 0.95, 0.98, 0.001, 0.5, 2.0)

CONTACT_SOL_PARAMS = list(BIO_G2_CONTACT_SOL_PARAMS)
MIMIC_SOL_PARAMS = list(BIO_G2_MIMIC_SOL_PARAMS)
PICK_PLACE_MIMIC_SOL_PARAMS = list(BIO_G2_PICK_PLACE_MIMIC_SOL_PARAMS)

BIO_G2_MIMIC_EQUALITY_NAMES = frozenset(
    {
        "mimic_bio_gripper_g2_left_finger_joint_to_bio_gripper_g2_right_finger_joint",
    }
)

DOWN_QUAT_WXYZ = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "cpu"):
        return value.cpu().numpy()
    return np.asarray(value)


def configure_bio_g2_mimic_constraints(
    robot: Any,
    *,
    sol_params: tuple[float, ...] | list[float] = BIO_G2_MIMIC_SOL_PARAMS,
    contact_sol_params: tuple[float, ...] | list[float] | None = BIO_G2_CONTACT_SOL_PARAMS,
) -> int:
    """Configure mimic equality and optional gripper link contact solver parameters."""
    sol = np.asarray(sol_params, dtype=np.float64)
    count = 0
    for equality in getattr(robot, "equalities", ()):
        name = str(getattr(equality, "name", ""))
        if name in BIO_G2_MIMIC_EQUALITY_NAMES or "bio_gripper_g2" in name or not name:
            equality.set_sol_params(sol)
            count += 1
    if contact_sol_params is not None:
        c_sol = np.asarray(contact_sol_params, dtype=np.float64)
        for link in getattr(robot, "links", ()):
            if str(getattr(link, "name", "")).split("/")[-1].startswith("bio_gripper_g2_"):
                for geom in getattr(link, "geoms", ()):
                    geom.set_sol_params(c_sol)
    return count


def _resolve_joint(robot: Any, name: str) -> Any:
    joint_map = {j.name.split("/")[-1]: j for j in getattr(robot, "joints", ())}
    if name in joint_map:
        return joint_map[name]
    return robot.get_joint(name)


def configure_bio_g2_drive(
    robot: Any,
    parameters: ServoParameters = DEFAULT_SERVO_PARAMETERS,
    *,
    damping: float = 0.0,
    frictionloss: float = 0.0,
    armature: float = 0.0,
) -> tuple[list[int], list[int]]:
    """Configure symmetric split-drive PD actuation across right and left fingers with mimic sync."""
    right_idx = int(_resolve_joint(robot, RIGHT_JOINT).dofs_idx_local[0])
    left_idx = int(_resolve_joint(robot, LEFT_JOINT).dofs_idx_local[0])
    indices = [right_idx, left_idx]
    half_kp = 0.5 * float(parameters.kp_n_m)
    half_kv = 0.5 * float(parameters.kv_n_s_m)
    robot.set_dofs_kp([half_kp, half_kp], indices)
    robot.set_dofs_kv([half_kv, half_kv], indices)
    robot.set_dofs_damping([damping, damping], indices)
    robot.set_dofs_frictionloss([frictionloss, frictionloss], indices)
    if hasattr(robot, "set_dofs_armature"):
        robot.set_dofs_armature([armature, armature], indices)
    return list(indices), indices


class BioG2GenesisAdapter:
    """Low-level Genesis adapter for Bio Gripper G2 symmetric split-drive servo."""

    def __init__(self, entity: Any, parameters: ServoParameters = DEFAULT_SERVO_PARAMETERS) -> None:
        self.entity, self.parameters = entity, parameters
        drive_idx, indices = configure_bio_g2_drive(entity, parameters)
        self.right = indices[0]
        self.left = indices[1]
        self.indices = indices
        self.drive_idx = drive_idx
        self.position_resets = 0
        self.last_servo = (gap_to_q(150.0), 0.0)
        self._fallback_q = (gap_to_q(150.0), -gap_to_q(150.0))

    def state(self) -> tuple[float, float, float, float]:
        if not hasattr(self.entity, "get_dofs_position"):
            return self._fallback_q[0], 0.0, self._fallback_q[1], 0.0
        q = to_numpy(self.entity.get_dofs_position(self.indices)).reshape(-1)
        v = to_numpy(self.entity.get_dofs_velocity(self.indices)).reshape(-1)
        return float(q[0]), float(v[0]), float(q[1]), float(v[1])

    def set_force_limit(self, limit_n: float) -> None:
        finger_limit = 0.5 * float(limit_n)
        self.entity.set_dofs_force_range([-finger_limit, -finger_limit], [finger_limit, finger_limit], self.indices)

    def servo(self, position_m: float, velocity_m_s: float) -> None:
        pos = float(position_m)
        vel = float(velocity_m_s)
        self.last_servo = (pos, vel)
        self._fallback_q = (pos, -pos)
        if hasattr(self.entity, "control_dofs_position_velocity"):
            self.entity.control_dofs_position_velocity([pos, -pos], [vel, -vel], self.indices)
        elif hasattr(self.entity, "control_dofs_position"):
            self.entity.control_dofs_position([pos, -pos], self.indices)

    def initialize(self, q_m: float) -> None:
        self.position_resets += 1
        self._fallback_q = (float(q_m), -float(q_m))
        self.entity.set_dofs_position([q_m, -q_m], self.indices)
        if hasattr(self.entity, "set_dofs_velocity"):
            self.entity.set_dofs_velocity([0.0, 0.0], self.indices)

    def drive_force(self) -> tuple[float, float]:
        values = to_numpy(self.entity.get_dofs_control_force(self.indices)).reshape(-1)
        return float(values[0]), float(values[1])


GenesisAdapter = BioG2GenesisAdapter


class BioG2GenesisController:
    """High-level single-environment Bio Gripper G2 controller aligned with G2GenesisController."""

    def __init__(
        self,
        robot: Any,
        *,
        initial_position_mm: float = 150.0,
        parameters: ServoParameters = DEFAULT_SERVO_PARAMETERS,
    ) -> None:
        self.robot = robot
        self.model = BioGripperG2Model.load()
        self.adapter = BioG2GenesisAdapter(robot, parameters)
        self.controller = BioGripperG2Controller(self.adapter, parameters)
        self.drive_idx = list(self.adapter.indices)
        self.all_dof_idx = list(self.adapter.indices)
        self.output: BioG2ControlOutput | None = None
        self.reset(initial_position_mm)

    @property
    def capabilities(self) -> GripperSimCapabilities:
        """Static lead-screw parallel simulation capability descriptor."""
        return sim_capabilities_for("bio_gripper_g2")

    def gap_mm(self) -> float:
        return float(self.controller.telemetry()["gap_mm"])

    def reset(self, position_mm: float | GripperSimCommand | None = 150.0) -> None:
        if position_mm is None:
            gap_mm = 150.0
        elif isinstance(position_mm, GripperSetpointCommand):
            gap_mm = float(position_mm.gap_mm)
        elif isinstance(position_mm, (int, float)) and not isinstance(position_mm, bool):
            gap_mm = float(position_mm)
        else:
            raise TypeError(
                "BioG2GenesisController.reset expects gap_mm or GripperSetpointCommand "
                f"(ContinuousGripperCommand), got {type(position_mm).__name__}"
            )
        self.controller.reset(gap_mm)
        self.output = None

    def send_command(self, cmd: GripperSimCommand) -> None:
        if not isinstance(cmd, GripperSetpointCommand):
            raise TypeError(
                f"{type(self).__name__} requires GripperSetpointCommand (ContinuousGripperCommand), "
                f"got {type(cmd).__name__}"
            )
        # Route through self.command so fault-injection tests monkeypatching .command() continue working.
        self.command(
            cmd.gap_mm,
            speed_percent=cmd.speed_percent,
            force_percent=cmd.force_percent,
            speed_mm_s=cmd.speed_mm_s,
        )

    def command(
        self,
        position_mm: float,
        speed_percent: float | None = None,
        force_percent: float = 50.0,
        *,
        speed_mm_s: float | None = None,
        speed_rpm: float | None = None,
    ) -> None:
        self.controller.command(
            position_mm,
            speed_mm_s=speed_mm_s,
            force_percent=force_percent,
            speed_percent=speed_percent,
            speed_rpm=speed_rpm,
        )

    def pause(self) -> None:
        self.controller.pause()

    def resume(self) -> None:
        self.controller.resume()

    def apply(self, dt: float = BIO_G2_DT) -> BioG2ControlOutput:
        self.output = self.controller.apply(dt)
        return self.output

    def telemetry(self) -> dict:
        return self.controller.telemetry()

    def sample_state(self) -> GripperSimSample:
        """Read current simulated Bio G2 gap and servo telemetry."""
        telemetry = self.telemetry()
        return GripperSimSample(
            actuation_kind=self.capabilities.actuation_kind,
            gap_mm=float(telemetry["gap_mm"]),
            extra=telemetry,
        )


def quaternion_rotation(quat: Any) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def axis_rotation(axis: Any, angle: float) -> np.ndarray:
    vec = np.asarray(axis, dtype=np.float64)
    vec = vec / np.linalg.norm(vec)
    x, y, z = vec
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def origin_transform(node: ET.Element | None) -> np.ndarray:
    result = np.eye(4, dtype=np.float64)
    if node is not None:
        result[:3, 3] = np.fromstring(node.get("xyz", "0 0 0"), sep=" ")
        roll, pitch, yaw = np.fromstring(node.get("rpy", "0 0 0"), sep=" ")
        result[:3, :3] = (
            axis_rotation([0, 0, 1], yaw) @ axis_rotation([0, 1, 0], pitch) @ axis_rotation([1, 0, 0], roll)
        )
    return result


def collision_gripping_planes(path: str | Path) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Read the retained planar rod faces in each finger link frame."""
    import trimesh

    urdf_path = Path(path)
    root = ET.parse(urdf_path).getroot()
    planes = []
    for side, direction in (("left", 1.0), ("right", -1.0)):
        collision = root.find(f"link[@name='bio_gripper_g2_{side}_finger']/collision")
        mesh = collision.find("geometry/mesh")
        vertices = trimesh.load((urdf_path.parent / mesh.get("filename")).resolve(), force="mesh").vertices.copy()
        vertices *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
        transform = origin_transform(collision.find("origin"))
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
        extreme = vertices[:, 1].max() if direction > 0 else vertices[:, 1].min()
        face = vertices[np.abs(vertices[:, 1] - extreme) < 1e-8]
        if len(face) < 3:
            raise ValueError(f"Missing planar collision gripping face: {side}")
        planes.append((face.mean(axis=0), np.array([0.0, direction, 0.0])))
    return tuple(planes)


def signed_plate_gaps_mm(
    planes: tuple[tuple[np.ndarray, np.ndarray], ...],
    finger_poses: list[tuple[np.ndarray, np.ndarray]] | tuple[tuple[np.ndarray, np.ndarray], ...],
    plate_pos: np.ndarray,
    plate_quat: np.ndarray,
    size: np.ndarray,
) -> np.ndarray:
    """Minimum signed distances from oriented box corners to inward finger planes."""
    corners = np.array([(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]) * np.asarray(
        size, dtype=np.float64
    )
    corners = corners @ quaternion_rotation(plate_quat).T + np.asarray(plate_pos, dtype=np.float64)
    gaps = []
    for (point, normal), (position, quat) in zip(planes, finger_poses, strict=True):
        rotation = quaternion_rotation(quat)
        world_point = rotation @ point + position
        gaps.append(float(np.min((corners - world_point) @ (rotation @ normal))) * 1000.0)
    return np.asarray(gaps, dtype=np.float64)


def grasp_xyz_to_base_link_xyz(grasp_xyz: tuple[float, float, float] | np.ndarray) -> np.ndarray:
    """Convert desired world grasp-center XYZ to bio_gripper_g2_base_link origin XYZ under DOWN_QUAT_WXYZ."""
    g = np.asarray(grasp_xyz, dtype=np.float64)
    offset = np.asarray(GRASP_OFFSET_IN_BASE_LINK, dtype=np.float64)
    world_offset = np.array([offset[0], -offset[1], -offset[2]], dtype=np.float64)
    return g - world_offset


def base_link_xyz_to_grasp_xyz(base_xyz: np.ndarray, base_quat_wxyz: np.ndarray) -> np.ndarray:
    """Compute actual world grasp-center XYZ from bio_gripper_g2_base_link pose."""
    rot = quaternion_rotation(base_quat_wxyz)
    return np.asarray(base_xyz, dtype=np.float64).reshape(3) + rot @ np.asarray(
        GRASP_OFFSET_IN_BASE_LINK, dtype=np.float64
    )

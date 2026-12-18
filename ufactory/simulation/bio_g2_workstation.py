"""Full flange/TCP transforms and workstation constants for the Bio G2 simulation."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from ufactory.kinematics.tcp_offset import matrix_to_rpy, rpy_matrix
from ufactory.robots.assembly import compose_robot_urdf
from ufactory.robots.runtime import RobotRuntimeProfile, get_robot_runtime_profile
from ufactory.simulation.bio_g2_adapter import origin_transform, quaternion_rotation
from ufactory.simulation.bio_g2_model import GRASP_OFFSET_IN_BASE_LINK
from ufactory.types import FloatArray

SUPPORTED_ROBOTS: Final[tuple[str, ...]] = ("xarm5", "xarm6", "xarm7", "uf850")
# Home grasp-point pose in the robot base frame (the scene translates the base by +400 mm Z). The flange home
# follows from the Bio G2 mount, which is the same on every supported robot.
HOME_GRASP_XYZ_M: Final[tuple[float, float, float]] = (0.36, 0.0, 0.148)
HOME_GRASP_RPY_DEG: Final[tuple[float, float, float]] = (180.0, 0.0, 0.0)
TRANSITION_DURATION_S: Final[float] = 0.4
HOME_POSITION_TOL_MM: Final[float] = 0.5
HOME_ROTATION_TOL_RAD: Final[float] = 1e-3

# Workstation layout & physical geometry (world metres).
TABLE_TOP_Z: Final[float] = 0.40
ROBOT_BASE_POS: Final[tuple[float, float, float]] = (0.0, 0.0, TABLE_TOP_Z)
NEST_SIZE_M: Final[tuple[float, float, float]] = (0.070, 0.070, 0.030)
NEST_TOP_Z: Final[float] = TABLE_TOP_Z + NEST_SIZE_M[2]
REAGENT_KIT_MASS_KG: Final[float] = 0.10
PICK_XY: Final[tuple[float, float]] = (0.38, -0.12)
PLACE_XY: Final[tuple[float, float]] = (0.38, 0.12)
TASK_START_TCP_WORLD_M: Final[tuple[float, float, float]] = (0.36, 0.0, 0.548)
TRANSPORT_Z: Final[float] = 0.523


def rotation_quaternion(rotation: npt.NDArray[Any]) -> FloatArray:
    """Convert a rotation matrix to a normalized WXYZ quaternion."""
    roll, pitch, yaw = matrix_to_rpy(rotation)
    cr, cp, cy = np.cos(np.array([roll, pitch, yaw]) / 2)
    sr, sp, sy = np.sin(np.array([roll, pitch, yaw]) / 2)
    q = np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return np.asarray(q / np.linalg.norm(q), dtype=np.float64)


def pose_matrix(xyz: Sequence[float] | npt.NDArray[Any], quat: Sequence[float] | npt.NDArray[Any]) -> FloatArray:
    """Build a 4x4 homogeneous transform from finite XYZ and WXYZ quaternion."""
    xyz_arr, quat_arr = np.asarray(xyz, dtype=np.float64), np.asarray(quat, dtype=np.float64)
    if xyz_arr.shape != (3,) or quat_arr.shape != (4,) or not np.all(np.isfinite(np.r_[xyz_arr, quat_arr])):
        raise ValueError("pose must contain finite XYZ and WXYZ quaternion")
    if np.linalg.norm(quat_arr) < 1e-12:
        raise ValueError("pose quaternion must have nonzero norm")
    result = np.eye(4, dtype=np.float64)
    result[:3, :3], result[:3, 3] = quaternion_rotation(quat_arr), xyz_arr
    return result


def pose_components(matrix: npt.NDArray[Any]) -> tuple[FloatArray, FloatArray]:
    """Extract ``(xyz_m, quat_wxyz)`` from a 4x4 homogeneous transform."""
    return np.asarray(matrix[:3, 3], dtype=np.float64).copy(), rotation_quaternion(matrix[:3, :3])


def rotation_error_rad(first: Sequence[float] | npt.NDArray[Any], second: Sequence[float] | npt.NDArray[Any]) -> float:
    """Geodesic angle (rad) between two WXYZ quaternions."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    return float(2 * np.arccos(np.clip(abs(np.dot(a / np.linalg.norm(a), b / np.linalg.norm(b))), 0, 1)))


def quaternion_slerp(
    first: Sequence[float] | npt.NDArray[Any], second: Sequence[float] | npt.NDArray[Any], progress: float
) -> FloatArray:
    """Interpolate the shortest quaternion arc, including equal and antipodal inputs."""
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    u = float(np.clip(progress, 0, 1))
    if dot > 0.9995:
        q = (1 - u) * a + u * b
    else:
        angle = math.acos(np.clip(dot, -1, 1))
        q = (np.sin((1 - u) * angle) * a + np.sin(u * angle) * b) / np.sin(angle)
    return np.asarray(q / np.linalg.norm(q), dtype=np.float64)


def pose_report(matrix: npt.NDArray[Any], frame: str) -> dict[str, Any]:
    """Format a 4x4 homogeneous transform into report metadata."""
    xyz, quat = pose_components(matrix)
    return {
        "frame": frame,
        "xyz_mm": (xyz * 1000).tolist(),
        "quaternion_wxyz": quat.tolist(),
        "rpy_deg": np.degrees(matrix_to_rpy(matrix[:3, :3])).tolist(),
    }


@dataclass(frozen=True)
class BioG2TaskFrames:
    """Flange/gripper/TCP transforms and runtime metadata for Bio G2 simulation."""

    runtime: RobotRuntimeProfile
    urdf_path: Path
    flange_to_gripper: np.ndarray
    flange_to_tcp: np.ndarray
    ft_sensor: str | None = None

    @classmethod
    def load(cls, robot: str = "xarm6", *, ft_sensor: str | None = None) -> BioG2TaskFrames:
        resolved_ft_sensor: str | None = None
        if ft_sensor is not None:
            if not isinstance(ft_sensor, str) or not ft_sensor.strip():
                raise ValueError("ft_sensor must be a non-empty string or None")
            resolved_ft_sensor = ft_sensor.strip()
        runtime = get_robot_runtime_profile(robot)
        if runtime.model.robot_name not in SUPPORTED_ROBOTS:
            raise ValueError(f"Bio G2 simulation robot must be one of {SUPPORTED_ROBOTS}")
        path = Path(compose_robot_urdf(runtime.model.key, "bio_gripper_g2", ft_sensor=resolved_ft_sensor))
        root = ET.parse(path).getroot()
        attach = root.find("joint[@name='bio_gripper_g2_attach']")
        parent_elem = attach.find("parent") if attach is not None else None
        child_elem = attach.find("child") if attach is not None else None
        if (
            attach is None
            or attach.get("type") != "fixed"
            or parent_elem is None
            or child_elem is None
            or child_elem.get("link") != "bio_gripper_g2_base_link"
        ):
            raise ValueError("Bio G2 URDF must attach bio_gripper_g2_base_link via a fixed joint")
        if resolved_ft_sensor is None and parent_elem.get("link") != runtime.arm.ee_link:
            raise ValueError("Bio G2 URDF must attach the gripper directly to the configured flange")

        by_child: dict[str, tuple[str, ET.Element]] = {}
        for joint in root.findall("joint"):
            j_parent = joint.find("parent")
            j_child = joint.find("child")
            if j_parent is not None and j_child is not None:
                p_name = j_parent.get("link") or ""
                c_name = j_child.get("link") or ""
                if p_name and c_name:
                    by_child[c_name] = (p_name, joint)

        chain_joints: list[ET.Element] = []
        visited: set[str] = set()
        cur_link = "bio_gripper_g2_base_link"
        saw_ft_link = False
        while cur_link != runtime.arm.ee_link:
            if cur_link in visited or cur_link not in by_child:
                raise ValueError(
                    f"Bio G2 URDF must attach {cur_link!r} to flange {runtime.arm.ee_link!r} through fixed joints"
                )
            visited.add(cur_link)
            parent_link, joint = by_child[cur_link]
            if joint.get("type") != "fixed":
                raise ValueError(
                    f"Bio G2 URDF mounting joint {joint.get('name')!r} must be fixed, got {joint.get('type')!r}"
                )
            chain_joints.append(joint)
            if resolved_ft_sensor is not None and (
                parent_link == resolved_ft_sensor or parent_link.startswith(f"{resolved_ft_sensor}_")
            ):
                saw_ft_link = True
            cur_link = parent_link
        if resolved_ft_sensor is not None and not saw_ft_link:
            raise ValueError(f"Bio G2 URDF flange-to-gripper chain does not traverse ft_sensor {resolved_ft_sensor!r}")

        mounting = np.eye(4, dtype=np.float64)
        for joint in reversed(chain_joints):
            mounting = mounting @ origin_transform(joint.find("origin"))
        offset = np.eye(4, dtype=np.float64)
        offset[:3, 3] = GRASP_OFFSET_IN_BASE_LINK
        return cls(runtime, path, mounting, mounting @ offset, ft_sensor=resolved_ft_sensor)

    @property
    def ik_seed(self) -> np.ndarray:
        if self.runtime.model.robot_name == "xarm7":
            return np.array([0, 0, 0, 0.5, -math.pi, -0.5, math.pi])
        return np.asarray(self.runtime.arm.default_qpos, dtype=np.float64)

    def home_flange(self, base_xyz: Sequence[float] | npt.NDArray[Any] = (0, 0, 0)) -> FloatArray:
        grasp = np.eye(4, dtype=np.float64)
        grasp[:3, 3] = np.asarray(HOME_GRASP_XYZ_M, dtype=np.float64) + base_xyz
        grasp[:3, :3] = rpy_matrix(*np.radians(HOME_GRASP_RPY_DEG))
        return self.tcp_to_flange(grasp)

    def tcp_to_flange(self, tcp_pose: npt.NDArray[Any]) -> FloatArray:
        return np.asarray(tcp_pose @ np.linalg.inv(self.flange_to_tcp), dtype=np.float64)

    def flange_to_tcp_pose(self, flange_pose: npt.NDArray[Any]) -> FloatArray:
        return np.asarray(flange_pose @ self.flange_to_tcp, dtype=np.float64)

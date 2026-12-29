"""G2 pad geometry and conversions between metres, joint radians and SDK millimetres."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ufactory.config.loader import load_gripper_profile_defaults
from ufactory.config.models import GripperProfile

G2_JOINT_NAMES = (
    "drive_joint",
    "left_finger_joint",
    "left_inner_knuckle_joint",
    "right_outer_knuckle_joint",
    "right_finger_joint",
    "right_inner_knuckle_joint",
)

GRIPPER_G2_JOINT_VELOCITY_RAD_S = 2.608067454724

G2_STATUS_STOPPED = 0
G2_STATUS_MOVING = 1
G2_STATUS_CAUGHT = 2
G2_STATUS_MASK = 0x03
G2_GAP_QUANTIZATION_MM = 1.0
G2_STAGE_A_MEASURED_CYCLE_S = 1.755


def g2_gripper_defaults() -> GripperProfile:
    """Return Gripper G2 control and stroke defaults from the single YAML source."""
    return load_gripper_profile_defaults("gripper_g2")


def _default_g2_drive_lower_rad() -> float:
    return g2_gripper_defaults().open_drive


def _default_g2_drive_upper_rad() -> float:
    return g2_gripper_defaults().closed_drive


@dataclass(frozen=True)
class G2LinkageGeometry:
    """Parallel-pad linkage dimensions from the project URDF and collision mesh."""

    base_joint_y_m: float = 0.035
    finger_joint_y_m: float = 0.035465
    finger_joint_z_m: float = 0.042039
    pad_inner_y_m: float = -0.02600320242345333
    pad_center_z_m: float = 0.041003202088177204
    drive_lower_rad: float = field(default_factory=_default_g2_drive_lower_rad)
    drive_upper_rad: float = field(default_factory=_default_g2_drive_upper_rad)
    base_joint_z_m: float = 0.0606
    pad_tip_z_m: float = 0.06100569665431976

    @classmethod
    def from_urdf(cls, path: str | Path) -> G2LinkageGeometry:
        """Read the linkage dimensions and pad surface from the actual model."""
        import numpy as np
        import trimesh

        path = Path(path)
        root = ET.parse(path).getroot()
        drive = root.find("./joint[@name='drive_joint']")
        finger = root.find("./joint[@name='left_finger_joint']")
        collision = root.find("./link[@name='left_finger']/collision")
        if drive is None or finger is None or collision is None:
            raise ValueError("G2 URDF is missing the drive, finger joint or pad collision mesh")

        def vector(element: ET.Element, tag: str, attribute: str, default: str) -> tuple[float, ...]:
            child = element.find(tag)
            return tuple(map(float, (default if child is None else child.get(attribute, default)).split()))

        if (
            vector(drive, "axis", "xyz", "0 0 0") != (1.0, 0.0, 0.0)
            or vector(finger, "axis", "xyz", "0 0 0") != (-1.0, 0.0, 0.0)
            or vector(drive, "origin", "rpy", "0 0 0") != (0.0, 0.0, 0.0)
            or vector(finger, "origin", "rpy", "0 0 0") != (0.0, 0.0, 0.0)
            or vector(collision, "origin", "rpy", "0 0 0") != (0.0, 0.0, 0.0)
        ):
            raise ValueError("G2 force calibration requires the parallel-pad URDF geometry")
        mimic = finger.find("mimic")
        if (
            mimic is None
            or mimic.get("joint") != "drive_joint"
            or float(mimic.get("multiplier", "1")) != 1.0
            or float(mimic.get("offset", "0")) != 0.0
        ):
            raise ValueError("G2 force calibration requires a 1:1 finger mimic joint")
        mesh_element = collision.find("geometry/mesh")
        limit = drive.find("limit")
        if mesh_element is None or limit is None:
            raise ValueError("G2 URDF is missing the pad mesh or drive limits")
        mesh = trimesh.load_mesh(path.parent / mesh_element.attrib["filename"])
        vertices = np.asarray(mesh.vertices) * np.asarray(tuple(map(float, mesh_element.get("scale", "1 1 1").split())))
        vertices += np.asarray(vector(collision, "origin", "xyz", "0 0 0"))
        # The flat inner pad is the mesh surface at minimum local Y.
        inner_y = float(vertices[:, 1].min())
        pad = vertices[np.isclose(vertices[:, 1], inner_y, atol=1e-6)]
        drive_xyz = vector(drive, "origin", "xyz", "0 0 0")
        finger_xyz = vector(finger, "origin", "xyz", "0 0 0")
        return cls(
            base_joint_y_m=drive_xyz[1],
            base_joint_z_m=drive_xyz[2],
            finger_joint_y_m=finger_xyz[1],
            finger_joint_z_m=finger_xyz[2],
            pad_inner_y_m=inner_y,
            pad_center_z_m=float((pad[:, 2].min() + pad[:, 2].max()) / 2.0),
            pad_tip_z_m=float(vertices[:, 2].max()),
            drive_lower_rad=float(limit.attrib["lower"]),
            drive_upper_rad=float(limit.attrib["upper"]),
        )

    @property
    def radius_m(self) -> float:
        return math.hypot(self.finger_joint_y_m, self.finger_joint_z_m)

    @property
    def phase_rad(self) -> float:
        return math.atan2(self.finger_joint_z_m, self.finger_joint_y_m)

    def pad_gap_m(self, drive_rad: float) -> float:
        q = float(drive_rad)
        return 2.0 * (
            self.base_joint_y_m
            + self.finger_joint_y_m * math.cos(q)
            - self.finger_joint_z_m * math.sin(q)
            + self.pad_inner_y_m
        )

    def gap_jacobian_m_per_rad(self, drive_rad: float) -> float:
        """Absolute derivative of the full pad gap with respect to joint angle."""
        q = float(drive_rad)
        return abs(2.0 * (self.finger_joint_y_m * math.sin(q) + self.finger_joint_z_m * math.cos(q)))

    def drive_for_gap_m(self, gap_m: float) -> float:
        gap = float(gap_m)
        if not math.isfinite(gap) or not self.pad_gap_m(self.drive_upper_rad) <= gap <= self.pad_gap_m(
            self.drive_lower_rad
        ):
            raise ValueError("calibration gap is outside the collision pads' physical range")
        cosine = (gap / 2.0 - self.base_joint_y_m - self.pad_inner_y_m) / self.radius_m
        q = math.acos(max(-1.0, min(1.0, cosine))) - self.phase_rad
        return max(self.drive_lower_rad, min(self.drive_upper_rad, q))


@lru_cache(maxsize=1)
def g2_linkage_geometry() -> G2LinkageGeometry:
    """Return the default Gripper G2 linkage geometry with drive bounds from runtime YAML."""
    cfg = g2_gripper_defaults()
    return G2LinkageGeometry(
        drive_lower_rad=cfg.open_drive,
        drive_upper_rad=cfg.closed_drive,
    )


if TYPE_CHECKING:
    G2_LINKAGE_GEOMETRY: G2LinkageGeometry


def __getattr__(name: str) -> Any:
    if name == "G2_LINKAGE_GEOMETRY":
        return g2_linkage_geometry()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def clamp_gripper_g2_gap_m(gap_m: float) -> float:
    """Clamp a two-finger gap in metres to the Gripper G2 physical range."""
    cfg = g2_gripper_defaults()
    return max(cfg.closed_gap_m, min(cfg.open_gap_m, float(gap_m)))


def gripper_g2_gap_m_to_sim_drive(gap_m: float) -> float:
    """Map a clamped pad gap in metres to the actual ``drive_joint`` angle in radians."""
    return g2_linkage_geometry().drive_for_gap_m(clamp_gripper_g2_gap_m(gap_m))


def gripper_g2_sim_drive_to_gap_m(drive: float) -> float:
    """Map the actual joint angle in radians to a clamped pad gap in metres."""
    cfg = g2_gripper_defaults()
    clipped = max(cfg.open_drive, min(cfg.closed_drive, float(drive)))
    return clamp_gripper_g2_gap_m(g2_linkage_geometry().pad_gap_m(clipped))


def gripper_g2_gap_m_to_sdk_pos_mm(gap_m: float) -> float:
    """Map a physical gap in metres to ``set_gripper_g2_position`` millimetres."""
    return clamp_gripper_g2_gap_m(gap_m) * 1000.0


def decode_g2_status(raw_status: int) -> int:
    """Extract the low 2-bit Gripper G2 motion/grasp status flag."""
    return int(raw_status) & G2_STATUS_MASK


def is_g2_object_caught(
    raw_status: int,
    gap_mm: float | None = None,
    *,
    max_gap_mm: float | None = None,
) -> bool:
    """Return True when G2 reports ``caught`` status and optional gap upper bound holds."""
    if decode_g2_status(raw_status) != G2_STATUS_CAUGHT:
        return False
    if max_gap_mm is not None and gap_mm is not None:
        return float(gap_mm) <= float(max_gap_mm)
    return True


def quantize_g2_gap_mm(gap_mm: float, *, step_mm: float = G2_GAP_QUANTIZATION_MM) -> float:
    """Quantize and clamp a G2 gap reading in millimetres to SDK resolution."""
    step = float(step_mm)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError(f"step_mm must be finite and positive, got {step_mm!r}")
    cfg = g2_gripper_defaults()
    closed_mm = cfg.closed_gap_m * 1000.0
    open_mm = cfg.open_gap_m * 1000.0
    clamped = max(closed_mm, min(open_mm, float(gap_mm)))
    quantized = round(clamped / step) * step
    return max(closed_mm, min(open_mm, quantized))

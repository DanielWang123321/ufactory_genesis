"""Per-unit serial-bound joint dynamics calibration and unified Genesis injection.

Mirrors :mod:`ufactory.kinematics.calibration` so real-hardware users who swap
between physical units of the same model can optionally layer unit-specific
friction/damping (and optional armature) overrides on top of the model-level
nominal profiles in ``assets/configs/runtime/robots/*.yaml`` without risk of
silently applying a previous robot's calibration file.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from ufactory.config.models import (
    DYNAMICS_PROFILE_COMPENSATED,
    DYNAMICS_PROFILE_RAW,
    JointDynamicsValues,
    VALID_DYNAMICS_PROFILES,
)
from ufactory.robots.registry import get_profile_key_for_robot_name, get_robot_profile, joint_names


@dataclass(frozen=True)
class JointDynamicsOverride:
    """Optional per-joint calibrated physical dynamics overrides."""

    damping: float | None = None
    frictionloss: float | None = None
    armature: float | None = None

    def __post_init__(self) -> None:
        for name in ("damping", "frictionloss", "armature"):
            val = getattr(self, name)
            if val is not None:
                fval = float(val)
                if not math.isfinite(fval) or fval < 0.0:
                    raise ValueError(f"joint dynamics calibration {name} must be finite and non-negative, got {val!r}")
                object.__setattr__(self, name, fval)


@dataclass(frozen=True)
class DynamicsCalibration:
    """Strictly validated, robot- and serial-number-bound dynamics calibration."""

    robot_key: str
    serial_number: str
    joint_names: tuple[str, ...]
    joints: Mapping[str, JointDynamicsOverride]
    sha256: str
    source_path: str | None = None
    source: str | None = None
    temperatures_c_ref: tuple[float, ...] | None = None

    def validate_serial(self, serial_number: str | None) -> None:
        """Raise ValueError if ``serial_number`` is provided and does not match."""
        if serial_number is None:
            return
        actual = str(serial_number).strip()
        if actual and actual != self.serial_number:
            raise ValueError(
                f"dynamics calibration serial_number mismatch: calibration is for {self.serial_number!r}, "
                f"but connected robot reported {actual!r}"
            )


def _validate_non_negative_optional(raw: Mapping[str, Any], key: str, *, context: str) -> float | None:
    if key not in raw or raw[key] is None:
        return None
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int | float):
        raise ValueError(f"{context}.{key} must be numeric, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{context}.{key} must be finite and non-negative, got {val!r}")
    return fval


def load_dynamics_calibration(
    yaml_path: str | Path,
    *,
    robot_key: str,
    serial_number: str | None = None,
) -> DynamicsCalibration:
    """Load schema-v1 per-unit dynamics calibration with strict robot & SN checks."""
    path = Path(yaml_path).expanduser().resolve()
    raw_bytes = path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    data = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"{path}: dynamics calibration root must be a mapping")
    if data.get("schema_version") != 1:
        raise ValueError(f"{path}: schema_version must be 1")

    allowed_root = {"schema_version", "robot_key", "serial_number", "joints", "source", "temperatures_c_ref"}
    unknown_root = sorted(set(data.keys()) - allowed_root)
    if unknown_root:
        raise ValueError(f"{path}: unknown top-level field(s): {unknown_root}")

    expected_robot = get_profile_key_for_robot_name(robot_key)
    file_robot_raw = data.get("robot_key")
    if not isinstance(file_robot_raw, str) or not file_robot_raw.strip():
        raise ValueError(f"{path}: robot_key is required")
    file_robot = get_profile_key_for_robot_name(file_robot_raw)
    if file_robot != expected_robot:
        raise ValueError(f"{path}: robot_key mismatch (file={file_robot!r}, expected={expected_robot!r})")

    file_serial_raw = data.get("serial_number")
    if not isinstance(file_serial_raw, str) or len(file_serial_raw.strip()) < 8:
        raise ValueError(f"{path}: serial_number must be a complete hardware serial number (len >= 8)")
    file_serial = file_serial_raw.strip()
    if serial_number is not None:
        expected_serial = str(serial_number).strip()
        if expected_serial and file_serial != expected_serial:
            raise ValueError(f"{path}: serial_number mismatch (file={file_serial!r}, expected={expected_serial!r})")

    spec = get_robot_profile(expected_robot)
    expected_joints = joint_names(spec)
    raw_joints = data.get("joints")
    if not isinstance(raw_joints, Mapping):
        raise ValueError(f"{path}: joints must be a mapping")
    missing = [name for name in expected_joints if name not in raw_joints]
    extra = sorted(set(raw_joints.keys()) - set(expected_joints))
    if missing or extra:
        raise ValueError(f"{path}: calibration joint set mismatch; missing={missing}, extra={extra}")

    parsed_joints: dict[str, JointDynamicsOverride] = {}
    allowed_joint_fields = {"damping", "frictionloss", "armature"}
    for jname in expected_joints:
        entry = raw_joints[jname]
        if not isinstance(entry, Mapping):
            raise ValueError(f"{path}: joints.{jname} must be a mapping")
        unknown_j = sorted(set(entry.keys()) - allowed_joint_fields)
        if unknown_j:
            raise ValueError(f"{path}: unknown field(s) in joints.{jname}: {unknown_j}")
        parsed_joints[jname] = JointDynamicsOverride(
            damping=_validate_non_negative_optional(entry, "damping", context=f"{path}: joints.{jname}"),
            frictionloss=_validate_non_negative_optional(entry, "frictionloss", context=f"{path}: joints.{jname}"),
            armature=_validate_non_negative_optional(entry, "armature", context=f"{path}: joints.{jname}"),
        )

    temps_raw = data.get("temperatures_c_ref")
    temps: tuple[float, ...] | None = None
    if temps_raw is not None:
        if not isinstance(temps_raw, list | tuple) or len(temps_raw) != len(expected_joints):
            raise ValueError(f"{path}: temperatures_c_ref must have {len(expected_joints)} finite values")
        temps = tuple(float(t) for t in temps_raw)
        if not all(math.isfinite(t) for t in temps):
            raise ValueError(f"{path}: temperatures_c_ref must contain only finite values")

    source_val = data.get("source")
    source_str = str(source_val).strip() if source_val is not None else None

    return DynamicsCalibration(
        robot_key=expected_robot,
        serial_number=file_serial,
        joint_names=expected_joints,
        joints=parsed_joints,
        sha256=digest,
        source_path=str(path),
        source=source_str,
        temperatures_c_ref=temps,
    )


def apply_dynamics_calibration(
    base_values: JointDynamicsValues,
    calibration: DynamicsCalibration,
    *,
    profile_name: str = DYNAMICS_PROFILE_COMPENSATED,
) -> JointDynamicsValues:
    """Layer a per-unit calibration onto nominal profile values orthogonally.

    - ``armature`` and ``damping`` are overridden whenever specified in ``calibration``.
    - ``frictionloss`` is overridden ONLY under ``raw``; under ``compensated``
      it remains equal to ``base_values.frictionloss`` (0.0) because dry Coulomb
      friction is treated as compensated by the controller servo loop.
    """
    if profile_name not in VALID_DYNAMICS_PROFILES:
        raise ValueError(f"unknown dynamics_profile: {profile_name!r}; expected one of {VALID_DYNAMICS_PROFILES}")
    dof = len(calibration.joint_names)
    base_values.validate_dof(dof)

    armature: list[float] = []
    damping: list[float] = []
    frictionloss: list[float] = []
    for idx, jname in enumerate(calibration.joint_names):
        ov = calibration.joints[jname]
        armature.append(base_values.armature[idx] if ov.armature is None else ov.armature)
        damping.append(base_values.damping[idx] if ov.damping is None else ov.damping)
        if profile_name == DYNAMICS_PROFILE_RAW and ov.frictionloss is not None:
            frictionloss.append(ov.frictionloss)
        else:
            frictionloss.append(base_values.frictionloss[idx])
    return JointDynamicsValues(
        armature=tuple(armature),
        damping=tuple(damping),
        frictionloss=tuple(frictionloss),
    )


def resolve_arm_joint_dynamics(
    arm_source: Any,
    *,
    dynamics_profile: str | None = None,
    dynamics_calibration: DynamicsCalibration | None = None,
    zero_joint_frictionloss: bool = False,
) -> tuple[str, JointDynamicsValues | None]:
    """Resolve effective ``(profile_name, JointDynamicsValues)`` from runtime/config objects."""
    arm = getattr(arm_source, "arm", arm_source)
    default_profile = str(getattr(arm, "dynamics_profile", DYNAMICS_PROFILE_COMPENSATED))
    profile_name = default_profile if dynamics_profile is None else str(dynamics_profile)
    if profile_name not in VALID_DYNAMICS_PROFILES:
        raise ValueError(f"unknown dynamics_profile: {profile_name!r}; expected one of {VALID_DYNAMICS_PROFILES}")

    spec = getattr(arm, "dynamics", None)
    if spec is None:
        return profile_name, None
    values: JointDynamicsValues = spec.profile(profile_name)
    if dynamics_calibration is not None:
        values = apply_dynamics_calibration(values, dynamics_calibration, profile_name=profile_name)
    if zero_joint_frictionloss:
        values = JointDynamicsValues(
            armature=values.armature,
            damping=values.damping,
            frictionloss=tuple(0.0 for _ in values.frictionloss),
        )
    return profile_name, values


def apply_arm_joint_dynamics(
    robot: Any,
    dof_idx: Sequence[int],
    arm_source: Any,
    *,
    dynamics_profile: str | None = None,
    dynamics_calibration: DynamicsCalibration | None = None,
    zero_joint_frictionloss: bool = False,
) -> JointDynamicsValues | None:
    """Apply resolved arm ``armature``, ``damping``, and ``frictionloss`` to a Genesis robot."""
    _profile_name, values = resolve_arm_joint_dynamics(
        arm_source,
        dynamics_profile=dynamics_profile,
        dynamics_calibration=dynamics_calibration,
        zero_joint_frictionloss=zero_joint_frictionloss,
    )
    if values is None:
        if zero_joint_frictionloss and hasattr(robot, "set_dofs_frictionloss"):
            robot.set_dofs_frictionloss(np.zeros(len(dof_idx), dtype=np.float32), dof_idx)
        return None
    if len(values.armature) != len(dof_idx):
        raise ValueError(f"joint dynamics DOF count ({len(values.armature)}) != dof_idx count ({len(dof_idx)})")

    if hasattr(robot, "set_dofs_armature"):
        robot.set_dofs_armature(np.asarray(values.armature, dtype=np.float32), dof_idx)
    if hasattr(robot, "set_dofs_damping"):
        robot.set_dofs_damping(np.asarray(values.damping, dtype=np.float32), dof_idx)
    if hasattr(robot, "set_dofs_frictionloss"):
        robot.set_dofs_frictionloss(np.asarray(values.frictionloss, dtype=np.float32), dof_idx)
    return values

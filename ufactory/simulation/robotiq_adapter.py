"""Genesis integration shared by Robotiq 2F-85 and 2F-140 simulations."""

from __future__ import annotations

from typing import Any

import torch

from ufactory.config.models import ROBOTIQ_2F_85_PHYSICS_PROFILE, ROBOTIQ_2F_140_PHYSICS_PROFILE
from ufactory.grippers.robotiq import get_robotiq_spec
from ufactory.simulation.g2_adapter import pad_normal  # noqa: F401
from ufactory.simulation.gripper_protocol import sim_capabilities_for
from ufactory.simulation.linkage_gripper import (
    LINKAGE_MAX_RIGID_SUBSTEP_DT_S,
    LINKAGE_MIMIC_CONSTRAINT_SOL_PARAMS,
    ControlOutput,
    LinkageContactCollisionBackend,
    LinkageGenesisController,
    apply_linkage_batch_control,
    configure_linkage_drive,
    configure_linkage_mimic_constraints,
    linkage_measured_gap_mm,
    linkage_pad_centers,
    validate_linkage_contact_substeps,
)
from ufactory.simulation.robotiq_controller import RobotiqController
from ufactory.simulation.robotiq_model import (
    ROBOTIQ_ARMATURE,
    ROBOTIQ_KP,
    ROBOTIQ_KV,
    RobotiqModel,
)

ROBOTIQ_MAX_RIGID_SUBSTEP_DT_S = LINKAGE_MAX_RIGID_SUBSTEP_DT_S
ROBOTIQ_MIMIC_CONSTRAINT_SOL_PARAMS = LINKAGE_MIMIC_CONSTRAINT_SOL_PARAMS

_MIMIC_SUFFIXES = (
    "left_finger_joint",
    "left_inner_knuckle_joint",
    "right_outer_knuckle_joint",
    "right_finger_joint",
    "right_inner_knuckle_joint",
)


def _profile_name(variant: str) -> str:
    spec = get_robotiq_spec(variant)
    return ROBOTIQ_2F_85_PHYSICS_PROFILE if spec.adapter == "robotiq_2f_85" else ROBOTIQ_2F_140_PHYSICS_PROFILE


def robotiq_mimic_equality_names(variant: str) -> frozenset[str]:
    """Return the five Genesis equality constraint names for a Robotiq variant."""
    prefix = get_robotiq_spec(variant).prefix
    drive = f"{prefix}_drive_joint"
    return frozenset(f"mimic_{prefix}_{suffix}_to_{drive}" for suffix in _MIMIC_SUFFIXES)


def validate_robotiq_contact_substeps(*, dt: float, substeps: int, variant: str = "robotiq_2f_85") -> float:
    """Enforce the conservative rigid substep ceiling for Robotiq mimic constraints."""
    return validate_linkage_contact_substeps(
        dt=dt,
        substeps=substeps,
        profile_name=_profile_name(variant),
        label="Robotiq",
        max_substep_dt_s=ROBOTIQ_MAX_RIGID_SUBSTEP_DT_S,
    )


def configure_robotiq_mimic_constraints(robot: Any, variant: str = "robotiq_2f_85") -> int:
    """Apply the compliant solver profile to all five Robotiq mimic equalities."""
    return configure_linkage_mimic_constraints(
        robot,
        equality_names=robotiq_mimic_equality_names(variant),
        profile_name=_profile_name(variant),
        label="Robotiq",
        sol_params=ROBOTIQ_MIMIC_CONSTRAINT_SOL_PARAMS,
    )


def robotiq_pad_centers(model: RobotiqModel, left: Any, right: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return linkage_pad_centers(model.linkage, left, right)


def robotiq_measured_gap_mm(model: RobotiqModel, left: Any, right: Any, axis_link: Any = None) -> torch.Tensor:
    """Actual pad separation along the tool's closing axis in millimetres."""
    return linkage_measured_gap_mm(model.linkage, left, right, axis_link)


def configure_robotiq_drive(
    robot: Any,
    variant: str = "robotiq_2f_85",
    *,
    damping: float = 0.05,
    frictionloss: float = 0.0,
) -> tuple[list[int], list[int]]:
    """Only the master drive joint is actuated; all five mimic joints remain passive."""
    spec = get_robotiq_spec(variant)
    return configure_linkage_drive(
        robot,
        drive_joint_name=spec.drive_joint_name,
        all_joint_names=spec.joint_names,
        kp=ROBOTIQ_KP,
        kv=ROBOTIQ_KV,
        armature=ROBOTIQ_ARMATURE,
        damping=damping,
        frictionloss=frictionloss,
    )


class RobotiqGenesisController(LinkageGenesisController):
    """Single-environment Robotiq adapter; call ``apply`` before every ``scene.step()``."""

    def __init__(
        self,
        robot: Any,
        left: Any,
        right: Any,
        *,
        variant: str = "robotiq_2f_85",
        initial_position_mm: float | None = None,
        axis_link: Any = None,
    ) -> None:
        model = RobotiqModel.load(variant)
        self.variant = model.spec.adapter
        init_mm = model.spec.open_gap_mm if initial_position_mm is None else initial_position_mm
        super().__init__(
            robot,
            left,
            right,
            model=model,
            controller=RobotiqController(model, initial_position_mm=init_mm),
            drive_joint_name=model.spec.drive_joint_name,
            sim_capabilities=sim_capabilities_for(model.spec.adapter),
            physics_profile=_profile_name(model.spec.adapter),
            open_gap_mm=float(model.spec.open_gap_mm),
            axis_link=axis_link,
        )

    def sdk_position_counts(self, gap_mm: float) -> int:
        return int(self.model.spec.gap_m_to_register(float(gap_mm) / 1000.0))

    def _speed_percent_from_mm_s(self, speed_mm_s: float) -> float:
        if speed_mm_s <= 0.0:
            return 0.0
        lo = float(self.model.spec.speed_min_mm_s)
        hi = float(self.model.spec.speed_max_mm_s)
        if hi <= lo:
            return 50.0
        ratio = (float(speed_mm_s) - lo) / (hi - lo)
        return float(max(1e-6, min(100.0, ratio * 100.0)))


def apply_robotiq_batch_control(
    robot: Any,
    controller: RobotiqController,
    drive_idx: list[int],
    gap_mm: torch.Tensor,
    dt: float,
) -> ControlOutput:
    """Requires ``RigidOptions(batch_dofs_info=True)`` for independent per-env force caps."""
    return apply_linkage_batch_control(robot, controller, drive_idx, gap_mm, dt)


class RobotiqContactCollisionBackend(LinkageContactCollisionBackend):
    """Clamp preflight grasp envelope to ``object_width_m`` so object contact is allowed."""

    def __init__(self, backend: Any, *, variant: str, object_width_m: float) -> None:
        model = RobotiqModel.load(variant)
        super().__init__(
            backend,
            model=model,
            open_gap_m=model.spec.open_gap_m,
            drive_to_gap_m=model.spec.sim_drive_to_gap_m,
            object_width_m=object_width_m,
            error_label=f"{model.spec.display_name} contact preflight",
        )

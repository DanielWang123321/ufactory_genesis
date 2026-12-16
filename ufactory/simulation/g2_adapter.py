"""Genesis integration shared by G2 simulations.

Rigid substep guard, mimic equalities, joint control, pad measurements, pad
contact forces and contact preflight.
"""

from __future__ import annotations

from typing import Any

import torch

from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.grippers.g2 import G2_JOINT_NAMES, gripper_g2_sim_drive_to_gap_m
from ufactory.simulation.g2_controller import ControlOutput, G2Controller
from ufactory.simulation.g2_model import G2_ARMATURE, G2_KP, G2_KV, G2Model, sdk_position_counts
from ufactory.simulation.gripper_protocol import sim_capabilities_for
from ufactory.simulation.linkage_gripper import (
    LINKAGE_MAX_RIGID_SUBSTEP_DT_S,
    LINKAGE_MIMIC_CONSTRAINT_SOL_PARAMS,
    LinkageContactCollisionBackend,
    LinkageGenesisController,
    apply_linkage_batch_control,
    configure_linkage_drive,
    configure_linkage_mimic_constraints,
    linkage_measured_gap_mm,
    linkage_pad_centers,
    validate_linkage_contact_substeps,
)

G2_MAX_RIGID_SUBSTEP_DT_S = LINKAGE_MAX_RIGID_SUBSTEP_DT_S
# Genesis solver tuple:
# (timeconst, dampratio, dmin, dmax, width, midpoint, power).
#
# The historical project value used dmax=0.001 and dampratio=0.1, which creates
# reference-acceleration coefficients several orders of magnitude above the
# defaults and can overflow when all five mimic equalities meet bilateral finger
# contact. This deliberately compliant profile passed the 128-environment
# perturbed-contact case at both 8 and 32 substeps.
G2_MIMIC_CONSTRAINT_SOL_PARAMS = LINKAGE_MIMIC_CONSTRAINT_SOL_PARAMS
G2_MIMIC_EQUALITY_NAMES = frozenset(
    {
        "mimic_left_finger_joint_to_drive_joint",
        "mimic_left_inner_knuckle_joint_to_drive_joint",
        "mimic_right_outer_knuckle_joint_to_drive_joint",
        "mimic_right_finger_joint_to_drive_joint",
        "mimic_right_inner_knuckle_joint_to_drive_joint",
    }
)


def validate_g2_contact_substeps(*, dt: float, substeps: int) -> float:
    """Enforce the project's conservative G2 production-step policy."""
    return validate_linkage_contact_substeps(
        dt=dt,
        substeps=substeps,
        profile_name=G2_PHYSICS_PROFILE,
        label="G2",
        max_substep_dt_s=G2_MAX_RIGID_SUBSTEP_DT_S,
    )


def configure_g2_mimic_constraints(robot: Any) -> int:
    """Apply and verify the one project-wide policy on all five G2 equalities."""
    return configure_linkage_mimic_constraints(
        robot,
        equality_names=G2_MIMIC_EQUALITY_NAMES,
        profile_name=G2_PHYSICS_PROFILE,
        label="G2",
        sol_params=G2_MIMIC_CONSTRAINT_SOL_PARAMS,
    )


def pad_centers(model: G2Model, left: Any, right: Any) -> tuple[torch.Tensor, torch.Tensor]:
    return linkage_pad_centers(model.linkage, left, right)


def measured_gap_mm(model: G2Model, left: Any, right: Any, axis_link: Any = None) -> torch.Tensor:
    """Actual pad separation along the tool's closing axis, in any world pose."""
    return linkage_measured_gap_mm(model.linkage, left, right, axis_link)


def configure_g2_drive(robot: Any, *, damping: float = 0.05, frictionloss: float = 0.0) -> tuple[list[int], list[int]]:
    """Only the master joint is actuated; all mimic joints remain passive."""
    return configure_linkage_drive(
        robot,
        drive_joint_name="drive_joint",
        all_joint_names=G2_JOINT_NAMES,
        kp=G2_KP,
        kv=G2_KV,
        armature=G2_ARMATURE,
        damping=damping,
        frictionloss=frictionloss,
    )


class G2GenesisController(LinkageGenesisController):
    """Single-environment adapter; call apply before every scene.step()."""

    def __init__(
        self,
        robot: Any,
        left: Any,
        right: Any,
        *,
        initial_position_mm: float = 84,
        axis_link: Any = None,
    ) -> None:
        model = G2Model.load()
        super().__init__(
            robot,
            left,
            right,
            model=model,
            controller=G2Controller(model, initial_position_mm=initial_position_mm),
            drive_joint_name="drive_joint",
            sim_capabilities=sim_capabilities_for("gripper_g2"),
            physics_profile=G2_PHYSICS_PROFILE,
            open_gap_mm=84.0,
            axis_link=axis_link,
        )

    def reset(self, position_mm: Any = 84, **kwargs: Any) -> None:
        super().reset(position_mm, **kwargs)

    def sdk_position_counts(self, gap_mm: float) -> int:
        return int(sdk_position_counts(gap_mm))

    def _speed_percent_from_mm_s(self, speed_mm_s: float) -> float:
        if speed_mm_s <= 0.0:
            return 0.0
        if speed_mm_s <= 15.0:
            return 1.0
        return float(min(100.0, speed_mm_s / 2.25))


def apply_batch_control(
    robot: Any, controller: G2Controller, drive_idx: list[int], gap_mm: torch.Tensor, dt: float
) -> ControlOutput:
    """Requires RigidOptions(batch_dofs_info=True) for independent force caps."""
    return apply_linkage_batch_control(robot, controller, drive_idx, gap_mm, dt)


class G2ContactCollisionBackend(LinkageContactCollisionBackend):
    """Check the physical grasp envelope using the unchanged collision margins."""

    def __init__(self, backend: Any, *, object_width_m: float) -> None:
        super().__init__(
            backend,
            model=G2Model.load(),
            open_gap_m=0.084,
            drive_to_gap_m=gripper_g2_sim_drive_to_gap_m,
            object_width_m=object_width_m,
            error_label="G2 contact preflight",
        )

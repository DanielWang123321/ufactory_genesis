"""Genesis integration shared by G2 simulations.

Rigid substep guard, mimic equalities, joint control, pad measurements, pad
contact forces and contact clearance checks.
"""

from __future__ import annotations

from typing import Any

import torch

from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.grippers.g2 import G2_JOINT_NAMES, g2_gripper_defaults
from ufactory.simulation.g2_controller import ControlOutput, G2Controller
from ufactory.simulation.g2_model import (
    G2_ARMATURE,
    G2Model,
    g2_default_pd_gains,
    sdk_position_counts,
)
from ufactory.simulation.g2_model import (
    G2_MAX_RIGID_SUBSTEP_DT_S as G2_MAX_RIGID_SUBSTEP_DT_S,
)
from ufactory.simulation.g2_model import (
    validate_g2_contact_substeps as validate_g2_contact_substeps,
)
from ufactory.simulation.gripper_protocol import sim_capabilities_for
from ufactory.simulation.linkage_collision import (
    G2ContactCollisionBackend as G2ContactCollisionBackend,
)
from ufactory.simulation.linkage_collision import (
    LinkageContactCollisionBackend as LinkageContactCollisionBackend,
)
from ufactory.simulation.linkage_gripper import (
    LINKAGE_MIMIC_CONSTRAINT_SOL_PARAMS,
    LinkageGenesisController,
    apply_linkage_batch_control,
    configure_linkage_drive,
    configure_linkage_mimic_constraints,
    linkage_measured_gap_mm,
    linkage_pad_centers,
)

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


def configure_g2_drive(
    robot: Any,
    *,
    kp: float | None = None,
    kv: float | None = None,
    damping: float = 0.05,
    frictionloss: float = 0.0,
) -> tuple[list[int], list[int]]:
    """Only the master joint is actuated; all mimic joints remain passive."""
    default_kp, default_kv = g2_default_pd_gains()
    return configure_linkage_drive(
        robot,
        drive_joint_name="drive_joint",
        all_joint_names=G2_JOINT_NAMES,
        kp=default_kp if kp is None else float(kp),
        kv=default_kv if kv is None else float(kv),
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
        initial_position_mm: float | None = None,
        axis_link: Any = None,
        kp: float | None = None,
        kv: float | None = None,
    ) -> None:
        model = G2Model.load()
        open_gap_mm = g2_gripper_defaults().open_gap_m * 1000.0
        super().__init__(
            robot,
            left,
            right,
            model=model,
            controller=G2Controller(
                model,
                initial_position_mm=open_gap_mm if initial_position_mm is None else initial_position_mm,
                kp=kp,
                kv=kv,
            ),
            drive_joint_name="drive_joint",
            sim_capabilities=sim_capabilities_for("gripper_g2"),
            physics_profile=G2_PHYSICS_PROFILE,
            open_gap_mm=open_gap_mm,
            axis_link=axis_link,
        )

    def reset(self, position_mm: Any = None, **kwargs: Any) -> None:
        super().reset(self.open_gap_mm if position_mm is None else position_mm, **kwargs)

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

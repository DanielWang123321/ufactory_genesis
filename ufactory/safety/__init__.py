"""Stable public API for predictive trajectory safety."""

from typing import TYPE_CHECKING, Any

from ufactory.safety.cartesian import (
    CartesianCheckResult,
    check_blended_corner_clearance,
    check_cartesian_segment_clearance,
    clamp_blend_radius_m,
    flange_down_target_matrix,
    solve_mujoco_pose_ik_dls,
)
from ufactory.safety.checked_program import CheckedProgram
from ufactory.safety.clock import SystemClock
from ufactory.safety.interfaces import (
    ArmState,
    ArmTransport,
    CartesianStepController,
    CartesianStepOutcome,
    Clock,
    CollisionBackend,
    CollisionResult,
    JacobianKinematicsBackend,
    KinematicsBackend,
    MarginCollisionBackend,
)
from ufactory.safety.models import (
    FaultClass,
    SafetyCheckItem,
    SafetyFailure,
    SafetyFailureKind,
    SafetyLimits,
    TrajectoryCheckReport,
)
from ufactory.safety.sdk_sim import (
    SdkSimReport,
    load_sdk_sim_report,
    validate_sdk_simulation,
)

if TYPE_CHECKING:
    from ufactory.safety.checker import SafetyChecker, ShadowTimeline


def __getattr__(name: str) -> Any:
    if name == "SafetyChecker":
        from ufactory.safety.checker import SafetyChecker

        return SafetyChecker
    if name == "ShadowTimeline":
        from ufactory.safety.checker import ShadowTimeline

        return ShadowTimeline
    raise AttributeError(name)


__all__ = [
    "ArmState",
    "ArmTransport",
    "CartesianCheckResult",
    "CartesianStepController",
    "CartesianStepOutcome",
    "CheckedProgram",
    "Clock",
    "CollisionBackend",
    "CollisionResult",
    "FaultClass",
    "JacobianKinematicsBackend",
    "KinematicsBackend",
    "MarginCollisionBackend",
    "SafetyCheckItem",
    "SafetyChecker",
    "SafetyFailure",
    "SafetyFailureKind",
    "SafetyLimits",
    "SdkSimReport",
    "ShadowTimeline",
    "SystemClock",
    "TrajectoryCheckReport",
    "check_blended_corner_clearance",
    "check_cartesian_segment_clearance",
    "clamp_blend_radius_m",
    "flange_down_target_matrix",
    "solve_mujoco_pose_ik_dls",
    "validate_sdk_simulation",
    "load_sdk_sim_report",
]

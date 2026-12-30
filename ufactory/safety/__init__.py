"""Stable public API for predictive trajectory safety."""

from typing import TYPE_CHECKING, Any

from ufactory.safety.approved import ApprovedProgram
from ufactory.safety.cartesian import (
    CartesianCheckResult,
    check_blended_corner_clearance,
    check_cartesian_segment_clearance,
    clamp_blend_radius_m,
    flange_down_target_matrix,
    solve_mujoco_pose_ik_dls,
)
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
    CollisionExemption,
    FaultClass,
    SafetyCheckItem,
    SafetyPolicy,
    SafetyViolation,
    TrajectoryCheckReport,
    ViolationType,
)
from ufactory.safety.sdk_sim import (
    SdkSimulationEvidence,
    load_sdk_simulation_evidence,
    validate_sdk_simulation,
)

if TYPE_CHECKING:
    from ufactory.safety.gate import SafetyGate, ShadowTimeline


def __getattr__(name: str) -> Any:
    if name == "SafetyGate":
        from ufactory.safety.gate import SafetyGate

        return SafetyGate
    if name == "ShadowTimeline":
        from ufactory.safety.gate import ShadowTimeline

        return ShadowTimeline
    raise AttributeError(name)


__all__ = [
    "ApprovedProgram",
    "ArmState",
    "ArmTransport",
    "CartesianCheckResult",
    "CartesianStepController",
    "CartesianStepOutcome",
    "Clock",
    "CollisionBackend",
    "CollisionExemption",
    "CollisionResult",
    "FaultClass",
    "JacobianKinematicsBackend",
    "KinematicsBackend",
    "MarginCollisionBackend",
    "SafetyCheckItem",
    "SafetyGate",
    "SafetyPolicy",
    "SafetyViolation",
    "SdkSimulationEvidence",
    "ShadowTimeline",
    "SystemClock",
    "TrajectoryCheckReport",
    "ViolationType",
    "check_blended_corner_clearance",
    "check_cartesian_segment_clearance",
    "clamp_blend_radius_m",
    "flange_down_target_matrix",
    "solve_mujoco_pose_ik_dls",
    "validate_sdk_simulation",
    "load_sdk_simulation_evidence",
]

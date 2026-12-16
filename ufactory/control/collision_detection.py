"""Firmware-aligned C31 current-and-dynamics collision detector (pure NumPy).

Implements the per-joint credit-accumulation collision detection logic from the
UFACTORY controller specification (error code 31: ``Collision Caused Abnormal Current``):
- Sensitivity levels 1..5 (plus 0 = disabled) with two torque-deviation bands
  (Lv1 and Lv2) and three inverse-time integration durations (Lv1/Lv2/Lv3);
- Model-specific large/small joint scaling (last two joints are small joints;
  Lite6 small joints use torque threshold factor 0.15);
- Minimum joint-speed gate (``0.01 rad/s``) to suppress false positives during
  static holding or ultra-low-speed pressing;
- Rebound joint selection (switch to largest ``tau_diff`` large joint when a
  small joint reaches ``GOAL`` first while a large joint carries the peak error).

Note on the PDF credit increment formula:
``credit[j] += GOAL * dt_s / (duration_lv * time_scale[j])``
In 250 Hz controller units (``dt_s = 1 / 250``), this equals
``GOAL / (FREQ * duration_lv * time_scale[j])`` so sustained threshold
exceedance reaches ``GOAL = 30`` in exactly ``duration_lv * time_scale[j]``
seconds regardless of control/simulation frequency.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import numpy.typing as npt

from ufactory.robots.registry import get_robot_profile
from ufactory.types import FloatArray

ERROR_COLLISION = 31

C31_CREDIT_GOAL = 30.0
C31_REFERENCE_FREQ_HZ = 250.0
C31_MIN_JOINT_SPEED_RAD_S = 0.01
C31_THEORY_TORQUE_RATIO = 2.5

MIN_COLLISION_SENSITIVITY = 0
MAX_COLLISION_SENSITIVITY = 5
DEFAULT_COLLISION_SENSITIVITY = 3

VELOCITY_GATE_MODES: tuple[str, ...] = ("max", "actual", "target")

_CREDIT_GOAL_EPS = 1e-9


@dataclass(frozen=True)
class CollisionSensitivityParams:
    """Torque-residual thresholds (Nm) and integration durations (s) for one sensitivity level."""

    tau_lv1_nm: float
    tau_lv2_nm: float
    duration_lv1_s: float
    duration_lv2_s: float
    duration_lv3_s: float


@dataclass(frozen=True)
class RobotCollisionGroupSpec:
    """Per-robot large/small joint torque and duration scaling coefficients."""

    large_torque_scale: float
    large_time_scale: float
    small_torque_scale: float
    small_time_scale: float


@dataclass(frozen=True)
class CollisionJointCoefficients:
    """Resolved per-joint scaling factors and small-joint mask for a robot DOF layout."""

    torque_scale: FloatArray
    time_scale: FloatArray
    is_small_joint: npt.NDArray[np.bool_]


@dataclass(frozen=True)
class CollisionCheckResult:
    """Single-tick output from :class:`CurrentCollisionDetector`."""

    triggered: bool
    error_code: int
    sensitivity: int
    tau_theory_nm: FloatArray
    tau_measured_nm: FloatArray
    tau_diff_nm: FloatArray
    credits: FloatArray
    trigger_joint: int | None
    rebound_joint: int | None
    rebound_direction: float
    max_tau_diff_joint: int
    max_credit_joint: int
    active_levels: tuple[int, ...]
    message: str


C31_SENSITIVITY_TABLE: Mapping[int, CollisionSensitivityParams] = MappingProxyType(
    {
        1: CollisionSensitivityParams(
            tau_lv1_nm=30.0,
            tau_lv2_nm=20.0,
            duration_lv1_s=0.20,
            duration_lv2_s=0.40,
            duration_lv3_s=1.50,
        ),
        2: CollisionSensitivityParams(
            tau_lv1_nm=20.0,
            tau_lv2_nm=15.0,
            duration_lv1_s=0.20,
            duration_lv2_s=0.40,
            duration_lv3_s=1.50,
        ),
        3: CollisionSensitivityParams(
            tau_lv1_nm=15.0,
            tau_lv2_nm=10.0,
            duration_lv1_s=0.15,
            duration_lv2_s=0.30,
            duration_lv3_s=1.50,
        ),
        4: CollisionSensitivityParams(
            tau_lv1_nm=10.0,
            tau_lv2_nm=6.0,
            duration_lv1_s=0.15,
            duration_lv2_s=0.30,
            duration_lv3_s=1.00,
        ),
        5: CollisionSensitivityParams(
            tau_lv1_nm=6.0,
            tau_lv2_nm=4.0,
            duration_lv1_s=0.15,
            duration_lv2_s=0.30,
            duration_lv3_s=1.00,
        ),
    }
)

_DEFAULT_GROUP_SPEC = RobotCollisionGroupSpec(
    large_torque_scale=1.0,
    large_time_scale=0.5,
    small_torque_scale=0.5,
    small_time_scale=1.0,
)

C31_ROBOT_COEFFICIENTS: Mapping[str, RobotCollisionGroupSpec] = MappingProxyType(
    {
        "xarm5": _DEFAULT_GROUP_SPEC,
        "xarm6": _DEFAULT_GROUP_SPEC,
        "xarm7": _DEFAULT_GROUP_SPEC,
        "uf850": _DEFAULT_GROUP_SPEC,
        "lite6": RobotCollisionGroupSpec(
            large_torque_scale=1.0,
            large_time_scale=0.5,
            small_torque_scale=0.15,
            small_time_scale=1.0,
        ),
    }
)


def _validate_int_in_range(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer in [{low}, {high}], got {type(value).__name__}")
    iv = int(value)
    if not (low <= iv <= high):
        raise ValueError(f"{name} must lie in [{low}, {high}], got {iv}")
    return iv


def _validate_finite_float(value: object, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fv = float(value)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {bound}, got {value!r}")
    return fv


def _validate_vector(values: Sequence[float] | FloatArray, dof: int, name: str) -> FloatArray:
    arr: FloatArray = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.shape != (dof,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain {dof} finite values")
    return arr


def _resolve_robot_family(robot_key: str) -> str:
    cleaned = str(robot_key).strip()
    try:
        return get_robot_profile(cleaned).robot_name
    except KeyError:
        lowered = cleaned.lower()
        if lowered in C31_ROBOT_COEFFICIENTS:
            return lowered
        return lowered


def resolve_joint_coefficients(robot_key: str, dof: int) -> CollisionJointCoefficients:
    """Resolve C31 large/small joint torque and time scaling arrays for ``robot_key``."""

    n = _validate_int_in_range(dof, "dof", 1, 64)
    family = _resolve_robot_family(robot_key)
    spec = C31_ROBOT_COEFFICIENTS.get(family, _DEFAULT_GROUP_SPEC)

    is_small: npt.NDArray[np.bool_] = np.zeros(n, dtype=np.bool_)
    if n >= 2:
        # Per controller spec: the last two joints are small joints; all preceding joints are large.
        is_small[n - 2 :] = True

    torque_scale: FloatArray = np.where(is_small, spec.small_torque_scale, spec.large_torque_scale).astype(np.float64)
    time_scale: FloatArray = np.where(is_small, spec.small_time_scale, spec.large_time_scale).astype(np.float64)
    return CollisionJointCoefficients(
        torque_scale=torque_scale,
        time_scale=time_scale,
        is_small_joint=is_small,
    )


class CurrentCollisionDetector:
    """Stateful per-joint C31 credit-accumulation collision detector."""

    def __init__(
        self,
        robot_key: str,
        dof: int,
        *,
        sensitivity: int = DEFAULT_COLLISION_SENSITIVITY,
        kt_output_nm_per_a: Sequence[float] | FloatArray | None = None,
        credit_goal: float = C31_CREDIT_GOAL,
        min_speed_rad_s: float = C31_MIN_JOINT_SPEED_RAD_S,
        theory_torque_ratio: float = C31_THEORY_TORQUE_RATIO,
        velocity_gate: str = "max",
        joint_coefficients: CollisionJointCoefficients | None = None,
    ) -> None:
        self._robot_key = str(robot_key)
        self._dof = _validate_int_in_range(dof, "dof", 1, 64)
        self._sensitivity = _validate_int_in_range(
            sensitivity, "sensitivity", MIN_COLLISION_SENSITIVITY, MAX_COLLISION_SENSITIVITY
        )
        self._credit_goal = _validate_finite_float(credit_goal, "credit_goal", allow_zero=False)
        self._min_speed_rad_s = _validate_finite_float(min_speed_rad_s, "min_speed_rad_s", allow_zero=True)
        self._theory_torque_ratio = _validate_finite_float(theory_torque_ratio, "theory_torque_ratio", allow_zero=False)
        if velocity_gate not in VELOCITY_GATE_MODES:
            raise ValueError(f"velocity_gate must be one of {VELOCITY_GATE_MODES}, got {velocity_gate!r}")
        self._velocity_gate = velocity_gate

        if kt_output_nm_per_a is None:
            self._kt_output_nm_per_a: FloatArray | None = None
        else:
            kt = _validate_vector(kt_output_nm_per_a, self._dof, "kt_output_nm_per_a")
            if np.any(kt <= 0.0):
                raise ValueError("kt_output_nm_per_a entries must be positive")
            self._kt_output_nm_per_a = kt.copy()

        if joint_coefficients is None:
            self._joint_coefficients = resolve_joint_coefficients(self._robot_key, self._dof)
        else:
            if (
                joint_coefficients.torque_scale.shape != (self._dof,)
                or joint_coefficients.time_scale.shape != (self._dof,)
                or joint_coefficients.is_small_joint.shape != (self._dof,)
            ):
                raise ValueError(f"joint_coefficients must match dof={self._dof}")
            if np.any(joint_coefficients.torque_scale <= 0.0) or np.any(joint_coefficients.time_scale <= 0.0):
                raise ValueError("joint_coefficients scales must be positive")
            self._joint_coefficients = CollisionJointCoefficients(
                torque_scale=np.asarray(joint_coefficients.torque_scale, dtype=np.float64).copy(),
                time_scale=np.asarray(joint_coefficients.time_scale, dtype=np.float64).copy(),
                is_small_joint=np.asarray(joint_coefficients.is_small_joint, dtype=np.bool_).copy(),
            )

        self._credits: FloatArray = np.zeros(self._dof, dtype=np.float64)
        self._last_result: CollisionCheckResult | None = None

    @property
    def robot_key(self) -> str:
        return self._robot_key

    @property
    def dof(self) -> int:
        return self._dof

    @property
    def sensitivity(self) -> int:
        return self._sensitivity

    @property
    def credit_goal(self) -> float:
        return self._credit_goal

    @property
    def min_speed_rad_s(self) -> float:
        return self._min_speed_rad_s

    @property
    def theory_torque_ratio(self) -> float:
        return self._theory_torque_ratio

    @property
    def velocity_gate(self) -> str:
        return self._velocity_gate

    @property
    def joint_coefficients(self) -> CollisionJointCoefficients:
        return self._joint_coefficients

    @property
    def kt_output_nm_per_a(self) -> FloatArray | None:
        return None if self._kt_output_nm_per_a is None else self._kt_output_nm_per_a.copy()

    @property
    def credits(self) -> FloatArray:
        return self._credits.copy()

    @property
    def last_result(self) -> CollisionCheckResult | None:
        return self._last_result

    def set_sensitivity(self, value: int) -> None:
        """Set collision sensitivity (0 disables detection, 1..5 enables) and clear credits."""

        self._sensitivity = _validate_int_in_range(
            value, "sensitivity", MIN_COLLISION_SENSITIVITY, MAX_COLLISION_SENSITIVITY
        )
        self.reset()

    def set_velocity_gate(self, mode: str) -> None:
        """Select velocity gating mode (``'max'``, ``'actual'``, or ``'target'``)."""

        if mode not in VELOCITY_GATE_MODES:
            raise ValueError(f"velocity_gate must be one of {VELOCITY_GATE_MODES}, got {mode!r}")
        self._velocity_gate = mode

    def set_min_speed(self, min_speed_rad_s: float) -> None:
        """Update minimum joint speed gate (rad/s)."""

        self._min_speed_rad_s = _validate_finite_float(min_speed_rad_s, "min_speed_rad_s", allow_zero=True)

    def reset(self) -> None:
        """Clear accumulated joint credits and last check result."""

        self._credits.fill(0.0)
        self._last_result = None

    def _resolve_measured_torque(
        self,
        *,
        currents_a: Sequence[float] | FloatArray | None,
        tau_measured_nm: Sequence[float] | FloatArray | None,
    ) -> FloatArray:
        if (currents_a is None) == (tau_measured_nm is None):
            raise ValueError("Provide exactly one of currents_a or tau_measured_nm")
        if tau_measured_nm is not None:
            return _validate_vector(tau_measured_nm, self._dof, "tau_measured_nm").copy()
        assert currents_a is not None
        if self._kt_output_nm_per_a is None:
            raise RuntimeError("kt_output_nm_per_a is required when passing currents_a")
        cur = _validate_vector(currents_a, self._dof, "currents_a")
        return np.asarray(self._kt_output_nm_per_a * cur, dtype=np.float64)

    def _resolve_gated_speeds(
        self,
        qd_actual: FloatArray,
        target_qd_rad_s: Sequence[float] | FloatArray | None,
    ) -> FloatArray:
        abs_actual: FloatArray = np.abs(qd_actual)
        if self._velocity_gate == "actual" or target_qd_rad_s is None:
            return abs_actual
        qd_target = _validate_vector(target_qd_rad_s, self._dof, "target_qd_rad_s")
        abs_target: FloatArray = np.abs(qd_target)
        if self._velocity_gate == "target":
            return abs_target
        return np.asarray(np.maximum(abs_actual, abs_target), dtype=np.float64)

    def update(
        self,
        tau_theory_nm: Sequence[float] | FloatArray,
        *,
        qd_rad_s: Sequence[float] | FloatArray,
        dt_s: float,
        currents_a: Sequence[float] | FloatArray | None = None,
        tau_measured_nm: Sequence[float] | FloatArray | None = None,
        target_qd_rad_s: Sequence[float] | FloatArray | None = None,
    ) -> CollisionCheckResult:
        """Advance per-joint C31 credit integrators by ``dt_s`` and return collision status."""

        dt = _validate_finite_float(dt_s, "dt_s", allow_zero=False)
        tau_theory = _validate_vector(tau_theory_nm, self._dof, "tau_theory_nm").copy()
        qd_actual = _validate_vector(qd_rad_s, self._dof, "qd_rad_s")
        tau_meas = self._resolve_measured_torque(currents_a=currents_a, tau_measured_nm=tau_measured_nm)
        speeds = self._resolve_gated_speeds(qd_actual, target_qd_rad_s)

        tau_residual: FloatArray = np.asarray(tau_theory - tau_meas, dtype=np.float64)
        tau_diff: FloatArray = np.asarray(np.abs(tau_residual), dtype=np.float64)
        max_tau_diff_joint = int(np.argmax(tau_diff))

        if self._sensitivity == 0:
            self._credits.fill(0.0)
            result = CollisionCheckResult(
                triggered=False,
                error_code=0,
                sensitivity=0,
                tau_theory_nm=tau_theory,
                tau_measured_nm=tau_meas,
                tau_diff_nm=tau_diff,
                credits=self._credits.copy(),
                trigger_joint=None,
                rebound_joint=None,
                rebound_direction=0.0,
                max_tau_diff_joint=max_tau_diff_joint,
                max_credit_joint=0,
                active_levels=(0,) * self._dof,
                message="",
            )
            self._last_result = result
            return result

        params = C31_SENSITIVITY_TABLE[self._sensitivity]
        torque_scale = self._joint_coefficients.torque_scale
        time_scale = self._joint_coefficients.time_scale
        is_small = self._joint_coefficients.is_small_joint
        abs_theory = np.abs(tau_theory)

        levels: list[int] = []
        for j in range(self._dof):
            if float(speeds[j]) <= self._min_speed_rad_s:
                self._credits[j] = 0.0
                levels.append(0)
                continue

            thr_lv1 = params.tau_lv1_nm * float(torque_scale[j])
            thr_lv2 = params.tau_lv2_nm * float(torque_scale[j])
            diff_j = float(tau_diff[j])
            k_time = float(time_scale[j])

            if diff_j > thr_lv1:
                self._credits[j] += self._credit_goal * dt / (params.duration_lv1_s * k_time)
                levels.append(1)
            elif diff_j > thr_lv2 and diff_j > self._theory_torque_ratio * float(abs_theory[j]):
                self._credits[j] += self._credit_goal * dt / (params.duration_lv2_s * k_time)
                levels.append(2)
            elif diff_j > thr_lv2:
                self._credits[j] += self._credit_goal * dt / (params.duration_lv3_s * k_time)
                levels.append(3)
            else:
                self._credits[j] = 0.0
                levels.append(0)

        max_credit_joint = int(np.argmax(self._credits))
        triggered = bool(np.any(self._credits >= self._credit_goal - _CREDIT_GOAL_EPS))

        trigger_joint: int | None = None
        rebound_joint: int | None = None
        rebound_direction = 0.0
        error_code = 0
        message = ""

        if triggered:
            error_code = ERROR_COLLISION
            trigger_joint = max_credit_joint
            if bool(is_small[max_credit_joint]) and not bool(is_small[max_tau_diff_joint]):
                rebound_joint = max_tau_diff_joint
            else:
                rebound_joint = max_credit_joint
            res_r = float(tau_residual[rebound_joint])
            rebound_direction = 1.0 if res_r > 0.0 else (-1.0 if res_r < 0.0 else 0.0)
            message = (
                f"{self._robot_key} C31 collision detected (sensitivity={self._sensitivity}): "
                f"joint{trigger_joint + 1} credit={self._credits[trigger_joint]:.2f}>={self._credit_goal:.1f}, "
                f"rebound=joint{rebound_joint + 1} (dir={rebound_direction:+.0f}), "
                f"|tau_diff|={tau_diff[rebound_joint]:.2f} Nm "
                f"(theory={tau_theory[rebound_joint]:.2f}, meas={tau_meas[rebound_joint]:.2f} Nm)"
            )

        result = CollisionCheckResult(
            triggered=triggered,
            error_code=error_code,
            sensitivity=self._sensitivity,
            tau_theory_nm=tau_theory,
            tau_measured_nm=tau_meas,
            tau_diff_nm=tau_diff,
            credits=self._credits.copy(),
            trigger_joint=trigger_joint,
            rebound_joint=rebound_joint,
            rebound_direction=rebound_direction,
            max_tau_diff_joint=max_tau_diff_joint,
            max_credit_joint=max_credit_joint,
            active_levels=tuple(levels),
            message=message,
        )
        self._last_result = result
        return result


__all__ = [
    "C31_CREDIT_GOAL",
    "C31_MIN_JOINT_SPEED_RAD_S",
    "C31_REFERENCE_FREQ_HZ",
    "C31_ROBOT_COEFFICIENTS",
    "C31_SENSITIVITY_TABLE",
    "C31_THEORY_TORQUE_RATIO",
    "CollisionCheckResult",
    "CollisionJointCoefficients",
    "CollisionSensitivityParams",
    "CurrentCollisionDetector",
    "DEFAULT_COLLISION_SENSITIVITY",
    "ERROR_COLLISION",
    "MAX_COLLISION_SENSITIVITY",
    "MIN_COLLISION_SENSITIVITY",
    "RobotCollisionGroupSpec",
    "VELOCITY_GATE_MODES",
    "resolve_joint_coefficients",
]

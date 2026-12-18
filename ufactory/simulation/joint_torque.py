"""Simulation-layer joint torque adapter aligned with UFACTORY real-robot firmware semantics.

Real UFACTORY controllers have no physical joint torque sensors; instead, SDK
``get_joints_torque()`` / ``estimated_tau`` combines the internal gravity model
and motor current feedback ``Kt * I`` across three per-joint regimes:

1. ``STEADY_GRAVITY``: stationary hold (``|qd| <= move_speed_rad_s``) within the
   static friction tolerance band reports ``ArmController.compute_gravity(q)``
   (including configured ``tcp_load`` and ``gravity_direction``).
2. ``DISTURBED_HOLD``: stationary hold whose net drive torque exceeds the static
   band (e.g. external contact, collision, or large unmodeled payload mismatch)
   or exceeds ``fluctuation_rate_nm_s`` reports physical net drive torque.
3. ``MOVING``: motion or post-stop settling above ``move_speed_rad_s`` reports
   actuator drive torque minus the entity's active joint friction model
   (viscous damping, plus Coulomb dry friction when running under ``raw``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any

import numpy as np

from ufactory.control import ERROR_NONE, ArmController
from ufactory.robots.runtime import get_robot_runtime_profile
from ufactory.types import FloatArray

if TYPE_CHECKING:
    import torch

DEFAULT_TORQUE_MOVE_SPEED_RAD_S = 0.01
DEFAULT_FRICTION_DEADBAND_RAD_S = 0.005
DEFAULT_STATIC_BAND_SCALE = 1.5
DEFAULT_STATIC_BAND_MIN_NM = 0.05
DEFAULT_HYSTERESIS_RATIO = 0.85


class JointTorqueRegime(str, Enum):
    """Per-joint firmware-aligned reporting regime."""

    STEADY_GRAVITY = "steady_gravity"
    DISTURBED_HOLD = "disturbed_hold"
    MOVING = "moving"


def _to_1d_f64(value: Any, *, expected_len: int | None = None) -> FloatArray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu"):
        value = value.cpu().numpy()
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2 and arr.shape[0] >= 1:
        arr = arr[0]
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if expected_len is not None and flat.shape != (expected_len,):
        raise ValueError(f"expected length {expected_len}, got shape {flat.shape}")
    return flat


def _validate_finite_real(value: Any, name: str, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number")
    fv = float(value)
    if not math.isfinite(fv) or (fv < 0.0 if allow_zero else fv <= 0.0):
        kind = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {kind}, got {value!r}")
    return fv


def compute_sim_friction_model_nm(
    qd_rad_s: Sequence[float] | FloatArray,
    *,
    damping_nm_s_per_rad: Sequence[float] | FloatArray,
    frictionloss_nm: Sequence[float] | FloatArray,
    deadband_rad_s: float = DEFAULT_FRICTION_DEADBAND_RAD_S,
) -> FloatArray:
    """Compute per-joint simulation dissipation torque ``b * qd + fc * sat(qd / deadband)``."""

    qd = np.asarray(qd_rad_s, dtype=np.float64).reshape(-1)
    damping = np.asarray(damping_nm_s_per_rad, dtype=np.float64).reshape(-1)
    friction = np.asarray(frictionloss_nm, dtype=np.float64).reshape(-1)
    if not (qd.shape == damping.shape == friction.shape):
        raise ValueError(f"shape mismatch: qd={qd.shape}, damping={damping.shape}, frictionloss={friction.shape}")
    db = _validate_finite_real(deadband_rad_s, "deadband_rad_s", allow_zero=True)
    if db <= 0.0:
        coulomb_dir = np.sign(qd)
    else:
        coulomb_dir = np.clip(qd / db, -1.0, 1.0)
    return np.asarray(damping * qd + friction * coulomb_dir, dtype=np.float64)


def compute_sim_net_joint_torque_nm(
    drive_torque_nm: Sequence[float] | FloatArray,
    qd_rad_s: Sequence[float] | FloatArray,
    *,
    damping_nm_s_per_rad: Sequence[float] | FloatArray,
    frictionloss_nm: Sequence[float] | FloatArray,
    deadband_rad_s: float = DEFAULT_FRICTION_DEADBAND_RAD_S,
) -> FloatArray:
    """Subtract active joint friction/damping model from simulation actuator drive torque."""

    drive = np.asarray(drive_torque_nm, dtype=np.float64).reshape(-1)
    fric = compute_sim_friction_model_nm(
        qd_rad_s,
        damping_nm_s_per_rad=damping_nm_s_per_rad,
        frictionloss_nm=frictionloss_nm,
        deadband_rad_s=deadband_rad_s,
    )
    if drive.shape != fric.shape:
        raise ValueError(f"drive_torque_nm shape {drive.shape} does not match friction shape {fric.shape}")
    return np.asarray(drive - fric, dtype=np.float64)


def compute_sim_net_joint_torque_torch(
    drive_torque_nm: torch.Tensor,
    qd_rad_s: torch.Tensor,
    *,
    damping_nm_s_per_rad: torch.Tensor | Sequence[float] | FloatArray,
    frictionloss_nm: torch.Tensor | Sequence[float] | FloatArray,
    deadband_rad_s: float = DEFAULT_FRICTION_DEADBAND_RAD_S,
) -> torch.Tensor:
    """Batched PyTorch version subtracting joint damping and Coulomb friction from ``tau_ctrl``."""

    import torch

    db = _validate_finite_real(deadband_rad_s, "deadband_rad_s", allow_zero=True)
    damp_t = torch.as_tensor(damping_nm_s_per_rad, device=drive_torque_nm.device, dtype=drive_torque_nm.dtype)
    fric_t = torch.as_tensor(frictionloss_nm, device=drive_torque_nm.device, dtype=drive_torque_nm.dtype)
    coulomb_dir = torch.sign(qd_rad_s) if db <= 0.0 else torch.clamp(qd_rad_s / db, -1.0, 1.0)
    return drive_torque_nm - (damp_t * qd_rad_s + fric_t * coulomb_dir)


@dataclass(frozen=True)
class ArmJointTorqueConfig:
    """Configuration for firmware-aligned simulation joint torque readback."""

    move_speed_rad_s: float = DEFAULT_TORQUE_MOVE_SPEED_RAD_S
    friction_deadband_rad_s: float = DEFAULT_FRICTION_DEADBAND_RAD_S
    settle_time_s: float = 0.0
    static_band_scale: float = DEFAULT_STATIC_BAND_SCALE
    static_band_min_nm: float = DEFAULT_STATIC_BAND_MIN_NM
    static_band_nm: tuple[float, ...] | None = None
    hysteresis_ratio: float = DEFAULT_HYSTERESIS_RATIO
    fluctuation_rate_nm_s: float | None = None
    include_coulomb_friction: bool | None = None
    include_viscous_damping: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "move_speed_rad_s",
            _validate_finite_real(self.move_speed_rad_s, "move_speed_rad_s", allow_zero=True),
        )
        object.__setattr__(
            self,
            "friction_deadband_rad_s",
            _validate_finite_real(self.friction_deadband_rad_s, "friction_deadband_rad_s", allow_zero=True),
        )
        object.__setattr__(
            self,
            "settle_time_s",
            _validate_finite_real(self.settle_time_s, "settle_time_s", allow_zero=True),
        )
        object.__setattr__(
            self,
            "static_band_scale",
            _validate_finite_real(self.static_band_scale, "static_band_scale", allow_zero=True),
        )
        object.__setattr__(
            self,
            "static_band_min_nm",
            _validate_finite_real(self.static_band_min_nm, "static_band_min_nm", allow_zero=True),
        )
        hyst = _validate_finite_real(self.hysteresis_ratio, "hysteresis_ratio", allow_zero=False)
        if hyst > 1.0:
            raise ValueError(f"hysteresis_ratio must lie in (0, 1], got {hyst}")
        object.__setattr__(self, "hysteresis_ratio", hyst)

        if self.fluctuation_rate_nm_s is not None:
            object.__setattr__(
                self,
                "fluctuation_rate_nm_s",
                _validate_finite_real(self.fluctuation_rate_nm_s, "fluctuation_rate_nm_s", allow_zero=False),
            )
        if self.static_band_nm is not None:
            validated: list[float] = []
            for idx, item in enumerate(self.static_band_nm):
                validated.append(_validate_finite_real(item, f"static_band_nm[{idx}]", allow_zero=True))
            if not validated:
                raise ValueError("static_band_nm must not be empty")
            object.__setattr__(self, "static_band_nm", tuple(validated))
        for flag_name in ("include_coulomb_friction", "include_viscous_damping"):
            flag = getattr(self, flag_name)
            if flag is not None and not isinstance(flag, bool):
                raise TypeError(f"{flag_name} must be bool or None")


@dataclass(frozen=True)
class JointTorqueReading:
    """Snapshot returned by :meth:`ArmJointTorqueAdapter.observe_step`."""

    reported_torque_nm: FloatArray
    reported_value: FloatArray
    report_tau_or_i: int
    regimes: tuple[JointTorqueRegime, ...]
    model_gravity_nm: FloatArray
    drive_torque_nm: FloatArray
    friction_model_nm: FloatArray
    net_torque_nm: FloatArray


def _read_entity_dof_vector(
    robot: Any,
    method_name: str,
    arm_dof_idx: Sequence[int],
    fallback: FloatArray,
) -> FloatArray:
    getter = getattr(robot, method_name, None)
    if callable(getter):
        try:
            arr = _to_1d_f64(getter(arm_dof_idx), expected_len=fallback.shape[0])
            if np.all(np.isfinite(arr)):
                return arr
        except Exception:
            pass
    return np.asarray(fallback, dtype=np.float64).copy()


def _resolve_static_band(
    arm_controller: ArmController,
    entity_frictionloss: FloatArray,
    config: ArmJointTorqueConfig,
) -> FloatArray:
    dof = arm_controller.dof
    if config.static_band_nm is not None:
        if len(config.static_band_nm) != dof:
            raise ValueError(
                f"static_band_nm length ({len(config.static_band_nm)}) must match ArmController dof ({dof})"
            )
        return np.asarray(config.static_band_nm, dtype=np.float64)
    if config.static_band_scale <= 0.0:
        return np.zeros(dof, dtype=np.float64)
    dyn_spec = get_robot_runtime_profile(arm_controller.robot_key).arm.dynamics
    if dyn_spec is not None:
        raw_fl = np.asarray(dyn_spec.raw.frictionloss, dtype=np.float64)
        base_fl = np.maximum(raw_fl, entity_frictionloss)
    else:
        base_fl = np.asarray(entity_frictionloss, dtype=np.float64)
    return np.maximum(base_fl * config.static_band_scale, config.static_band_min_nm)


class ArmJointTorqueAdapter:
    """Simulation joint torque reader aligned with UFACTORY controller ``get_joints_torque()``."""

    def __init__(
        self,
        robot: Any,
        arm_dof_idx: Sequence[int],
        arm_controller: ArmController,
        config: ArmJointTorqueConfig | None = None,
    ) -> None:
        if arm_controller.dynamics is None:
            raise ValueError("ArmJointTorqueAdapter requires ArmController with configured dynamics")
        if bool(getattr(arm_controller, "has_hardware_arm", False)) or (
            getattr(arm_controller, "_hardware_arm", None) is not None
        ):
            raise ValueError(
                "ArmJointTorqueAdapter is simulation-only and cannot attach to an ArmController bound to hardware_arm"
            )
        for req in ("get_dofs_position", "get_dofs_velocity", "get_dofs_control_force"):
            if not callable(getattr(robot, req, None)):
                raise ValueError(f"robot must implement {req}()")

        dof_indices = [int(i) for i in arm_dof_idx]
        if len(dof_indices) != arm_controller.dof:
            raise ValueError(
                f"arm_dof_idx length ({len(dof_indices)}) must match ArmController dof ({arm_controller.dof})"
            )

        self._robot = robot
        self._arm_dof_idx = dof_indices
        self._arm_controller = arm_controller
        self._config = config or ArmJointTorqueConfig()

        dynamics = arm_controller.dynamics
        raw_damping = _read_entity_dof_vector(robot, "get_dofs_damping", dof_indices, dynamics.damping)
        raw_friction = _read_entity_dof_vector(robot, "get_dofs_frictionloss", dof_indices, dynamics.frictionloss)
        use_damping = True if self._config.include_viscous_damping is None else self._config.include_viscous_damping
        if self._config.include_coulomb_friction is None:
            use_coulomb = bool(np.any(np.abs(raw_friction) > 1e-6))
        else:
            use_coulomb = bool(self._config.include_coulomb_friction)

        self._entity_damping = raw_damping if use_damping else np.zeros(arm_controller.dof, dtype=np.float64)
        self._entity_frictionloss = raw_friction if use_coulomb else np.zeros(arm_controller.dof, dtype=np.float64)
        self._static_band_nm = _resolve_static_band(arm_controller, raw_friction, self._config)

        self._hold_dwell_s = np.full(arm_controller.dof, self._config.settle_time_s, dtype=np.float64)
        self._disturbed_hold = np.zeros(arm_controller.dof, dtype=bool)
        self._prev_hold_net_nm = np.full(arm_controller.dof, np.nan, dtype=np.float64)
        self._last_reading: JointTorqueReading | None = None

    @property
    def arm_controller(self) -> ArmController:
        return self._arm_controller

    @property
    def config(self) -> ArmJointTorqueConfig:
        return self._config

    @property
    def entity_damping(self) -> FloatArray:
        return self._entity_damping.copy()

    @property
    def entity_frictionloss(self) -> FloatArray:
        return self._entity_frictionloss.copy()

    @property
    def static_band_nm(self) -> FloatArray:
        return self._static_band_nm.copy()

    @property
    def last_reading(self) -> JointTorqueReading | None:
        return self._last_reading

    def reset(self, *, settled: bool = True) -> None:
        """Reset per-joint hold dwell timers, hysteresis latches, and cached reading."""

        if not isinstance(settled, bool):
            raise TypeError("settled must be a bool")
        self._hold_dwell_s.fill(self._config.settle_time_s if settled else 0.0)
        self._disturbed_hold.fill(False)
        self._prev_hold_net_nm.fill(np.nan)
        self._last_reading = None

    def observe_step(
        self,
        *,
        dt_s: float | None = None,
        target_qd_rad_s: Sequence[float] | FloatArray | None = None,
    ) -> JointTorqueReading:
        """Read post-step simulation state/drive force and evaluate three-regime joint torque."""

        dof = self._arm_controller.dof
        resolved_dt = 1.0 / float(self._arm_controller.control_rate_hz) if dt_s is None else dt_s
        dt = _validate_finite_real(resolved_dt, "dt_s", allow_zero=False)

        if target_qd_rad_s is not None:
            tqd = _to_1d_f64(target_qd_rad_s, expected_len=dof)
            if not np.all(np.isfinite(tqd)):
                raise ValueError("target_qd_rad_s must be finite")

        q = _to_1d_f64(self._robot.get_dofs_position(self._arm_dof_idx), expected_len=dof)
        qd = _to_1d_f64(self._robot.get_dofs_velocity(self._arm_dof_idx), expected_len=dof)
        drive_torque = _to_1d_f64(self._robot.get_dofs_control_force(self._arm_dof_idx), expected_len=dof)
        if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd)) and np.all(np.isfinite(drive_torque))):
            raise RuntimeError("simulation returned non-finite joint state or control force")

        model_gravity = self._arm_controller.compute_gravity(q)
        friction_model = compute_sim_friction_model_nm(
            qd,
            damping_nm_s_per_rad=self._entity_damping,
            frictionloss_nm=self._entity_frictionloss,
            deadband_rad_s=self._config.friction_deadband_rad_s,
        )
        net_torque = drive_torque - friction_model

        reported = np.empty(dof, dtype=np.float64)
        regimes: list[JointTorqueRegime] = []
        rate_limit = self._config.fluctuation_rate_nm_s

        for j in range(dof):
            if abs(float(qd[j])) > self._config.move_speed_rad_s:
                self._hold_dwell_s[j] = 0.0
                self._disturbed_hold[j] = False
                self._prev_hold_net_nm[j] = np.nan
                regimes.append(JointTorqueRegime.MOVING)
                reported[j] = net_torque[j]
                continue

            if self._config.settle_time_s > 0.0 and self._hold_dwell_s[j] + 1e-12 < self._config.settle_time_s:
                self._hold_dwell_s[j] = min(self._config.settle_time_s, float(self._hold_dwell_s[j]) + dt)
                self._disturbed_hold[j] = False
                self._prev_hold_net_nm[j] = np.nan
                regimes.append(JointTorqueRegime.MOVING)
                reported[j] = net_torque[j]
                continue

            dev = abs(float(net_torque[j] - model_gravity[j]))
            band = float(self._static_band_nm[j])
            rate_exceeded = False
            prev_val = float(self._prev_hold_net_nm[j])
            if rate_limit is not None and math.isfinite(prev_val):
                rate_exceeded = abs(float(net_torque[j]) - prev_val) / dt > rate_limit
            self._prev_hold_net_nm[j] = float(net_torque[j])

            if self._disturbed_hold[j]:
                if not rate_exceeded and dev <= band * self._config.hysteresis_ratio:
                    self._disturbed_hold[j] = False
            elif rate_exceeded or dev > band:
                self._disturbed_hold[j] = True

            if self._disturbed_hold[j]:
                regimes.append(JointTorqueRegime.DISTURBED_HOLD)
                reported[j] = net_torque[j]
            else:
                regimes.append(JointTorqueRegime.STEADY_GRAVITY)
                reported[j] = model_gravity[j]

        rtoi = int(self._arm_controller.report_tau_or_i)
        if rtoi == 1:
            dynamics = self._arm_controller.dynamics
            assert dynamics is not None
            if dynamics.kt_output_nm_per_a is None:
                raise RuntimeError("report_tau_or_i=1 requires kt_output_nm_per_a on ArmController dynamics")
            reported_value = dynamics.torques_to_currents(drive_torque)
        else:
            reported_value = reported.copy()

        reading = JointTorqueReading(
            reported_torque_nm=reported,
            reported_value=reported_value,
            report_tau_or_i=rtoi,
            regimes=tuple(regimes),
            model_gravity_nm=np.asarray(model_gravity, dtype=np.float64),
            drive_torque_nm=drive_torque,
            friction_model_nm=friction_model,
            net_torque_nm=net_torque,
        )
        self._last_reading = reading
        return reading

    def get_joints_torque(self, *, dt_s: float | None = None) -> tuple[int, list[float]]:
        """Return ``(0, reported_torque_nm)`` matching ``XArmAPI.get_joints_torque()``."""

        reading = self.observe_step(dt_s=dt_s)
        return (ERROR_NONE, [float(v) for v in reading.reported_torque_nm])


def build_arm_torque_adapter(
    robot: Any,
    arm_dof_idx: Sequence[int],
    arm_controller: Any | None,
    config: ArmJointTorqueConfig | None = None,
) -> ArmJointTorqueAdapter | None:
    """Create a simulation ``ArmJointTorqueAdapter`` when the robot and controller support it."""
    if (
        arm_controller is None
        or getattr(arm_controller, "dynamics", None) is None
        or bool(getattr(arm_controller, "has_hardware_arm", False))
        or getattr(arm_controller, "_hardware_arm", None) is not None
        or not all(
            callable(getattr(robot, name, None))
            for name in ("get_dofs_position", "get_dofs_velocity", "get_dofs_control_force")
        )
    ):
        return None
    return ArmJointTorqueAdapter(robot, arm_dof_idx, arm_controller, config=config)

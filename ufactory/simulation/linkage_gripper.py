"""Shared calibrated linkage servo and Genesis adapter base for G2 and Robotiq 2F grippers."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np
import torch

from ufactory.robots.capabilities import GripperActuationKind
from ufactory.simulation.g2_model import checked
from ufactory.simulation.gripper_protocol import (
    ContinuousGripperCommand,
    GripperSimCapabilities,
    GripperSimCommand,
    GripperSimSample,
)

LINKAGE_MAX_RIGID_SUBSTEP_DT_S = 0.000625
# Genesis solver tuple:
# (timeconst, dampratio, dmin, dmax, width, midpoint, power).
LINKAGE_MIMIC_CONSTRAINT_SOL_PARAMS = (0.02, 1.0, 0.9, 0.95, 0.001, 0.5, 2.0)


def linkage_drive_for_gap_m(gap_m: torch.Tensor, geometry: Any, max_gap_m: float) -> torch.Tensor:
    """Invert linkage geometry from pad gap (m) to master drive joint angle (rad)."""
    g = geometry
    cosine = (gap_m.clamp(0.0, max_gap_m) / 2.0 - g.base_joint_y_m - g.pad_inner_y_m) / g.radius_m
    return (cosine.clamp(-1.0, 1.0).acos() - g.phase_rad).clamp(g.drive_lower_rad, g.drive_upper_rad)


def linkage_pad_gap_m(drive_rad: torch.Tensor, geometry: Any) -> torch.Tensor:
    """Forward linkage geometry from master drive joint angle (rad) to pad gap (m)."""
    g = geometry
    return 2.0 * (
        g.base_joint_y_m + g.finger_joint_y_m * drive_rad.cos() - g.finger_joint_z_m * drive_rad.sin() + g.pad_inner_y_m
    )


@dataclass(frozen=True)
class ControlOutput:
    """Per-step batched servo output consumed by single-env or RL Genesis runners."""

    position_rad: torch.Tensor
    velocity_rad_s: torch.Tensor
    reference_gap_mm: torch.Tensor
    integral_torque_nm: torch.Tensor
    torque_limit_nm: torch.Tensor


class LinkageServoController(ABC):
    """Rate-limited position/velocity servo with conditional PI anti-windup for linkage grippers."""

    def __init__(
        self,
        model: Any,
        *,
        open_gap_mm: float,
        open_gap_m: float,
        num_envs: int = 1,
        device: Any = "cpu",
        dtype: torch.dtype = torch.float64,
        initial_position_mm: float | None = None,
        kp: float,
        kv: float,
        ki: float,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.model = model
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dtype = dtype
        self.kp = checked(kp, 1e-9, 1e6, "kp")
        self.kv = checked(kv, 0, 1e6, "kv")
        self.ki = checked(ki, 0, 1e6, "ki")
        self.open_gap_mm = float(open_gap_mm)
        self.open_gap_m = float(open_gap_m)
        initial_raw = self.open_gap_mm if initial_position_mm is None else initial_position_mm
        initial = checked(initial_raw, 0.0, self.open_gap_mm, "initial_position_mm")
        self.reference_gap_mm = self._full(initial)
        self.position_mm = self._full(initial)
        self.speed_percent = self._full(50.0)
        self.force_percent = self._full(50.0)
        self.last_nonzero_speed_percent = self._full(50.0)
        self.integral_torque_nm = self._full(0.0)
        self._pause_pending = torch.zeros(num_envs, device=self.device, dtype=torch.bool)
        self._reverse_pending = self._pause_pending.clone()
        self._pause_start_limit_nm = self._full(0.0)
        self._pause_start_integral_nm = self._full(0.0)
        self._paused_hold_sign = self._full(0.0)

    def _full(self, value: float) -> torch.Tensor:
        return torch.full((self.num_envs,), float(value), device=self.device, dtype=self.dtype)

    def _vector(self, value: Any, name: str, *, size: int | None = None, bounds: tuple | None = None) -> torch.Tensor:
        size = self.num_envs if size is None else size
        tensor = torch.as_tensor(value, device=self.device, dtype=self.dtype)
        if tensor.ndim == 0:
            tensor = tensor.expand(size)
        if tensor.shape != (size,) or not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"{name} must be finite with shape ({size},) or scalar")
        if bounds is not None and not bool(((tensor >= bounds[0]) & (tensor <= bounds[1])).all()):
            raise ValueError(f"{name} must be within {bounds}")
        return tensor

    @abstractmethod
    def speed_mm_s(self, percent: torch.Tensor) -> torch.Tensor:
        """Map command ``speed_percent`` tensor to gap closing/opening speed in mm/s."""

    @property
    def requested_speed_mm_s(self) -> torch.Tensor:
        return self.speed_mm_s(self.speed_percent)

    @abstractmethod
    def force_n(self) -> torch.Tensor:
        """Evaluate target static clamping force (N) per environment."""

    @abstractmethod
    def force_lookup(self, env: int = 0) -> Any:
        """Calibration lookup of one environment, for telemetry."""

    @property
    def torque_limit_nm(self) -> torch.Tensor:
        return self.force_n() * self.model.reference_jacobian_m_rad

    def drive_for_gap_mm(self, gap: torch.Tensor) -> torch.Tensor:
        return linkage_drive_for_gap_m(gap / 1000.0, self.model.linkage, self.open_gap_m)

    def gap_mm(self, q: torch.Tensor) -> torch.Tensor:
        return 1000.0 * linkage_pad_gap_m(q, self.model.linkage)

    def command(
        self,
        position_mm: Any,
        speed_percent: Any = 50.0,
        force_percent: Any = 50.0,
        *,
        envs_idx: Any = None,
    ) -> None:
        # Validate the whole command before changing any controller state.
        idx = slice(None) if envs_idx is None else envs_idx
        size = self.position_mm[idx].numel()
        position = self._vector(position_mm, "position_mm", size=size, bounds=(0.0, self.open_gap_mm))
        speed = self._vector(speed_percent, "speed_percent", size=size, bounds=(0.0, 100.0))
        force = self._vector(force_percent, "force_percent", size=size, bounds=(1.0, 100.0))
        old_limit = self.torque_limit_nm[idx]
        old_direction = self.position_mm[idx] - self.reference_gap_mm[idx]
        new_direction = position - self.reference_gap_mm[idx]
        reverse = (speed > 0.0) & (
            (old_direction * new_direction < 0.0) | (new_direction * self.integral_torque_nm[idx] > 0.0)
        )
        pause = (speed == 0.0) & (self.speed_percent[idx] > 0.0)
        self._reverse_pending[idx] |= reverse
        self.integral_torque_nm[idx] = torch.where(reverse, 0.0, self.integral_torque_nm[idx])
        self._pause_pending[idx] |= pause
        self._pause_start_limit_nm[idx] = torch.where(pause, old_limit, self._pause_start_limit_nm[idx])
        self._pause_start_integral_nm[idx] = torch.where(
            pause, self.integral_torque_nm[idx], self._pause_start_integral_nm[idx]
        )
        self.last_nonzero_speed_percent[idx] = torch.where(speed > 0.0, speed, self.last_nonzero_speed_percent[idx])
        self._paused_hold_sign[idx] = torch.where(speed > 0.0, 0.0, self._paused_hold_sign[idx])
        self.position_mm[idx], self.speed_percent[idx], self.force_percent[idx] = position, speed, force
        limit = self.torque_limit_nm[idx]
        self.integral_torque_nm[idx] = self.integral_torque_nm[idx].clamp(-limit, limit)

    def reset(
        self,
        envs_idx: Any = None,
        *,
        position_mm: Any = None,
        target_mm: Any = None,
        prime: bool = False,
    ) -> None:
        """Reset the reference; optionally seed a saturated pre-held grasp."""
        idx = slice(None) if envs_idx is None else envs_idx
        size = self.position_mm[idx].numel()
        pos_val = self.open_gap_mm if position_mm is None else position_mm
        position = self._vector(pos_val, "position_mm", size=size, bounds=(0.0, self.open_gap_mm))
        target = (
            position
            if target_mm is None
            else self._vector(target_mm, "target_mm", size=size, bounds=(0.0, self.open_gap_mm))
        )
        self.reference_gap_mm[idx], self.position_mm[idx] = position, target
        self.integral_torque_nm[idx] = -torch.sign(target - position) * self.torque_limit_nm[idx] if prime else 0.0
        self._pause_pending[idx] = self._reverse_pending[idx] = False
        self._pause_start_limit_nm[idx] = self._pause_start_integral_nm[idx] = self._paused_hold_sign[idx] = 0.0

    def update(
        self,
        position_rad: Any,
        velocity_rad_s: Any,
        dt: float = 0.02,
        *,
        measured_gap_mm: Any = None,
    ) -> ControlOutput:
        q = self._vector(position_rad, "position_rad")
        velocity = self._vector(velocity_rad_s, "velocity_rad_s")
        dt = checked(dt, 1e-12, 1e6, "dt")
        measured = self.gap_mm(q) if measured_gap_mm is None else self._vector(measured_gap_mm, "measured_gap_mm")
        measured = measured.clamp(0.0, self.open_gap_mm)
        limit = self.torque_limit_nm
        old_q_ref = self.drive_for_gap_mm(self.reference_gap_mm)
        self.reference_gap_mm = torch.where(self._reverse_pending, measured, self.reference_gap_mm)
        self.integral_torque_nm = torch.where(self._reverse_pending, 0.0, self.integral_torque_nm)
        self._reverse_pending.zero_()
        # Transfer the proportional preload into the integral before
        # freezing at the measured position. This preserves grasp effort
        # and also stops a moving, unloaded position reference.
        preload = self._pause_start_integral_nm + self.kp * (old_q_ref - q)
        self.integral_torque_nm = torch.where(self._pause_pending, preload, self.integral_torque_nm)
        hold_sign = torch.where(
            (velocity.abs() <= 0.02) & (preload.abs() >= 0.95 * self._pause_start_limit_nm),
            preload.sign(),
            0.0,
        )
        self._paused_hold_sign = torch.where(self._pause_pending, hold_sign, self._paused_hold_sign)
        # Moving mimic joints can have a transient pad-position offset.
        # Freeze the physical gap during a stroke; a stopped grasp keeps
        # its joint posture and preload rather than unloading this offset.
        paused_gap = torch.where(velocity.abs() > 0.02, measured, self.gap_mm(q).clamp(0.0, self.open_gap_mm))
        self.reference_gap_mm = torch.where(self._pause_pending, paused_gap, self.reference_gap_mm)
        self._pause_pending.zero_()
        previous_q_ref = self.drive_for_gap_mm(self.reference_gap_mm)
        travel = self.speed_mm_s(self.speed_percent) * dt
        self.reference_gap_mm = self.reference_gap_mm + (self.position_mm - self.reference_gap_mm).clamp(
            -travel, travel
        )
        q_ref = self.drive_for_gap_mm(self.reference_gap_mm)
        v_ref = (q_ref - previous_q_ref) / dt
        error = q_ref - q
        integral = self.integral_torque_nm.clamp(-limit, limit)
        candidate = (integral + self.ki * error * dt).clamp(-limit, limit)
        candidate_total = self.kp * error + self.kv * (v_ref - velocity) + candidate
        # Permit integration that unwinds saturation; stop integration which
        # pushes an already saturated command further against the limit.
        integral = torch.where(
            (candidate_total.abs() <= limit) | (error * candidate_total <= 0.0),
            candidate,
            integral,
        )
        # A stalled saturated grasp needs its holding effort after pause.
        # Preserve the frozen trajectory, and refer the torque preload to
        # the current joint posture. A force change then changes the cap
        # without a fixed position reference cancelling the added effort.
        holding = (self.speed_percent == 0.0) & (self._paused_hold_sign != 0.0)
        self.integral_torque_nm = torch.where(holding, self._paused_hold_sign * limit, integral)
        target = torch.where(holding, q, q_ref) + self.integral_torque_nm / self.kp
        return ControlOutput(
            target,
            torch.where(holding, 0.0, v_ref),
            self.reference_gap_mm.clone(),
            self.integral_torque_nm.clone(),
            limit,
        )


def validate_linkage_contact_substeps(
    *,
    dt: float,
    substeps: int,
    profile_name: str,
    label: str,
    max_substep_dt_s: float = LINKAGE_MAX_RIGID_SUBSTEP_DT_S,
) -> float:
    """Enforce the conservative rigid substep ceiling for linkage mimic constraints."""
    dt = float(dt)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"{label} contact scene dt must be finite and positive")
    if isinstance(substeps, bool) or not isinstance(substeps, Integral):
        raise ValueError(f"{label} contact scene substeps must be a positive integer")
    normalized_substeps = int(substeps)
    if normalized_substeps < 1:
        raise ValueError(f"{label} contact scene substeps must be a positive integer")
    substep_dt = dt / normalized_substeps
    if substep_dt > max_substep_dt_s + 1e-15:
        required_substeps = math.ceil(dt / max_substep_dt_s)
        raise ValueError(
            f"The {profile_name} project policy requires a rigid substep no longer than "
            f"0.625 ms; dt={dt:g}s with substeps={normalized_substeps} "
            f"gives {substep_dt * 1000.0:g} ms. Use at least {required_substeps} substeps."
        )
    return substep_dt


def configure_linkage_mimic_constraints(
    robot: Any,
    *,
    equality_names: frozenset[str],
    profile_name: str,
    label: str,
    sol_params: tuple[float, ...] = LINKAGE_MIMIC_CONSTRAINT_SOL_PARAMS,
) -> int:
    """Apply and verify the compliant solver profile across all five mimic equalities."""
    sol = np.asarray(sol_params, dtype=np.float64)
    equalities = {str(equality.name): equality for equality in robot.equalities}
    missing = sorted(equality_names - equalities.keys())
    if missing:
        raise RuntimeError(f"{profile_name} is missing {label} mimic equalities: {', '.join(missing)}")
    for name in sorted(equality_names):
        equalities[name].set_sol_params(sol)
    return len(equality_names)


def linkage_pad_normal(link: Any) -> torch.Tensor:
    """World-frame closing normal (local +Y) of one finger link."""
    from genesis.utils.geom import transform_by_quat

    quat = link.get_quat()
    return transform_by_quat(quat.new_tensor((0.0, 1.0, 0.0)), quat)


def linkage_pad_centers(linkage: Any, left: Any, right: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute world-frame pad center positions for left and right finger links."""
    from genesis.utils.geom import transform_by_quat

    centers = []
    for link, y in ((left, linkage.pad_inner_y_m), (right, -linkage.pad_inner_y_m)):
        position = link.get_pos()
        point = position.new_tensor((0.0, y, linkage.pad_center_z_m))
        centers.append(position + transform_by_quat(point, link.get_quat()))
    return centers[0], centers[1]


def linkage_measured_gap_mm(linkage: Any, left: Any, right: Any, axis_link: Any = None) -> torch.Tensor:
    """Actual pad separation along the tool's closing axis in millimetres."""
    from genesis.utils.geom import transform_by_quat

    a, b = linkage_pad_centers(linkage, left, right)
    # The pad normals remain parallel through the 1:1 mimic linkage.
    normal = transform_by_quat(a.new_tensor((0.0, 1.0, 0.0)), (axis_link or left).get_quat())
    return ((b - a) * normal).sum(dim=-1).abs() * 1000.0


def configure_linkage_drive(
    robot: Any,
    *,
    drive_joint_name: str,
    all_joint_names: tuple[str, ...],
    kp: float,
    kv: float,
    armature: float,
    damping: float = 0.05,
    frictionloss: float = 0.0,
) -> tuple[list[int], list[int]]:
    """Only the master drive joint is actuated; all five mimic joints remain passive."""
    drive = [robot.get_joint(drive_joint_name).dofs_idx_local[0]]
    all_idx = [robot.get_joint(name).dofs_idx_local[0] for name in all_joint_names]
    state = robot.get_dofs_position(drive)
    passive = [idx for idx in all_idx if idx not in drive]
    robot.control_dofs_force(state.new_zeros((*state.shape[:-1], len(passive))), passive)
    robot.set_dofs_kp(state.new_tensor([kp]), drive)
    robot.set_dofs_kv(state.new_tensor([kv]), drive)
    robot.set_dofs_armature(state.new_full((len(all_idx),), armature), all_idx)
    robot.set_dofs_damping(state.new_full((len(all_idx),), damping), all_idx)
    robot.set_dofs_frictionloss(state.new_full((len(all_idx),), frictionloss), all_idx)
    return drive, all_idx


def apply_linkage_batch_control(
    robot: Any,
    controller: LinkageServoController,
    drive_idx: list[int],
    gap_mm: torch.Tensor,
    dt: float,
) -> ControlOutput:
    """Requires ``RigidOptions(batch_dofs_info=True)`` for independent per-env force caps."""
    q = robot.get_dofs_position(drive_idx).squeeze(-1)
    velocity = robot.get_dofs_velocity(drive_idx).squeeze(-1)
    output = controller.update(q, velocity, dt, measured_gap_mm=gap_mm)
    limit = output.torque_limit_nm.unsqueeze(-1)
    robot.set_dofs_force_range(-limit, limit, drive_idx)
    robot.control_dofs_position_velocity(
        output.position_rad.unsqueeze(-1),
        output.velocity_rad_s.unsqueeze(-1),
        drive_idx,
    )
    return output


class LinkageGenesisController(ABC):
    """Single-environment linkage gripper adapter implementing :class:`SimGripperProtocol`."""

    def __init__(
        self,
        robot: Any,
        left: Any,
        right: Any,
        *,
        model: Any,
        controller: LinkageServoController,
        drive_joint_name: str,
        sim_capabilities: GripperSimCapabilities,
        physics_profile: str,
        open_gap_mm: float,
        axis_link: Any = None,
    ) -> None:
        self.robot, self.left, self.right = robot, left, right
        self.axis_link = axis_link
        self.model = model
        self.drive_idx = [robot.get_joint(drive_joint_name).dofs_idx_local[0]]
        self.controller = controller
        self.open_gap_mm = float(open_gap_mm)
        self.physics_profile = physics_profile
        self._capabilities = sim_capabilities
        self.last_limit: float | None = None
        self.output: ControlOutput | None = None

    @property
    def capabilities(self) -> GripperSimCapabilities:
        return self._capabilities

    def pad_centers(self) -> tuple[torch.Tensor, torch.Tensor]:
        return linkage_pad_centers(self.model.linkage, self.left, self.right)

    def gap_mm(self) -> float:
        return float(
            linkage_measured_gap_mm(self.model.linkage, self.left, self.right, self.axis_link).reshape(-1)[0].item()
        )

    @abstractmethod
    def sdk_position_counts(self, gap_mm: float) -> int:
        """Convert physical gap (mm) to SDK discrete position/register count."""

    @abstractmethod
    def _speed_percent_from_mm_s(self, speed_mm_s: float) -> float:
        """Convert Cartesian closing speed (mm/s) to nominal percentage [0..100]."""

    def reset(
        self,
        position_mm: float | GripperSimCommand | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(position_mm, ContinuousGripperCommand):
            pos = float(position_mm.gap_mm)
        elif position_mm is not None and not isinstance(position_mm, (int, float)):
            raise TypeError("LinkageGenesisController.reset expects gap_mm or ContinuousGripperCommand")
        else:
            pos = self.open_gap_mm if position_mm is None else float(position_mm)
        self.controller.reset(position_mm=pos, **kwargs)
        self.last_limit = None

    def command(self, position_mm: float, speed_percent: float = 50.0, force_percent: float = 50.0) -> None:
        self.controller.command(position_mm, speed_percent, force_percent)

    def send_command(self, cmd: GripperSimCommand) -> None:
        if not isinstance(cmd, ContinuousGripperCommand):
            raise TypeError(f"{type(self).__name__} requires ContinuousGripperCommand, got {type(cmd).__name__}")
        if cmd.speed_percent is not None:
            speed_percent = cmd.speed_percent
        elif cmd.speed_mm_s is not None:
            speed_percent = self._speed_percent_from_mm_s(cmd.speed_mm_s)
        else:
            speed_percent = 50.0
        # Always route through self.command so fault-injection tests monkeypatching .command() continue working.
        self.command(cmd.gap_mm, speed_percent, cmd.force_percent)

    def apply(self, dt: float = 0.02) -> ControlOutput:
        q = self.robot.get_dofs_position(self.drive_idx)
        velocity = self.robot.get_dofs_velocity(self.drive_idx)
        self.output = output = self.controller.update(
            float(q.reshape(-1)[0]), float(velocity.reshape(-1)[0]), dt, measured_gap_mm=self.gap_mm()
        )
        limit = float(output.torque_limit_nm[0])
        if limit != self.last_limit:
            self.robot.set_dofs_force_range(q.new_tensor([-limit]), q.new_tensor([limit]), self.drive_idx)
            self.last_limit = limit
        self.robot.control_dofs_position_velocity(
            torch.full_like(q, float(output.position_rad[0])),
            torch.full_like(q, float(output.velocity_rad_s[0])),
            self.drive_idx,
        )
        return output

    def sample_state(self) -> GripperSimSample:
        extra: dict[str, Any] = {}
        if self.output is not None:
            extra = {
                "reference_gap_mm": float(self.output.reference_gap_mm.reshape(-1)[0]),
                "torque_limit_nm": float(self.output.torque_limit_nm.reshape(-1)[0]),
                "integral_torque_nm": float(self.output.integral_torque_nm.reshape(-1)[0]),
            }
        return GripperSimSample(
            actuation_kind=GripperActuationKind.LINKAGE_SERVO,
            gap_mm=self.gap_mm(),
            extra=extra,
        )


class LinkageContactCollisionBackend:
    """Clamp preflight grasp envelope to ``object_width_m`` so object contact is allowed."""

    def __init__(
        self,
        backend: Any,
        *,
        model: Any,
        open_gap_m: float,
        drive_to_gap_m: Callable[[float], float],
        object_width_m: float,
        error_label: str,
    ) -> None:
        self.backend = backend
        self.model = model
        self._open_gap_m = float(open_gap_m)
        self._drive_to_gap_m = drive_to_gap_m
        if not 0.0 < object_width_m < self._open_gap_m:
            raise ValueError(f"{error_label} requires object width within (0, {self._open_gap_m * 1000.0:g}) mm")
        self.object_width_m = float(object_width_m)

    def _drive(self, drive: float | None) -> float:
        gap = self._open_gap_m if drive is None else self._drive_to_gap_m(drive)
        return float(self.model.linkage.drive_for_gap_m(max(gap, self.object_width_m)))

    def check(self, q_rad: Any, *, stage: str, gripper_drive: float | None = None) -> Any:
        return self.backend.check(q_rad, stage=stage, gripper_drive=self._drive(gripper_drive))

    def check_all(self, q_rad: Any, *, stage: str, gripper_drive: float | None = None) -> Any:
        return self.backend.check_all(q_rad, stage=stage, gripper_drive=self._drive(gripper_drive))

    def check_all_within_margin(
        self, q_rad: Any, *, stage: str, margin_m: float, gripper_drive: float | None = None
    ) -> Any:
        return self.backend.check_all_within_margin(
            q_rad, stage=stage, margin_m=margin_m, gripper_drive=self._drive(gripper_drive)
        )

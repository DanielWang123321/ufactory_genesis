"""Batched per-joint motor servo drive layer for Genesis simulation.

Models the single-axis motor-drive inner loop on UFACTORY arms:
1. Per-joint command transport delay ``delay_ms`` and 1st-order LPF ``lpf_tau_ms``;
2. Cascaded Position-P -> Velocity-PI with conditional anti-windup (eliminates
   static gravity/payload droop without URDF or payload knowledge);
3. Optional controller-side feedforward torque port ``feedforward_torque_nm``
   folded into Genesis's native ``control_dofs_position_velocity(q_ref, qd_ref)``
   so substep-rate PD feedback and implicit ``kv`` damping remain intact.

One batched Torch implementation serves both single-arm simulation (``num_envs=1``)
and GPU-parallel RL (``num_envs=B``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from ufactory.dynamics.calibration import DynamicsCalibration, apply_arm_joint_dynamics
from ufactory.robots.registry import get_profile_key_for_robot_name
from ufactory.robots.runtime import RobotRuntimeProfile

FloatTuple = tuple[float, ...]


@dataclass(frozen=True)
class JointServoLagSpec:
    """Per-joint servo pipeline lag parameters ``(pure_delay_ms, lpf_tau_ms)``."""

    delay_ms: FloatTuple
    lpf_tau_ms: FloatTuple


# Identified on ufactory_dynamics_dataset 0 kg D2/high runs (cmd_q -> actual_q, dt ~ 4 ms).
JOINT_SERVO_LAG_PRESETS: Mapping[str, JointServoLagSpec] = {
    "lite6": JointServoLagSpec(
        delay_ms=(32.0, 36.0, 36.0, 20.0, 36.0, 20.0),
        lpf_tau_ms=(46.0, 40.0, 40.0, 78.0, 36.0, 64.0),
    ),
    "xarm5_1305": JointServoLagSpec(
        delay_ms=(28.0, 28.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(56.0, 56.0, 56.0, 64.0, 64.0),
    ),
    "xarm6_1305": JointServoLagSpec(
        delay_ms=(28.0, 28.0, 28.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(54.0, 56.0, 56.0, 62.0, 62.0, 62.0),
    ),
    "xarm7_1305": JointServoLagSpec(
        delay_ms=(32.0, 28.0, 28.0, 28.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(60.0, 64.0, 64.0, 64.0, 64.0, 64.0, 62.0),
    ),
    "uf850": JointServoLagSpec(
        delay_ms=(20.0, 20.0, 20.0, 28.0, 28.0, 28.0),
        lpf_tau_ms=(58.0, 58.0, 58.0, 62.0, 54.0, 62.0),
    ),
}


def _validate_positive_tuple(values: Sequence[float], name: str, *, allow_zero: bool = False) -> FloatTuple:
    tup = tuple(float(v) for v in values)
    if not tup:
        raise ValueError(f"{name} must not be empty")
    for val in tup:
        if not math.isfinite(val) or (val < 0.0 if allow_zero else val <= 0.0):
            bound = "non-negative" if allow_zero else "positive"
            raise ValueError(f"{name} entries must be finite and {bound}, got {val!r}")
    return tup


@dataclass(frozen=True)
class JointServoConfig:
    """Configuration for :class:`JointServoDrive`."""

    kp: FloatTuple
    kv: FloatTuple
    effort_limits: FloatTuple
    integral_time_s: float | None = 0.08
    integral_limit_nm: FloatTuple | None = None
    delay_ms: FloatTuple | None = None
    lpf_tau_ms: FloatTuple | None = None
    velocity_limit_rad_s: FloatTuple | None = None

    def __post_init__(self) -> None:
        kp = _validate_positive_tuple(self.kp, "kp", allow_zero=False)
        dof = len(kp)
        kv = _validate_positive_tuple(self.kv, "kv", allow_zero=True)
        limits = _validate_positive_tuple(self.effort_limits, "effort_limits", allow_zero=False)
        if len(kv) != dof or len(limits) != dof:
            raise ValueError("kp, kv, and effort_limits must have matching DOF length")
        object.__setattr__(self, "kp", kp)
        object.__setattr__(self, "kv", kv)
        object.__setattr__(self, "effort_limits", limits)

        if self.integral_time_s is not None:
            ti = float(self.integral_time_s)
            if not math.isfinite(ti) or ti <= 0.0:
                raise ValueError(f"integral_time_s must be finite and positive (or None), got {self.integral_time_s!r}")
            object.__setattr__(self, "integral_time_s", ti)

        if self.integral_limit_nm is not None:
            ilim = _validate_positive_tuple(self.integral_limit_nm, "integral_limit_nm", allow_zero=True)
            if len(ilim) != dof:
                raise ValueError(f"integral_limit_nm expected {dof} values, got {len(ilim)}")
            object.__setattr__(self, "integral_limit_nm", ilim)

        if self.delay_ms is not None:
            dms = _validate_positive_tuple(self.delay_ms, "delay_ms", allow_zero=True)
            if len(dms) != dof:
                raise ValueError(f"delay_ms expected {dof} values, got {len(dms)}")
            object.__setattr__(self, "delay_ms", dms)

        if self.lpf_tau_ms is not None:
            tms = _validate_positive_tuple(self.lpf_tau_ms, "lpf_tau_ms", allow_zero=True)
            if len(tms) != dof:
                raise ValueError(f"lpf_tau_ms expected {dof} values, got {len(tms)}")
            object.__setattr__(self, "lpf_tau_ms", tms)

        if self.velocity_limit_rad_s is not None:
            vlim = _validate_positive_tuple(self.velocity_limit_rad_s, "velocity_limit_rad_s", allow_zero=False)
            if len(vlim) != dof:
                raise ValueError(f"velocity_limit_rad_s expected {dof} values, got {len(vlim)}")
            object.__setattr__(self, "velocity_limit_rad_s", vlim)

    @property
    def dof(self) -> int:
        return len(self.kp)


@dataclass(frozen=True)
class JointServoOutput:
    """Outputs produced by :meth:`JointServoDrive.step` for Genesis and telemetry."""

    position_ref_rad: torch.Tensor
    velocity_ref_rad_s: torch.Tensor
    filtered_target_q_rad: torch.Tensor
    filtered_target_qd_rad_s: torch.Tensor
    integral_torque_nm: torch.Tensor
    feedforward_torque_nm: torch.Tensor


class JointServoDrive:
    """Batched Torch per-joint servo drive supporting lag, cascaded P-PI, and feedforward."""

    def __init__(
        self,
        config: JointServoConfig,
        *,
        num_envs: int = 1,
        device: Any = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.config = config
        self.num_envs = int(num_envs)
        self.dof = config.dof
        self.device = torch.device(device)
        self.dtype = dtype

        self.kp = torch.tensor(config.kp, device=self.device, dtype=self.dtype)
        self.kv = torch.tensor(config.kv, device=self.device, dtype=self.dtype)
        self.k_pos = self.kp / self.kv.clamp_min(1e-9)
        self.effort_limits = torch.tensor(config.effort_limits, device=self.device, dtype=self.dtype)

        self.integral_time_s = config.integral_time_s
        self.integral_limit_nm = (
            self.effort_limits.clone()
            if config.integral_limit_nm is None
            else torch.tensor(config.integral_limit_nm, device=self.device, dtype=self.dtype)
        )
        self.velocity_limit_rad_s = (
            None
            if config.velocity_limit_rad_s is None
            else torch.tensor(config.velocity_limit_rad_s, device=self.device, dtype=self.dtype)
        )

        delay_ms = (0.0,) * self.dof if config.delay_ms is None else config.delay_ms
        lpf_tau_ms = (0.0,) * self.dof if config.lpf_tau_ms is None else config.lpf_tau_ms
        self.delay_ms = torch.tensor(delay_ms, device=self.device, dtype=self.dtype)
        self.lpf_tau_s = torch.tensor(lpf_tau_ms, device=self.device, dtype=self.dtype) * 1e-3
        self._has_pure_delay = bool((self.delay_ms > 0.0).any().item())
        self._has_lpf = bool((self.lpf_tau_s > 0.0).any().item())
        self._has_lag = self._has_pure_delay or self._has_lpf

        self.integral_torque_nm = torch.zeros((self.num_envs, self.dof), device=self.device, dtype=self.dtype)
        self._lpf_q = torch.zeros((self.num_envs, self.dof), device=self.device, dtype=self.dtype)
        self._lpf_qd = torch.zeros((self.num_envs, self.dof), device=self.device, dtype=self.dtype)
        self._prev_eff_q = torch.zeros((self.num_envs, self.dof), device=self.device, dtype=self.dtype)
        self._has_lpf_state = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._has_prev_eff = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._pending_init_q = torch.zeros((self.num_envs, self.dof), device=self.device, dtype=self.dtype)
        self._has_pending_init_q = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._needs_buf_seed = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        self._all_lpf_seeded: bool = False
        self._any_buf_needs_seed: bool = True

        self._buf_dt_s: float | None = None
        self._buf_len: int = 0
        self._ring_head: int = 0
        self._d_lo: torch.Tensor | None = None
        self._d_hi: torch.Tensor | None = None
        self._d_frac: torch.Tensor | None = None
        self._j_idx = torch.arange(self.dof, device=self.device, dtype=torch.long)
        self._delay_q_buf: torch.Tensor | None = None
        self._delay_qd_buf: torch.Tensor | None = None

    @classmethod
    def from_runtime_profile(
        cls,
        runtime_profile: RobotRuntimeProfile | Any,
        *,
        enable_delay: bool = False,
        enable_integral: bool = True,
        integral_time_s: float | None = 0.08,
        integral_limit_ratio: float = 1.0,
        kp_scale: float = 1.0,
        delay_ms: Sequence[float] | None = None,
        lpf_tau_ms: Sequence[float] | None = None,
        velocity_limit_rad_s: Sequence[float] | None = None,
        num_envs: int = 1,
        device: Any = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> JointServoDrive:
        """Instantiate :class:`JointServoDrive` from a :class:`RobotRuntimeProfile` or :class:`ResolvedRuntimeConfig`."""

        if not math.isfinite(integral_limit_ratio) or integral_limit_ratio < 0.0:
            raise ValueError("integral_limit_ratio must be finite and non-negative")
        key, kp, kv, _fl, _fu, efforts = _extract_arm_profile(runtime_profile, kp_scale=kp_scale)
        eff_ti = integral_time_s if enable_integral else None
        eff_delay: Sequence[float] | None = delay_ms
        eff_lpf: Sequence[float] | None = lpf_tau_ms
        if enable_delay and (eff_delay is None or eff_lpf is None):
            if key not in JOINT_SERVO_LAG_PRESETS:
                key = get_profile_key_for_robot_name(key)
            preset = JOINT_SERVO_LAG_PRESETS[key]
            if eff_delay is None:
                eff_delay = preset.delay_ms
            if eff_lpf is None:
                eff_lpf = preset.lpf_tau_ms
        ilim = tuple(float(e) * float(integral_limit_ratio) for e in efforts)
        cfg = JointServoConfig(
            kp=kp,
            kv=kv,
            effort_limits=efforts,
            integral_time_s=eff_ti,
            integral_limit_nm=ilim,
            delay_ms=eff_delay,
            lpf_tau_ms=eff_lpf,
            velocity_limit_rad_s=velocity_limit_rad_s,
        )
        return cls(cfg, num_envs=num_envs, device=device, dtype=dtype)

    @staticmethod
    def configure_entity(
        robot: Any,
        dof_idx: Sequence[int],
        *,
        runtime_profile: RobotRuntimeProfile | Any,
        dynamics_profile: str | None = None,
        dynamics_calibration: DynamicsCalibration | None = None,
        zero_joint_frictionloss: bool = False,
        kp_scale: float = 1.0,
    ) -> Any:
        """Apply arm PD gains, force range, and electromechanical joint dynamics to a Genesis entity."""

        _key, kp, kv, force_lower, force_upper, _eff = _extract_arm_profile(runtime_profile, kp_scale=kp_scale)
        robot.set_dofs_kp(np.asarray(kp, dtype=np.float32), dof_idx)
        robot.set_dofs_kv(np.asarray(kv, dtype=np.float32), dof_idx)
        robot.set_dofs_force_range(
            np.asarray(force_lower, dtype=np.float32),
            np.asarray(force_upper, dtype=np.float32),
            dof_idx,
        )
        return apply_arm_joint_dynamics(
            robot,
            dof_idx,
            runtime_profile,
            dynamics_profile=dynamics_profile,
            dynamics_calibration=dynamics_calibration,
            zero_joint_frictionloss=zero_joint_frictionloss,
        )

    def _to_batch(self, value: Any, name: str) -> torch.Tensor:
        t = torch.as_tensor(value, device=self.device, dtype=self.dtype)
        if t.ndim == 1 and self.num_envs == 1 and t.numel() == self.dof:
            t = t.unsqueeze(0)
        if t.shape != (self.num_envs, self.dof):
            raise ValueError(f"{name} expected shape ({self.num_envs}, {self.dof}), got {tuple(t.shape)}")
        return t

    def _to_subset(self, value: Any, count: int, name: str) -> torch.Tensor:
        t = torch.as_tensor(value, device=self.device, dtype=self.dtype)
        if t.ndim == 1 and t.numel() == self.dof:
            t = t.unsqueeze(0).expand(count, -1)
        if t.shape != (count, self.dof):
            raise ValueError(f"{name} expected shape ({count}, {self.dof}) or ({self.dof},), got {tuple(t.shape)}")
        return t

    def _ensure_delay_buffers(self, dt_s: float, fallback_q: torch.Tensor) -> None:
        if not self._has_pure_delay:
            return
        if (
            self._delay_q_buf is not None
            and self._buf_dt_s is not None
            and math.isclose(self._buf_dt_s, dt_s, rel_tol=1e-9)
        ):
            return
        delay_steps = (self.delay_ms * 1e-3) / float(dt_s)
        d_lo = torch.floor(delay_steps).to(torch.long)
        d_hi = d_lo + 1
        d_frac = (delay_steps - d_lo.to(self.dtype)).clamp(0.0, 1.0)
        max_d = int(d_hi.max().item())
        buf_len = max_d + 1

        init_q = torch.where(self._has_pending_init_q[:, None], self._pending_init_q, fallback_q)
        self._delay_q_buf = init_q.unsqueeze(1).expand(self.num_envs, buf_len, self.dof).contiguous()
        self._delay_qd_buf = torch.zeros((self.num_envs, buf_len, self.dof), device=self.device, dtype=self.dtype)
        self._d_lo = d_lo
        self._d_hi = d_hi
        self._d_frac = d_frac
        self._buf_len = buf_len
        self._buf_dt_s = float(dt_s)
        self._ring_head = 0
        self._needs_buf_seed.fill_(False)
        self._any_buf_needs_seed = False

    def reset(
        self,
        envs_idx: Any = None,
        *,
        initial_q: Any = None,
        initial_tau_i: Any = None,
    ) -> None:
        """Reset delay lines, LPF state, and integral torque for all or selected environments."""

        if envs_idx is None:
            idx: Any = slice(None)
            count = self.num_envs
        else:
            idx_t = torch.as_tensor(envs_idx, device=self.device)
            if idx_t.dtype == torch.bool:
                count = int(idx_t.sum().item())
                if count == 0:
                    return
                idx = idx_t
            else:
                idx_long = idx_t.to(torch.long).reshape(-1)
                count = int(idx_long.numel())
                if count == 0:
                    return
                idx = idx_long

        if initial_q is not None:
            q_init = self._to_subset(initial_q, count, "initial_q")
            self._pending_init_q[idx] = q_init
            self._has_pending_init_q[idx] = True
            self._lpf_q[idx] = q_init
            self._has_lpf_state[idx] = True
            self._prev_eff_q[idx] = q_init
            self._has_prev_eff[idx] = True
            self._needs_buf_seed[idx] = False
            if self._delay_q_buf is not None:
                self._delay_q_buf[idx] = q_init.unsqueeze(1)
            if envs_idx is None:
                self._all_lpf_seeded = True
                self._any_buf_needs_seed = False
        else:
            self._pending_init_q[idx] = 0.0
            self._has_pending_init_q[idx] = False
            self._lpf_q[idx] = 0.0
            self._has_lpf_state[idx] = False
            self._prev_eff_q[idx] = 0.0
            self._has_prev_eff[idx] = False
            self._needs_buf_seed[idx] = True
            self._all_lpf_seeded = False
            self._any_buf_needs_seed = True

        self._lpf_qd[idx] = 0.0
        if self._delay_qd_buf is not None:
            self._delay_qd_buf[idx] = 0.0

        if initial_tau_i is not None:
            tau_init = self._to_subset(initial_tau_i, count, "initial_tau_i")
            self.integral_torque_nm[idx] = torch.clamp(tau_init, -self.integral_limit_nm, self.integral_limit_nm)
        else:
            self.integral_torque_nm[idx] = 0.0

    def step(
        self,
        target_q: Any,
        actual_q: Any,
        actual_qd: Any,
        *,
        dt_s: float,
        target_qd: Any = None,
        feedforward_torque_nm: Any = None,
    ) -> JointServoOutput:
        """Advance servo lag, cascaded P-PI integral state, and compute Genesis references."""

        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")

        cmd_q = self._to_batch(target_q, "target_q")
        act_q = self._to_batch(actual_q, "actual_q")
        act_qd = self._to_batch(actual_qd, "actual_qd")
        cmd_qd = None if target_qd is None else self._to_batch(target_qd, "target_qd")
        tau_ff = (
            torch.zeros((self.num_envs, self.dof), device=self.device, dtype=self.dtype)
            if feedforward_torque_nm is None
            else self._to_batch(feedforward_torque_nm, "feedforward_torque_nm")
        )

        # Initialize uninitialized LPF/delay histories smoothly from the first command.
        if not self._all_lpf_seeded:
            seed_q = torch.where(self._has_pending_init_q[:, None], self._pending_init_q, cmd_q)
            self._lpf_q = torch.where(self._has_lpf_state[:, None], self._lpf_q, seed_q)
            self._has_lpf_state.fill_(True)
            self._all_lpf_seeded = True

        self._ensure_delay_buffers(float(dt_s), cmd_q)
        if self._has_pure_delay and self._any_buf_needs_seed:
            assert self._delay_q_buf is not None
            assert self._delay_qd_buf is not None
            mask = self._needs_buf_seed
            self._delay_q_buf[mask] = cmd_q[mask].unsqueeze(1)
            self._delay_qd_buf[mask] = 0.0
            self._needs_buf_seed.fill_(False)
            self._any_buf_needs_seed = False

        # 1. Per-joint pure delay
        if self._has_pure_delay:
            assert self._delay_q_buf is not None
            assert self._delay_qd_buf is not None
            assert self._d_lo is not None and self._d_hi is not None and self._d_frac is not None
            head = self._ring_head
            buf_len = self._buf_len
            self._delay_q_buf[:, head, :] = cmd_q
            if cmd_qd is not None:
                self._delay_qd_buf[:, head, :] = cmd_qd
            else:
                self._delay_qd_buf[:, head, :] = 0.0
            idx_lo = (head - self._d_lo) % buf_len
            idx_hi = (head - self._d_hi) % buf_len
            q_lo = self._delay_q_buf[:, idx_lo, self._j_idx]
            q_hi = self._delay_q_buf[:, idx_hi, self._j_idx]
            delayed_q = q_lo + self._d_frac * (q_hi - q_lo)
            if cmd_qd is not None:
                qd_lo = self._delay_qd_buf[:, idx_lo, self._j_idx]
                qd_hi = self._delay_qd_buf[:, idx_hi, self._j_idx]
                delayed_qd: torch.Tensor | None = qd_lo + self._d_frac * (qd_hi - qd_lo)
            else:
                delayed_qd = None
            self._ring_head = (head + 1) % buf_len
        else:
            delayed_q = cmd_q
            delayed_qd = cmd_qd

        # 2. Per-joint 1st-order low-pass filter
        if self._has_lpf:
            alpha = float(dt_s) / (self.lpf_tau_s + float(dt_s))
            self._lpf_q = self._lpf_q + alpha * (delayed_q - self._lpf_q)
            q_eff = self._lpf_q.clone()
            if delayed_qd is not None:
                self._lpf_qd = self._lpf_qd + alpha * (delayed_qd - self._lpf_qd)
                qd_eff = self._lpf_qd.clone()
            else:
                qd_eff = torch.where(
                    self._has_prev_eff[:, None],
                    (q_eff - self._prev_eff_q) / float(dt_s),
                    torch.zeros_like(q_eff),
                )
        else:
            q_eff = delayed_q
            if delayed_qd is not None:
                qd_eff = delayed_qd
            elif self._has_pure_delay:
                qd_eff = torch.where(
                    self._has_prev_eff[:, None],
                    (q_eff - self._prev_eff_q) / float(dt_s),
                    torch.zeros_like(q_eff),
                )
            else:
                qd_eff = torch.zeros_like(q_eff)

        self._prev_eff_q.copy_(q_eff)
        self._has_prev_eff.fill_(True)

        # 3. Cascaded Position-P -> Velocity-PI with conditional anti-windup
        v_ref = self.k_pos * (q_eff - act_q) + qd_eff
        if self.velocity_limit_rad_s is not None:
            v_ref = torch.clamp(v_ref, -self.velocity_limit_rad_s, self.velocity_limit_rad_s)

        if self.integral_time_s is not None:
            v_err = v_ref - act_qd
            k_iv = self.kv / self.integral_time_s
            cand_i = torch.clamp(
                self.integral_torque_nm + k_iv * v_err * float(dt_s),
                -self.integral_limit_nm,
                self.integral_limit_nm,
            )
            cand_tot = self.kv * v_err + cand_i + tau_ff
            allow = (cand_tot.abs() <= self.effort_limits) | (v_err * cand_tot <= 0.0)
            self.integral_torque_nm = torch.where(allow, cand_i, self.integral_torque_nm)

        pos_ref = q_eff + (self.integral_torque_nm + tau_ff) / self.kp
        return JointServoOutput(
            position_ref_rad=pos_ref,
            velocity_ref_rad_s=qd_eff,
            filtered_target_q_rad=q_eff,
            filtered_target_qd_rad_s=qd_eff,
            integral_torque_nm=self.integral_torque_nm.clone(),
            feedforward_torque_nm=tau_ff,
        )

    def apply(self, robot: Any, dof_idx: Sequence[int], output: JointServoOutput) -> None:
        """Send servo references to Genesis using ``control_dofs_position_velocity``."""

        pos = output.position_ref_rad
        vel = output.velocity_ref_rad_s
        if self.num_envs == 1 and int(getattr(robot, "n_envs", 0)) == 0:
            pos = pos[0]
            vel = vel[0]
        robot.control_dofs_position_velocity(pos, vel, dof_idx)


def _as_numpy_f64(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _extract_arm_profile(
    arm_source: Any,
    *,
    kp_scale: float = 1.0,
) -> tuple[str, FloatTuple, FloatTuple, FloatTuple, FloatTuple, FloatTuple]:
    scale = float(kp_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"kp_scale must be finite and positive, got {kp_scale!r}")
    arm = getattr(arm_source, "arm", None)
    if arm is None:
        raise ValueError(f"Unsupported arm profile object: {type(arm_source)!r}")
    model = getattr(arm_source, "model", None)
    robot = getattr(arm_source, "robot", None)
    if model is not None and hasattr(model, "key"):
        robot_key = str(model.key)
    elif robot is not None and hasattr(robot, "key"):
        robot_key = str(robot.key)
    else:
        raise ValueError(f"Unsupported arm profile object without model/robot key: {type(arm_source)!r}")
    kp = tuple(float(v) * scale for v in arm.kp)
    kv = tuple(float(v) for v in arm.kv)
    force_lower = tuple(float(v) for v in (arm.force_lower_nm if hasattr(arm, "force_lower_nm") else arm.force_lower))
    force_upper = tuple(float(v) for v in (arm.force_upper_nm if hasattr(arm, "force_upper_nm") else arm.force_upper))
    efforts = tuple(float(v) for v in (arm.effort_limits_nm if hasattr(arm, "effort_limits_nm") else arm.effort_limits))
    return robot_key, kp, kv, force_lower, force_upper, efforts


def reset_arm_servo(
    arm_servo: JointServoDrive | None,
    initial_q: Any,
    *,
    arm_controller: Any | None = None,
    seed_gravity_integral: bool = True,
) -> None:
    """Reset ``arm_servo`` at ``initial_q``, optionally pre-seeding its integrator with ``G(initial_q)``."""

    if arm_servo is None:
        return
    q0_arr = _as_numpy_f64(initial_q)
    q0_reset = q0_arr.reshape(-1) if (q0_arr.ndim == 2 and q0_arr.shape[0] == 1 and arm_servo.num_envs == 1) else q0_arr
    tau_g0: np.ndarray | None = None
    if (
        seed_gravity_integral
        and arm_servo.integral_time_s is not None
        and getattr(arm_controller, "dynamics", None) is not None
    ):
        if q0_reset.ndim == 1:
            tau_g0 = arm_controller.compute_gravity(q0_reset)
        elif q0_reset.ndim == 2:
            tau_g0 = np.stack([arm_controller.compute_gravity(row) for row in q0_reset], axis=0)
    arm_servo.reset(initial_q=q0_reset, initial_tau_i=tau_g0)


def step_arm_servo(
    robot: Any,
    arm_dof_idx: Sequence[int],
    target_q: Any,
    *,
    dt_s: float,
    arm_servo: JointServoDrive | None = None,
    target_qd: Any = None,
    arm_controller: Any | None = None,
    enable_feedforward: bool = False,
) -> JointServoOutput | None:
    """Step ``arm_servo`` and apply to Genesis, or fall back to pure PD if ``arm_servo`` is ``None``."""

    if arm_servo is None:
        robot.control_dofs_position(target_q, arm_dof_idx)
        return None
    q_meas = robot.get_dofs_position(arm_dof_idx)
    qd_meas = robot.get_dofs_velocity(arm_dof_idx)
    tau_ff: np.ndarray | None = None
    if enable_feedforward and getattr(arm_controller, "dynamics", None) is not None:
        q_np = _as_numpy_f64(q_meas)
        if arm_servo.num_envs == 1:
            tau_ff = arm_controller.compute_gravity(q_np.reshape(arm_servo.dof))
        else:
            tau_ff = np.stack(
                [arm_controller.compute_gravity(row) for row in q_np.reshape(arm_servo.num_envs, arm_servo.dof)],
                axis=0,
            )
    output = arm_servo.step(
        target_q,
        q_meas,
        qd_meas,
        dt_s=dt_s,
        target_qd=target_qd,
        feedforward_torque_nm=tau_ff,
    )
    arm_servo.apply(robot, arm_dof_idx, output)
    return output


__all__ = [
    "JOINT_SERVO_LAG_PRESETS",
    "JointServoConfig",
    "JointServoDrive",
    "JointServoLagSpec",
    "JointServoOutput",
    "reset_arm_servo",
    "step_arm_servo",
]

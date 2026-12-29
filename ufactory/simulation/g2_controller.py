"""Rate-limited position/velocity servo with conditional PI anti-windup.

Only joint position/velocity and optional pad position are inputs.
Contact force is not fed back.
The output position bias lets Genesis evaluate the PD term every substep.

One Torch implementation with independent state per environment: RL uses a
GPU batch, single scenes use ``num_envs=1`` on the CPU in float64.
"""

from __future__ import annotations

from typing import Any

import torch

from ufactory.grippers.g2 import G2LinkageGeometry, g2_gripper_defaults, g2_linkage_geometry
from ufactory.simulation.g2_model import G2_KI, ForceLookup, G2Model, checked, g2_default_pd_gains
from ufactory.simulation.linkage_gripper import (
    ControlOutput,
    LinkageServoController,
    linkage_drive_for_gap_m,
    linkage_pad_gap_m,
)


def drive_for_gap_m(gap_m: torch.Tensor, geometry: G2LinkageGeometry | None = None) -> torch.Tensor:
    geom = g2_linkage_geometry() if geometry is None else geometry
    return linkage_drive_for_gap_m(gap_m, geom, g2_gripper_defaults().open_gap_m)


def pad_gap_m(drive_rad: torch.Tensor, geometry: G2LinkageGeometry | None = None) -> torch.Tensor:
    geom = g2_linkage_geometry() if geometry is None else geometry
    return linkage_pad_gap_m(drive_rad, geom)


class G2Controller(LinkageServoController):
    """Calibrated G2 servo; every state and output is a ``(num_envs,)`` tensor."""

    def __init__(
        self,
        model: G2Model,
        *,
        num_envs: int = 1,
        device: Any = "cpu",
        dtype: torch.dtype = torch.float64,
        initial_position_mm: float | None = None,
        kp: float | None = None,
        kv: float | None = None,
        ki: float = G2_KI,
    ) -> None:
        default_kp, default_kv = g2_default_pd_gains()
        open_gap_m = g2_gripper_defaults().open_gap_m
        open_gap_mm = open_gap_m * 1000.0
        super().__init__(
            model,
            open_gap_mm=open_gap_mm,
            open_gap_m=open_gap_m,
            num_envs=num_envs,
            device=device,
            dtype=dtype,
            initial_position_mm=open_gap_mm if initial_position_mm is None else initial_position_mm,
            kp=default_kp if kp is None else kp,
            kv=default_kv if kv is None else kv,
            ki=ki,
        )
        self._speeds = torch.tensor(model.curve.speeds, device=self.device, dtype=dtype)
        # Use the union of knots; interpolation at every original knot retains
        # all sharp changes and plateaus even if speed curves have unequal knots.
        currents = sorted({c for points in model.curve.points.values() for c in points})
        self._currents = torch.tensor(currents, device=self.device, dtype=dtype)
        self._forces = torch.tensor(
            [[model.curve._at_speed(rpm, current) for current in currents] for rpm in model.curve.speeds],
            device=self.device,
            dtype=dtype,
        )

    @staticmethod
    def speed_mm_s(percent: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return torch.where(percent > 0, (2.25 * percent).clamp_min(15), 0.0)

    @staticmethod
    def sdk_speed_rpm(speed_mm_s: torch.Tensor) -> torch.Tensor:
        return torch.where(speed_mm_s > 0, torch.trunc((speed_mm_s * 60 / 9.88235 + 140) / 0.4), 0.0)

    @property
    def requested_speed_rpm(self) -> torch.Tensor:
        return self.sdk_speed_rpm(self.requested_speed_mm_s)

    def _force_rpm(self) -> torch.Tensor:
        # The force curve keeps the last moving speed while position feed is paused.
        return self.sdk_speed_rpm(self.speed_mm_s(self.last_nonzero_speed_percent))

    def force_n(self) -> torch.Tensor:
        rpm = self._force_rpm().clamp_max(3500)
        hi = torch.searchsorted(self._speeds, rpm.contiguous()).clamp(1, len(self._speeds) - 1)
        lo = hi - 1
        ratio = (rpm - self._speeds[lo]) / (self._speeds[hi] - self._speeds[lo])
        chi = torch.searchsorted(self._currents, self.force_percent.contiguous()).clamp(1, len(self._currents) - 1)
        clo = chi - 1
        cr = (self.force_percent - self._currents[clo]) / (self._currents[chi] - self._currents[clo])
        a = torch.lerp(self._forces[lo, clo], self._forces[lo, chi], cr)
        b = torch.lerp(self._forces[hi, clo], self._forces[hi, chi], cr)
        return torch.lerp(a, b, ratio)

    def force_lookup(self, env: int = 0) -> ForceLookup:
        """Calibration lookup of one environment, for telemetry."""
        return self.model.curve.lookup(float(self._force_rpm()[env]), float(self.force_percent[env]))

    def reset(
        self, envs_idx: Any = None, *, position_mm: Any = None, target_mm: Any = None, prime: bool = False
    ) -> None:
        """Reset the reference; optionally seed a saturated pre-held grasp."""
        super().reset(envs_idx=envs_idx, position_mm=position_mm, target_mm=target_mm, prime=prime)


__all__ = [
    "ControlOutput",
    "G2Controller",
    "checked",
    "drive_for_gap_m",
    "pad_gap_m",
]

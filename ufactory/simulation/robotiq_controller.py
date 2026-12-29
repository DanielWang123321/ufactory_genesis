"""Rate-limited position/velocity servo with conditional PI anti-windup for Robotiq 2F."""

from __future__ import annotations

from typing import Any

import torch

from ufactory.grippers.robotiq import RobotiqLinkageGeometry
from ufactory.simulation.linkage_gripper import (
    ControlOutput,
    LinkageServoController,
    linkage_drive_for_gap_m,
    linkage_pad_gap_m,
)
from ufactory.simulation.robotiq_model import (
    ROBOTIQ_KI,
    RobotiqForceLookup,
    RobotiqModel,
    robotiq_default_pd_gains,
)


def robotiq_drive_for_gap_m(gap_m: torch.Tensor, geometry: RobotiqLinkageGeometry, max_gap_m: float) -> torch.Tensor:
    return linkage_drive_for_gap_m(gap_m, geometry, max_gap_m)


def robotiq_pad_gap_m(drive_rad: torch.Tensor, geometry: RobotiqLinkageGeometry) -> torch.Tensor:
    return linkage_pad_gap_m(drive_rad, geometry)


class RobotiqController(LinkageServoController):
    """Calibrated Robotiq 2F-85 / 2F-140 servo; every state and output is ``(num_envs,)``."""

    def __init__(
        self,
        model: RobotiqModel,
        *,
        num_envs: int = 1,
        device: Any = "cpu",
        dtype: torch.dtype = torch.float64,
        initial_position_mm: float | None = None,
        kp: float | None = None,
        kv: float | None = None,
        ki: float = ROBOTIQ_KI,
    ) -> None:
        default_kp, default_kv = robotiq_default_pd_gains(model.spec.adapter)
        super().__init__(
            model,
            open_gap_mm=float(model.spec.open_gap_mm),
            open_gap_m=float(model.spec.open_gap_m),
            num_envs=num_envs,
            device=device,
            dtype=dtype,
            initial_position_mm=initial_position_mm,
            kp=default_kp if kp is None else kp,
            kv=default_kv if kv is None else kv,
            ki=ki,
        )

    def speed_mm_s(self, percent: torch.Tensor) -> torch.Tensor:
        lo = self.model.spec.speed_min_mm_s
        hi = self.model.spec.speed_max_mm_s
        scaled = lo + (percent / 100.0) * (hi - lo)
        return torch.where(percent > 0.0, scaled, 0.0)

    def force_n(self) -> torch.Tensor:
        lo = self.model.spec.force_min_n
        hi = self.model.spec.force_max_n
        return lo + ((self.force_percent - 1.0) / 99.0) * (hi - lo)

    def force_lookup(self, env: int = 0) -> RobotiqForceLookup:
        """Calibration lookup of one environment, for telemetry."""
        speed = float(self.speed_mm_s(self.last_nonzero_speed_percent)[env])
        return self.model.curve.lookup(speed, float(self.force_percent[env]))


__all__ = [
    "ControlOutput",
    "RobotiqController",
    "robotiq_drive_for_gap_m",
    "robotiq_pad_gap_m",
]

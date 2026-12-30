"""Torch-free contact collision-check backends for G2 and Robotiq linkage grippers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ufactory.grippers.g2 import g2_gripper_defaults, gripper_g2_sim_drive_to_gap_m
from ufactory.simulation.g2_model import G2Model
from ufactory.simulation.robotiq_model import RobotiqModel


class LinkageContactCollisionBackend:
    """Clamp trajectory-check grasp envelope to ``object_width_m`` so object contact is allowed."""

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


class G2ContactCollisionBackend(LinkageContactCollisionBackend):
    """Check the physical grasp envelope using the unchanged collision margins."""

    def __init__(self, backend: Any, *, object_width_m: float) -> None:
        super().__init__(
            backend,
            model=G2Model.load(),
            open_gap_m=g2_gripper_defaults().open_gap_m,
            drive_to_gap_m=gripper_g2_sim_drive_to_gap_m,
            object_width_m=object_width_m,
            error_label="G2 contact collision check",
        )


class RobotiqContactCollisionBackend(LinkageContactCollisionBackend):
    """Clamp trajectory-check grasp envelope to ``object_width_m`` so object contact is allowed."""

    def __init__(self, backend: Any, *, variant: str, object_width_m: float) -> None:
        model = RobotiqModel.load(variant)
        super().__init__(
            backend,
            model=model,
            open_gap_m=model.spec.open_gap_m,
            drive_to_gap_m=model.spec.sim_drive_to_gap_m,
            object_width_m=object_width_m,
            error_label=f"{model.spec.display_name} contact collision check",
        )

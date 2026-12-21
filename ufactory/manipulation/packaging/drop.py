"""Isolated natural-drop measurement for the packaging task."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ufactory.config import ResolvedRuntimeConfig
from ufactory.manipulation.packaging.core import packaging_layout
from ufactory.manipulation.packaging.scene import build_packaging_scene
from ufactory.simulation import GenesisRuntimeManager


def __getattr__(name: str) -> Any:
    if name == "gs":
        import genesis as gs_mod

        globals()["gs"] = gs_mod
        return gs_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _genesis() -> Any:
    existing = globals().get("gs")
    return existing if existing is not None else __getattr__("gs")


@dataclass(frozen=True)
class NaturalDropReport:
    impact_time_s: float
    impact_velocity_m_s: float
    post_impact_velocity_m_s: float
    maximum_post_impact_velocity_m_s: float
    rebound_height_m: float
    settled_time_s: float | None
    samples: int


def measure_natural_drop(
    config: ResolvedRuntimeConfig,
    *,
    max_steps: int | None = None,
    settle_velocity_m_s: float = 0.002,
    settle_samples: int | None = None,
    max_duration_s: float = 5.0,
    settle_duration_s: float = 0.4,
) -> NaturalDropReport:
    """Drop the configured cube into its box without correcting its trajectory.

    The sole pose write places the cube at the configured release point before
    sampling starts. Every subsequent state is produced by Genesis contact
    dynamics; no weld, reset, velocity clear, or rebound scaling is applied.
    """

    rate_hz = float(config.simulation.rate_hz)
    if not math.isfinite(rate_hz) or rate_hz <= 0.0:
        raise ValueError("simulation.rate_hz must be finite and positive")
    if isinstance(settle_velocity_m_s, bool) or not math.isfinite(settle_velocity_m_s) or settle_velocity_m_s < 0.0:
        raise ValueError("settle_velocity_m_s must be finite and non-negative")

    if max_steps is None:
        if isinstance(max_duration_s, bool) or not math.isfinite(max_duration_s) or max_duration_s <= 0.0:
            raise ValueError("drop measurement duration must be finite and positive")
        resolved_max_steps = max(1, round(float(max_duration_s) * rate_hz))
    else:
        if isinstance(max_steps, bool) or max_steps < 1:
            raise ValueError("drop measurement step counts must be positive")
        resolved_max_steps = int(max_steps)

    if settle_samples is None:
        if isinstance(settle_duration_s, bool) or not math.isfinite(settle_duration_s) or settle_duration_s <= 0.0:
            raise ValueError("drop measurement duration must be finite and positive")
        resolved_settle_samples = max(1, round(float(settle_duration_s) * rate_hz))
    else:
        if isinstance(settle_samples, bool) or settle_samples < 1:
            raise ValueError("drop measurement step counts must be positive")
        resolved_settle_samples = int(settle_samples)

    task = packaging_layout(config)
    import torch

    gs = _genesis()
    dt = 1.0 / rate_hz
    with GenesisRuntimeManager(config.simulation):
        scene, _robot, block, display = build_packaging_scene(
            sim_dt=dt,
            show_viewer=False,
            runtime_config=config,
        )
        release = task.release_object_center_m
        block.set_pos(
            torch.tensor(
                [[display.place_xy[0], display.place_xy[1], display.table_top_z + release[2]]],
                device=gs.device,
                dtype=gs.tc_float,
            ),
            zero_velocity=True,
        )
        block.set_quat(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=gs.device, dtype=gs.tc_float),
            zero_velocity=True,
        )

        rest_center_z = display.box_inner_floor_z + display.obj_size[2] / 2.0
        impact_step: int | None = None
        impact_velocity = float("nan")
        post_impact_velocity = float("nan")
        maximum_upward_velocity = 0.0
        rebound_peak_z = rest_center_z
        settled_step: int | None = None
        quiet = 0
        previous_vz = 0.0
        steps_run = 0
        for step in range(1, resolved_max_steps + 1):
            scene.step()
            steps_run = step
            center_z = float(block.get_pos()[0, 2].item())
            velocity = block.get_vel()[0]
            vz = float(velocity[2].item())
            speed = float(torch.linalg.norm(velocity).item())
            if impact_step is None and center_z <= rest_center_z + 0.001:
                impact_step = step
                impact_velocity = previous_vz
                post_impact_velocity = vz
            if impact_step is not None:
                maximum_upward_velocity = max(maximum_upward_velocity, vz)
                if vz > 0.0:
                    rebound_peak_z = max(rebound_peak_z, center_z)
                if speed <= settle_velocity_m_s and abs(center_z - rest_center_z) <= 0.002:
                    quiet += 1
                    if quiet >= resolved_settle_samples:
                        settled_step = step
                        break
                else:
                    quiet = 0
            previous_vz = vz

    if impact_step is None or not math.isfinite(impact_velocity):
        raise RuntimeError("configured cube did not reach the box floor during the measurement window")
    return NaturalDropReport(
        impact_time_s=impact_step * dt,
        impact_velocity_m_s=impact_velocity,
        post_impact_velocity_m_s=post_impact_velocity,
        maximum_post_impact_velocity_m_s=maximum_upward_velocity,
        rebound_height_m=max(0.0, rebound_peak_z - rest_center_z),
        settled_time_s=None if settled_step is None else settled_step * dt,
        samples=steps_run,
    )

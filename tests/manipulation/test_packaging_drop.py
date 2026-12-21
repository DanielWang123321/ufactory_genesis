"""Natural-drop diagnostic contracts for packaging."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from ufactory.config import load_runtime_config
from ufactory.manipulation.packaging import drop as drop_mod
from ufactory.manipulation.packaging.drop import measure_natural_drop


def test_natural_drop_rejects_invalid_windows() -> None:
    config = load_runtime_config("xarm6", task="packaging_showcase")
    with pytest.raises(ValueError, match="positive"):
        measure_natural_drop(config, max_steps=0)
    with pytest.raises(ValueError, match="positive"):
        measure_natural_drop(config, settle_samples=0)
    with pytest.raises(ValueError, match="positive"):
        measure_natural_drop(config, max_duration_s=0.0)
    with pytest.raises(ValueError, match="positive"):
        measure_natural_drop(config, settle_duration_s=-0.1)
    with pytest.raises(ValueError, match="settle_velocity_m_s"):
        measure_natural_drop(config, settle_velocity_m_s=-0.01)


@pytest.mark.parametrize(
    ("overrides", "expected_dt", "expected_max_steps", "expected_settle_samples"),
    [
        (None, 1.0 / 250.0, 1250, 100),
        ({"robot.urdf": "assembly:gripper_g2+ft_sensor_ai1500"}, 1.0 / 200.0, 1000, 80),
    ],
)
def test_natural_drop_uses_simulation_rate_and_scales_windows(
    monkeypatch: pytest.MonkeyPatch,
    overrides: dict[str, str] | None,
    expected_dt: float,
    expected_max_steps: int,
    expected_settle_samples: int,
) -> None:
    torch = pytest.importorskip("torch")
    config = load_runtime_config("xarm6", task="packaging_showcase", overrides=overrides)
    recorded_sim_dt: list[float] = []

    class _DummyRuntimeManager:
        def __init__(self, *_args, **_kwargs) -> None:
            pass

        def __enter__(self) -> _DummyRuntimeManager:
            return self

        def __exit__(self, *_args) -> None:
            pass

    class _DummyBlock:
        def __init__(self) -> None:
            self.step_count = 0
            self.rest_z = 0.768

        def set_pos(self, pos, *, zero_velocity: bool = False) -> None:
            del pos, zero_velocity

        def set_quat(self, quat, *, zero_velocity: bool = False) -> None:
            del quat, zero_velocity

        def get_pos(self) -> torch.Tensor:
            z = self.rest_z + 0.01 if self.step_count == 1 else self.rest_z
            return torch.tensor([[0.0, 0.0, z]], dtype=torch.float32)

        def get_vel(self) -> torch.Tensor:
            vz = -0.2 if self.step_count == 2 else 0.0
            return torch.tensor([[0.0, 0.0, vz]], dtype=torch.float32)

    block = _DummyBlock()

    class _DummyScene:
        def step(self) -> None:
            block.step_count += 1

    display = SimpleNamespace(
        place_xy=(0.0, 0.0),
        table_top_z=0.75,
        box_inner_floor_z=0.753,
        obj_size=(0.03, 0.03, 0.03),
    )

    def fake_build_scene(*, sim_dt: float, show_viewer: bool, runtime_config):
        del show_viewer, runtime_config
        recorded_sim_dt.append(sim_dt)
        return _DummyScene(), object(), block, display

    monkeypatch.setattr(drop_mod, "GenesisRuntimeManager", _DummyRuntimeManager)
    monkeypatch.setattr(drop_mod, "build_packaging_scene", fake_build_scene)
    monkeypatch.setattr(drop_mod, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32))

    # Default window: steps 1-2 drop/impact with speed>settle_velocity_m_s, then expected_settle_samples quiet steps
    report = measure_natural_drop(config)
    assert recorded_sim_dt == [pytest.approx(expected_dt)]
    assert report.samples == 2 + expected_settle_samples
    assert report.settled_time_s == pytest.approx(report.samples * expected_dt)

    # Exhausting default max_duration_s runs exact expected_max_steps before raising
    block.step_count = 0
    monkeypatch.setattr(block, "get_pos", lambda: torch.tensor([[0.0, 0.0, 0.90]], dtype=torch.float32))
    with pytest.raises(RuntimeError, match="did not reach the box floor"):
        measure_natural_drop(config)
    assert block.step_count == expected_max_steps


@pytest.mark.gpu
def test_natural_drop_records_contact_without_rebound_threshold() -> None:
    config = load_runtime_config("xarm6", task="packaging_showcase")
    report = measure_natural_drop(config)

    assert report.samples > 0
    assert report.impact_time_s > 0.0
    assert report.impact_velocity_m_s < 0.0
    assert math.isfinite(report.post_impact_velocity_m_s)
    assert report.maximum_post_impact_velocity_m_s >= 0.0
    assert report.rebound_height_m >= 0.0
    assert report.settled_time_s is None or report.settled_time_s >= report.impact_time_s

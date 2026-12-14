"""Strict partial runtime overlays shipped beside pick-place/packaging examples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ufactory.config import ConfigError, ResolvedRuntimeConfig, load_runtime_config, runtime_config_dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = PROJECT_ROOT / "examples" / "simulation"
ROBOTS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")


def _values(config: ResolvedRuntimeConfig) -> dict[str, Any]:
    return runtime_config_dict(config, include_provenance=False)


@pytest.mark.parametrize("robot", ROBOTS)
def test_pick_place_example_overlay_slows_cartesian_motion_on_every_robot(robot: str) -> None:
    overlay = EXAMPLES / "pick_place" / "runtime.example.yaml"
    baseline = load_runtime_config(robot, task="pick_place")
    resolved = load_runtime_config(robot, task="pick_place", config_path=overlay)

    # Slower than every robot's own tuning (Lite6 pick-place: 0.12 m/s), so the overlay is visible.
    assert resolved.motion.cartesian_speed_m_s < baseline.motion.cartesian_speed_m_s
    assert resolved.motion.cartesian_acceleration_m_s2 < baseline.motion.cartesian_acceleration_m_s2
    expected = _values(baseline)
    expected["motion"].update(cartesian_speed_m_s=0.100, cartesian_acceleration_m_s2=0.500)
    assert _values(resolved) == expected
    assert resolved.sources[-1] == str(overlay.resolve())


@pytest.mark.parametrize("robot", ROBOTS)
def test_packaging_example_overlay_doubles_release_settle_on_every_robot(robot: str) -> None:
    overlay = EXAMPLES / "packaging" / "runtime.example.yaml"
    baseline = load_runtime_config(robot, task="packaging_showcase")
    resolved = load_runtime_config(robot, task="packaging_showcase", config_path=overlay)

    assert baseline.task.parameters["post_release_settle_s"] == pytest.approx(0.500)
    expected = _values(baseline)
    expected["task"]["parameters"]["post_release_settle_s"] = 1.000
    assert _values(resolved) == expected
    assert resolved.sources[-1] == str(overlay.resolve())


def test_example_style_overlay_rejects_unknown_fields(tmp_path: Path) -> None:
    overlay = tmp_path / "invalid.yaml"
    overlay.write_text("schema_version: 1\nmotion:\n  unknown_rate: 50\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="unknown"):
        load_runtime_config("xarm6", task="pick_place", config_path=overlay)

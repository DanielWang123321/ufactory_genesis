"""Byte-level baseline for refactors of the configuration and assembly layers (todolist #10, fast tier).

Pins, without Genesis:

- every robot × gripper × task runtime configuration: its ``sha256`` and the bytes of the URDF it resolves to
  (or ``unsupported`` when the loader rejects the combination);
- every ``view_robot`` assembly (robot × end effector × camera × F/T sensor × mounting plate): composed URDF bytes;
- every standalone part shown by ``view_tool`` (end effector, adapter, F/T sensor, mounting plate).

A refactor that must not change behavior keeps this file passing unchanged. An intended change regenerates the
fixture with ``UFACTORY_UPDATE_BASELINE=1 pytest tests/robots/test_baseline_snapshot.py`` and the diff is reviewed.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path

from ufactory.config import load_runtime_config
from ufactory.robots import assembly
from ufactory.robots.paths import robot_visual_glb_urdf

FIXTURE = Path(__file__).with_name("fixtures") / "baseline_snapshot.json"
ROBOTS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")
GRIPPERS = ("default", "g2", "bio_gripper_g2", "lite6", "robotiq_2f_85", "robotiq_2f_140", "vacuum_gripper")
TASKS = ("pick_place", "packaging_showcase", "reach")
END_EFFECTORS = tuple(sorted(assembly.end_effectors()))
UNSUPPORTED = "unsupported"


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(assembly.canonical_urdf_bytes(path)).hexdigest()


def _runtime_configs() -> dict[str, object]:
    table: dict[str, object] = {}
    for robot, gripper, task in itertools.product(ROBOTS, GRIPPERS, TASKS):
        key = f"{robot} {gripper} {task}"
        try:
            config = load_runtime_config(robot, task=task, gripper=None if gripper == "default" else gripper)
        except ValueError:
            table[key] = UNSUPPORTED
            continue
        urdf = assembly.resolve_robot_urdf(config.robot.key, config.robot.urdf, assets_dir=config.robot.assets_dir)
        table[key] = {"config": config.sha256, "urdf": _sha256(urdf)}
    return table


def _view_robot_urdfs() -> dict[str, str]:
    table: dict[str, str] = {}
    cameras = (None, *assembly.accessories())
    ft_sensors = (None, *assembly.ft_sensors())
    for robot, end_effector, camera, ft_sensor, plate in itertools.product(
        ROBOTS, (None, *END_EFFECTORS), cameras, ft_sensors, (False, True)
    ):
        key = " ".join((robot, end_effector or "-", camera or "-", ft_sensor or "-", "plate" if plate else "-"))
        flags = {f"with_{end_effector}": True} if end_effector else {}
        try:
            path = robot_visual_glb_urdf(robot, accessory=camera, ft_sensor=ft_sensor, mounting_plate=plate, **flags)
        except ValueError:
            table[key] = UNSUPPORTED
            continue
        table[key] = _sha256(path)
    return table


def _standalone_urdfs() -> dict[str, str]:
    parts = (
        ("end_effector", assembly.end_effectors(), assembly.compose_standalone_end_effector_urdf),
        ("adapter", assembly.adapters(), assembly.compose_standalone_adapter_urdf),
        ("ft_sensor", assembly.ft_sensors(), assembly.compose_standalone_ft_sensor_urdf),
        ("mounting_plate", assembly.mounting_plates(), assembly.compose_standalone_mounting_plate_urdf),
    )
    return {f"{kind} {name}": _sha256(compose(name)) for kind, catalog, compose in parts for name in sorted(catalog)}


def build_snapshot() -> dict[str, object]:
    return {
        "schema_version": 1,
        "runtime_configs": _runtime_configs(),
        "view_robot_urdfs": _view_robot_urdfs(),
        "standalone_urdfs": _standalone_urdfs(),
    }


def _differences(expected: dict[str, object], current: dict[str, object]) -> list[str]:
    lines = []
    for table in sorted(set(expected) | set(current)):
        old, new = expected.get(table), current.get(table)
        if not isinstance(old, dict) or not isinstance(new, dict):
            if old != new:
                lines.append(f"{table}: {old!r} -> {new!r}")
            continue
        for key in sorted(set(old) | set(new)):
            if old.get(key) != new.get(key):
                lines.append(f"{table} [{key}]: {old.get(key, 'absent')} -> {new.get(key, 'absent')}")
    return lines


def _validate_snapshot(snapshot: dict[str, object]) -> None:
    configs, urdfs = snapshot["runtime_configs"], snapshot["view_robot_urdfs"]
    assert isinstance(configs, dict) and isinstance(urdfs, dict)
    assert len(configs) == len(ROBOTS) * len(GRIPPERS) * len(TASKS)
    assert (
        len(urdfs)
        == len(ROBOTS)
        * (len(END_EFFECTORS) + 1)
        * (len(assembly.accessories()) + 1)
        * (len(assembly.ft_sensors()) + 1)
        * 2
    )
    supported = [value for value in urdfs.values() if value != UNSUPPORTED]
    assert len(set(supported)) == len(supported)  # every supported assembly composes distinct bytes
    assert all(configs[f"{robot} default pick_place"] != UNSUPPORTED for robot in ROBOTS)


def test_configs_and_composed_urdfs_match_the_baseline():
    current = build_snapshot()
    if os.environ.get("UFACTORY_UPDATE_BASELINE") == "1":
        _validate_snapshot(current)
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    differences = _differences(expected, current)
    shown = "\n".join(differences[:40])
    more = f"\n... {len(differences) - 40} more" if len(differences) > 40 else ""
    assert not differences, (
        f"{len(differences)} baseline difference(s); regenerate with UFACTORY_UPDATE_BASELINE=1 only for an intended "
        f"change:\n{shown}{more}"
    )


def test_baseline_covers_every_combination():
    snapshot = json.loads(FIXTURE.read_text(encoding="utf-8"))
    _validate_snapshot(snapshot)


def test_stl_and_ft_sensor_urdfs_are_deterministic():
    cases = (
        ("xarm6", "gripper_g2", None, "ft_sensor_ai1500", "stl"),
        ("xarm6", "robotiq_2f_85", "d435", "ft_sensor_ai1500", "stl"),
        ("uf850", "bio_gripper_g2", None, "ft_sensor_ai1500", "stl"),
        ("lite6", "lite6_gripper", "d405", None, "stl"),
    )
    hashes = []
    for robot, ee, acc, ft, visual in cases:
        first = _sha256(assembly.compose_robot_urdf(robot, ee, accessory=acc, ft_sensor=ft, visual=visual))
        second = _sha256(assembly.compose_robot_urdf(robot, ee, accessory=acc, ft_sensor=ft, visual=visual))
        assert first == second
        hashes.append(first)
    assert len(set(hashes)) == len(hashes)

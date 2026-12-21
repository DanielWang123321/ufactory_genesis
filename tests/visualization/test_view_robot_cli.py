"""view_robot.py flags: unsupported combinations fail at parse time; runs without Genesis."""

from __future__ import annotations

import shlex
import sys
import types
from pathlib import Path

import pytest

from ufactory.cli import view_robot as view_robot_cli
from ufactory.robots.paths import robot_visual_glb_urdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMMAND_PREFIX = "python examples/visualization/view_robot.py "


def _documented_commands() -> list[str]:
    docs = [
        PROJECT_ROOT / "examples" / "README.md",
        PROJECT_ROOT / "examples" / "README_zh.md",
        *sorted((PROJECT_ROOT / "assets" / "urdf").rglob("README.md")),
    ]
    commands = {
        line.strip()
        for doc in docs
        for line in doc.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith(COMMAND_PREFIX)
    }
    return sorted(commands)


DOCUMENTED_COMMANDS = _documented_commands()


@pytest.fixture(scope="module")
def view_robot() -> types.ModuleType:
    return view_robot_cli


@pytest.fixture
def viewer_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple]:
    """Replace the Genesis viewer module that ``main`` imports after parsing."""
    calls: dict[str, tuple] = {}
    fake = types.ModuleType("ufactory.visualization.robot_viewer")
    fake.run_glb_diagnose = lambda profile, urdf_path, **kwargs: calls.update(diagnose=(urdf_path, kwargs))
    fake.run_glb_viewer = lambda profile, urdf_path, **kwargs: calls.update(viewer=(urdf_path, kwargs))
    monkeypatch.setitem(sys.modules, "ufactory.visualization.robot_viewer", fake)
    return calls


def test_documented_commands_are_collected() -> None:
    assert len(DOCUMENTED_COMMANDS) >= 15


@pytest.mark.parametrize("command", DOCUMENTED_COMMANDS)
def test_documented_commands_parse(view_robot: types.ModuleType, command: str) -> None:
    view_robot.parse_args(shlex.split(command.removeprefix(COMMAND_PREFIX), comments=True))


@pytest.mark.parametrize(
    "argv",
    [
        "--robot xarm6",
        "--robot lite6 --gripper lite6_vacuum_gripper",
        "--robot xarm6 --diagnose --headless",
        "--robot xarm6 --diagnose --gripper bio_gripper_g2 --ft-sensor --mounting-plate",
        "--robot uf850 --diagnose --gripper vacuum_gripper --camera d435",
        "--robot xarm6 --gripper gripper_g2 --gripper-demo --headless --position-mm 84 --speed-percent 0 --force-percent 1",
        "--robot xarm6 --gripper robotiq_2f_140 --gripper-demo --position-mm 140",
        "--robot xarm6 --gripper bio_gripper_g2 --gripper-demo --position-mm 150 --speed-mm-s 333",
        "--robot xarm6 --gripper gripper_g2 --gripper-demo --pd --show-tcp --show-base-axes",
    ],
)
def test_supported_combinations_parse(view_robot: types.ModuleType, argv: str) -> None:
    view_robot.parse_args(argv.split())


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        ("--robot xarm6 --gripper-g2", "unrecognized arguments: --gripper-g2"),
        ("--robot xarm6 --movable", "unrecognized arguments: --movable"),
        ("--robot xarm6 --gripper-demo", "--gripper-demo requires"),
        ("--robot xarm6 --gripper vacuum_gripper --gripper-demo", "--gripper-demo requires"),
        ("--robot xarm6 --diagnose --pd", "--diagnose does not support --pd"),
        (
            "--robot xarm6 --diagnose --show-tcp --show-base-axes",
            "--diagnose does not support --show-tcp, --show-base-axes",
        ),
        ("--robot xarm6 --diagnose --gripper gripper_g2 --gripper-demo", "--diagnose does not support --gripper-demo"),
        ("--robot xarm6 --diagnose --gripper gripper_g2 --position-mm 10", "--diagnose does not support --position-mm"),
        ("--robot xarm6 --headless --pd", "--pd: requires the viewer window"),
        ("--robot xarm6 --headless --show-tcp", "--show-tcp: requires the viewer window"),
        (
            "--robot xarm6 --gripper gripper_g2 --gripper-demo --headless --show-base-axes",
            "--show-base-axes: requires the viewer",
        ),
        ("--robot xarm6 --position-mm 10", "--position-mm: requires --gripper-demo"),
        (
            "--robot xarm6 --gripper gripper_g2 --speed-percent 10 --force-percent 10",
            "--speed-percent, --force-percent: requires",
        ),
        (
            "--robot lite6 --gripper lite6_gripper --gripper-demo --force-percent 10",
            "not supported with --gripper lite6_gripper",
        ),
        (
            "--robot xarm6 --gripper gripper_g2 --gripper-demo --speed-mm-s 100",
            "--speed-mm-s is only supported with --gripper bio_gripper_g2",
        ),
        (
            "--robot xarm6 --gripper gripper_g2 --gripper-demo --position-mm 85",
            "position_mm must be finite and within 0–84",
        ),
        (
            "--robot xarm6 --gripper robotiq_2f_85 --gripper-demo --position-mm 86",
            "position_mm must be finite and within 0–85",
        ),
        (
            "--robot xarm6 --gripper robotiq_2f_140 --gripper-demo --position-mm 141",
            "position_mm must be finite and within 0–140",
        ),
        (
            "--robot xarm6 --gripper bio_gripper_g2 --gripper-demo --position-mm 70",
            "position_mm must be finite and within 71–150",
        ),
        ("--robot xarm6 --gripper bio_gripper_g2 --gripper-demo --speed-mm-s 400", "speed_mm_s must be finite"),
        ("--robot xarm6 --gripper gripper_g2 --gripper-demo --speed-percent 101", "speed_percent must be finite"),
        ("--robot xarm6 --gripper gripper_g2 --gripper-demo --force-percent 0", "force_percent must be finite"),
        ("--robot lite6 --gripper gripper_g2", "lite6 does not support"),
        ("--robot lite6 --ft-sensor", "--ft-sensor ft_sensor_ai1500 is not supported on lite6"),
        (
            "--robot xarm6 --gripper bio_gripper_g2 --camera d435",
            "--camera d435 does not fit xarm6 with bio_gripper_g2",
        ),
    ],
)
def test_unsupported_combinations_exit_with_usage_error(
    view_robot: types.ModuleType, capsys: pytest.CaptureFixture[str], argv: str, message: str
) -> None:
    with pytest.raises(SystemExit) as exc:
        view_robot.parse_args(argv.split())
    assert exc.value.code == 2
    assert message in capsys.readouterr().err


def test_diagnose_inspects_the_composed_urdf(view_robot: types.ModuleType, viewer_calls: dict[str, tuple]) -> None:
    argv = "--robot xarm6 --diagnose --gripper bio_gripper_g2 --ft-sensor --mounting-plate --backend cpu"
    assert view_robot.main(argv.split()) == 0
    expected = robot_visual_glb_urdf(
        "xarm6", with_bio_gripper_g2=True, ft_sensor="ft_sensor_ai1500", mounting_plate=True
    )
    assert viewer_calls == {"diagnose": (expected, {"backend": "cpu"})}


def test_demo_defaults_reach_the_viewer(view_robot: types.ModuleType, viewer_calls: dict[str, tuple]) -> None:
    assert view_robot.main("--robot xarm6 --gripper gripper_g2 --gripper-demo --headless".split()) == 0
    urdf_path, kwargs = viewer_calls["viewer"]
    assert urdf_path == robot_visual_glb_urdf("xarm6", with_gripper_g2=True)
    assert kwargs["gripper_demo"] and kwargs["headless"] and not kwargs["pd_demo"]
    assert kwargs["position_mm"] is None
    assert (kwargs["speed_percent"], kwargs["force_percent"], kwargs["speed_mm_s"]) == (50.0, 50.0, None)
    assert kwargs["floor_z"] == 0.0


@pytest.mark.parametrize(("robot", "expected_floor_z"), [("xarm6", -0.008), ("uf850", -0.010), ("lite6", -0.005)])
def test_bare_arm_with_mounting_plate(
    view_robot: types.ModuleType, viewer_calls: dict[str, tuple], robot: str, expected_floor_z: float
) -> None:
    assert view_robot.main(f"--robot {robot} --headless --mounting-plate".split()) == 0
    urdf_path, kwargs = viewer_calls["viewer"]
    assert urdf_path == robot_visual_glb_urdf(robot, mounting_plate=True)
    assert kwargs["floor_z"] == pytest.approx(expected_floor_z)

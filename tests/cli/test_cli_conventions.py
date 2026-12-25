"""CLI contract guards, console-script checks, AST argparse check, and README command validation.

Runs on CI ``.[dev]`` without Torch, Genesis runtime, or xArm SDK.
"""

from __future__ import annotations

import argparse
import importlib
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from ufactory.cli import (
    dynamics,
    ft_sensor,
    kinematics,
    kinematics_export,
    observe,
    packaging,
    pick_place,
    view_robot,
    view_tool,
)
from ufactory.cli.args import (
    BACKEND_CHOICES,
    CANONICAL_END_EFFECTORS,
    EXECUTION_MODES,
    EXECUTOR_CHOICES,
    PACKAGING_GRIPPER_CHOICES,
    PICK_PLACE_GRIPPER_CHOICES,
    canonical_robot_name,
    resolve_ip,
)
from ufactory.quality import project_check
from ufactory.robots.registry import ROBOT_PROFILES, robot_cli_choices

ROOT = Path(__file__).resolve().parents[2]
FENCE = re.compile(r"^\s*(```|~~~)")
_MAPPING_RE = re.compile(r"ufactory\.[A-Za-z0-9_.]+:[A-Za-z0-9_]+")
_ENV_PREFIX_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=.*")

_ROBOT_PARSERS = (
    ("ufactory-pick-place", pick_place.build_parser),
    ("ufactory-packaging-showcase", packaging.build_parser),
    ("dynamics-sim-check", dynamics.build_sim_check_parser),
    ("dynamics-sim-collision-check", dynamics.build_sim_collision_check_parser),
    ("dynamics-hardware-check", dynamics.build_hardware_check_parser),
    ("observe-hold-current", observe.build_parser),
    ("verify-fk", kinematics.build_fk_parser),
    ("verify-ik", kinematics.build_ik_parser),
    ("view-robot", view_robot.build_parser),
    ("verify-robot", kinematics.build_verify_robot_parser),
)

_ALL_PARSERS = (
    *_ROBOT_PARSERS,
    ("dynamics-report-compare", dynamics.build_report_compare_parser),
    ("view-tool", view_tool.build_parser),
    ("ufactory-ft-sensor-check", ft_sensor.build_parser),
    ("ufactory-gen-kinematics-params", kinematics_export.build_parser),
    ("project-check", project_check.build_parser),
)


def test_canonical_choices_and_robot_mapping() -> None:
    assert "gripper_g2" in CANONICAL_END_EFFECTORS
    assert "lite6_gripper" in CANONICAL_END_EFFECTORS
    assert "g2" not in CANONICAL_END_EFFECTORS
    assert "lite6" not in CANONICAL_END_EFFECTORS
    assert set(CANONICAL_END_EFFECTORS) >= set(PICK_PLACE_GRIPPER_CHOICES) - {"default"}
    assert set(CANONICAL_END_EFFECTORS) >= set(PACKAGING_GRIPPER_CHOICES) - {"default"}
    assert BACKEND_CHOICES == ("cpu", "gpu")
    assert EXECUTION_MODES == ("sim", "dry-run", "sdk-sim", "real")
    assert EXECUTOR_CHOICES == ("servo_j", "servo_cartesian")

    assert canonical_robot_name("xarm6") == "xarm6"
    assert canonical_robot_name("xarm6_1305") == "xarm6"
    for key, profile in ROBOT_PROFILES.items():
        assert canonical_robot_name(key) == profile.robot_name


def test_resolve_ip_precedence_and_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XARM_IP", "192.0.2.99")
    assert resolve_ip("192.0.2.10") == "192.0.2.10"
    assert resolve_ip(None) == "192.0.2.99"
    assert resolve_ip("   ") == "192.0.2.99"
    assert resolve_ip(None, allow_env=False) is None

    monkeypatch.delenv("XARM_IP", raising=False)
    assert resolve_ip(None, required=False) is None
    with pytest.raises(ValueError, match="missing ip"):
        resolve_ip(None, required=True, message="missing ip")

    parser = dynamics.build_sim_collision_check_parser()
    with pytest.raises(SystemExit) as exc:
        resolve_ip(None, parser=parser, required=True, message="need --ip")
    assert exc.value.code == 2


def test_pyproject_console_scripts_import_and_exist() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    assert scripts
    for name, target in scripts.items():
        module_name, attr_name = target.split(":", 1)
        module = importlib.import_module(module_name)
        fn = getattr(module, attr_name)
        assert callable(fn), f"{name} -> {target} is not callable"


@pytest.mark.parametrize(("name", "build_fn"), _ROBOT_PARSERS)
def test_robot_arg_contract_and_default(name: str, build_fn) -> None:
    parser = build_fn()
    action = parser._option_string_actions["--robot"]
    assert tuple(action.choices) == tuple(robot_cli_choices()), name
    assert action.default == "xarm6", name
    assert action.required is False, name


@pytest.mark.parametrize(("name", "build_fn"), _ALL_PARSERS)
def test_no_legacy_vis_or_speed_flags(name: str, build_fn) -> None:
    parser = build_fn()
    assert parser.allow_abbrev is False, name
    opts = set(parser._option_string_actions)
    assert "-v" not in opts, name
    assert "--vis" not in opts, name
    assert "--speed" not in opts, name


@pytest.mark.parametrize("build_fn", [dynamics.build_sim_check_parser, dynamics.build_hardware_check_parser])
def test_dynamics_sim_and_hardware_checks_accept_backend(build_fn) -> None:
    parser = build_fn()
    assert parser.parse_args([]).backend == "gpu"
    assert parser.parse_args(["--backend", "cpu"]).backend == "cpu"
    assert parser.parse_args(["--backend", "gpu"]).backend == "gpu"


@pytest.mark.parametrize(
    ("build_fn", "legacy_argv"),
    [
        (pick_place.build_parser, ["--gripper", "g2"]),
        (pick_place.build_parser, ["--gripper", "lite6"]),
        (packaging.build_parser, ["--gripper", "g2"]),
        (packaging.build_parser, ["--gripper", "lite6"]),
        (packaging.build_parser, ["--speed", "1.5"]),
        (dynamics.build_hardware_check_parser, ["--speed", "0.2"]),
        (dynamics.build_hardware_check_parser, ["--vis"]),
        (dynamics.build_hardware_check_parser, ["-v"]),
        (dynamics.build_sim_collision_check_parser, ["--speed", "0.2"]),
        (observe.build_parser, ["--speed", "0.2"]),
        (kinematics.build_fk_parser, ["--vis"]),
        (kinematics.build_fk_parser, ["-v"]),
        (kinematics.build_ik_parser, ["--vis"]),
        (view_robot.build_parser, ["--gripper-g2"]),
        (view_robot.build_parser, ["--bio-gripper-g2"]),
        (kinematics.build_verify_robot_parser, ["-v"]),
        (kinematics.build_verify_robot_parser, ["--vis"]),
        (kinematics_export.build_parser, ["192.168.1.65"]),
    ],
)
def test_legacy_flags_and_aliases_fail_cleanly(build_fn, legacy_argv: list[str]) -> None:
    parser = build_fn()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(legacy_argv)
    assert exc.value.code == 2


def test_ft_sensor_subparsers_contract() -> None:
    parser = ft_sensor.build_parser()
    subparsers_action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    for subcmd, subparser in subparsers_action.choices.items():
        assert subparser.allow_abbrev is False, subcmd
        robot_action = subparser._option_string_actions["--robot"]
        assert robot_action.default == "xarm6", subcmd
        assert "lite6" not in robot_action.choices, subcmd
        assert "--ip" in subparser._option_string_actions, subcmd
        opts = set(subparser._option_string_actions)
        assert "-v" not in opts and "--vis" not in opts and "--speed" not in opts, subcmd


def _extract_doc_commands() -> list[tuple[str, str, list[str]]]:
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout to enumerate tracked markdown docs")
    tracked = subprocess.run(
        ["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()

    parsers = {
        "ufactory-pick-place": pick_place.build_parser,
        "examples/simulation/pick_place/run.py": pick_place.build_parser,
        "ufactory-packaging-showcase": packaging.build_parser,
        "examples/simulation/packaging/run.py": packaging.build_parser,
        "dynamics-sim-check": dynamics.build_sim_check_parser,
        "dynamics-sim-collision-check": dynamics.build_sim_collision_check_parser,
        "dynamics-hardware-check": dynamics.build_hardware_check_parser,
        "dynamics-report-compare": dynamics.build_report_compare_parser,
        "observe-hold-current": observe.build_parser,
        "ufactory-ft-sensor-check": ft_sensor.build_parser,
        "ufactory-gen-kinematics-params": kinematics_export.build_parser,
        "examples/kinematics/verify_fk.py": kinematics.build_fk_parser,
        "examples/kinematics/verify_ik.py": kinematics.build_ik_parser,
        "examples/visualization/view_tool.py": view_tool.build_parser,
        "examples/visualization/view_robot.py": view_robot.build_parser,
        "examples/kinematics/verify_robot.py": kinematics.build_verify_robot_parser,
        "project-check": project_check.build_parser,
    }

    commands: list[tuple[str, str, list[str]]] = []
    for rel in sorted(tracked):
        if "examples/rl/" in rel or "dev/" in rel or rel == "CHANGELOG.md":
            continue
        lines = (ROOT / rel).read_text(encoding="utf-8").splitlines()
        fenced = False
        buf: list[str] = []
        raw_cmds: list[str] = []
        for line in lines:
            if FENCE.match(line):
                if fenced and buf:
                    raw_cmds.append(" ".join(buf))
                    buf = []
                fenced = not fenced
                continue
            if not fenced:
                continue
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                if buf:
                    raw_cmds.append(" ".join(buf))
                    buf = []
                continue
            if stripped.endswith("\\"):
                buf.append(stripped[:-1].strip())
            else:
                buf.append(stripped)
                raw_cmds.append(" ".join(buf))
                buf = []

        for cmd in raw_cmds:
            tokens = shlex.split(cmd, comments=True)
            while tokens and _ENV_PREFIX_RE.fullmatch(tokens[0]):
                tokens.pop(0)
            if not tokens:
                continue
            if tokens[0] in {"python", "python3"} and len(tokens) >= 2:
                prog, argv = tokens[1], tokens[2:]
            else:
                prog, argv = tokens[0], tokens[1:]
            if prog not in parsers:
                continue
            if len(argv) == 1 and _MAPPING_RE.fullmatch(argv[0]):
                continue
            commands.append((rel, prog, argv))
    return commands


def test_all_readme_cli_commands_parse_with_real_parsers() -> None:
    parser_map = {
        "ufactory-pick-place": pick_place.build_parser,
        "examples/simulation/pick_place/run.py": pick_place.build_parser,
        "ufactory-packaging-showcase": packaging.build_parser,
        "examples/simulation/packaging/run.py": packaging.build_parser,
        "dynamics-sim-check": dynamics.build_sim_check_parser,
        "dynamics-sim-collision-check": dynamics.build_sim_collision_check_parser,
        "dynamics-hardware-check": dynamics.build_hardware_check_parser,
        "dynamics-report-compare": dynamics.build_report_compare_parser,
        "observe-hold-current": observe.build_parser,
        "ufactory-ft-sensor-check": ft_sensor.build_parser,
        "ufactory-gen-kinematics-params": kinematics_export.build_parser,
        "examples/kinematics/verify_fk.py": kinematics.build_fk_parser,
        "examples/kinematics/verify_ik.py": kinematics.build_ik_parser,
        "examples/visualization/view_tool.py": view_tool.build_parser,
        "examples/visualization/view_robot.py": view_robot.build_parser,
        "examples/kinematics/verify_robot.py": kinematics.build_verify_robot_parser,
        "project-check": project_check.build_parser,
    }
    commands = _extract_doc_commands()
    assert len(commands) >= 120
    for rel, prog, argv in commands:
        try:
            parser_map[prog]().parse_args(argv)
            if prog == "examples/visualization/view_robot.py":
                view_robot.parse_args(argv)
            elif prog == "examples/visualization/view_tool.py":
                view_tool.parse_args(argv)
        except SystemExit as exc:
            pytest.fail(f"{rel}: failed parsing {prog} {argv!r} (exit={exc.code})")


def test_cli_print_config_accepts_allow_approx_motion_and_rejects_removed_sim_rate_flag(capsys) -> None:
    rc1 = pick_place.main(
        [
            "--robot",
            "uf850",
            "--mode",
            "dry-run",
            "--executor",
            "servo_cartesian",
            "--allow-approx-motion",
            "--print-config",
        ]
    )
    out1 = capsys.readouterr().out
    assert rc1 == 0
    assert "allow_approx_motion: true" in out1
    assert "rate_hz: 250.0" in out1
    assert "substeps: 2" in out1

    rc2 = packaging.main(
        [
            "--robot",
            "lite6",
            "--mode",
            "sim",
            "--allow-approx-motion",
            "--print-config",
        ]
    )
    out2 = capsys.readouterr().out
    assert rc2 == 0
    assert "allow_approx_motion: true" in out2
    assert "rate_hz: 250.0" in out2
    assert "substeps: 2" in out2

    for fn in (pick_place.main, packaging.main):
        with pytest.raises(SystemExit) as exc:
            fn(["--robot", "uf850", "--mode", "dry-run", "--sim-rate-hz", "250"])
        assert exc.value.code == 2

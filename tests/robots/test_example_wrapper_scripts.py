"""Run the example wrapper scripts as scripts, without the optional extras (fast tier, CI).

Each run executes the file as ``__main__`` in a fresh interpreter that refuses to import the packages the
CI ``.[dev]`` install lacks, so a wrapper that needs them fails here as well as in CI. Every supported
robot × gripper combination must print the same configuration (sha256) as in-process resolution, and every
unsupported one must end with a usage error, not a traceback.
"""

from __future__ import annotations

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from ufactory.config import load_runtime_config

ROOT = Path(__file__).resolve().parents[2]
ROBOTS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")
XARM_FAMILY = ("xarm5", "xarm6", "xarm7", "uf850")
# Top-level modules of the sim / real / rl / dynamics extras (and Genesis' own dependencies).
NOT_IN_DEV = (
    "torch",
    "genesis",
    "trimesh",
    "pinocchio",
    "coal",
    "xarm",
    "matplotlib",
    "rsl_rl",
    "tensordict",
    "stable_baselines3",
    "gymnasium",
    "scipy",
)
RUNNER = (
    "import importlib.abc, runpy, sys\n"
    "class _NotInstalled(importlib.abc.MetaPathFinder):\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    f"        if name.partition('.')[0] in {NOT_IN_DEV!r}:\n"
    "            raise ModuleNotFoundError(f'{name} is not installed by .[dev]')\n"
    "sys.meta_path.insert(0, _NotInstalled())\n"
    "sys.argv = sys.argv[1:]\n"
    "runpy.run_path(sys.argv[0], run_name='__main__')\n"
)
PICK_PLACE = "examples/simulation/pick_place/run.py"
PACKAGING = "examples/simulation/packaging/run.py"
PICK_PLACE_GRIPPERS = (
    "default",
    "gripper_g2",
    "bio_gripper_g2",
    "lite6_gripper",
    "robotiq_2f_85",
    "robotiq_2f_140",
    "vacuum_gripper",
)
PACKAGING_GRIPPERS = ("default", "gripper_g2", "lite6_gripper", "robotiq_2f_85", "robotiq_2f_140")


def _supported(robot: str, gripper: str) -> bool:
    if robot == "lite6":
        return gripper in ("default", "lite6_gripper")
    return gripper != "lite6_gripper"


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if key != "XARM_IP"}
    # One BLAS thread: an idle OpenBLAS pool otherwise spins for seconds of CPU per short process.
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return subprocess.run(
        [sys.executable, "-c", RUNNER, script, *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _cases() -> list[tuple[str, str, str, str, tuple[str, ...]]]:
    cases = []
    for robot in ROBOTS:
        for gripper in PICK_PLACE_GRIPPERS:
            args = ("--robot", robot, "--gripper", gripper, "--mode", "dry-run", "--executor", "servo_j")
            cases.append((PICK_PLACE, "pick_place", robot, gripper, args))
        for gripper in PACKAGING_GRIPPERS:
            cases.append((PACKAGING, "packaging_showcase", robot, gripper, ("--robot", robot, "--gripper", gripper)))
    for robot in XARM_FAMILY:  # Bio G2 sim resolves its configuration without Genesis (P0 #3)
        args = ("--robot", robot, "--gripper", "bio_gripper_g2", "--mode", "sim")
        cases.append((PICK_PLACE, "pick_place", robot, "bio_gripper_g2", args))
    return cases


def _check(case: tuple[str, str, str, str, tuple[str, ...]]) -> str | None:
    script, task, robot, gripper, args = case
    result = _run(script, *args, "--print-config")
    label = f"{script} {' '.join(args)}"
    if not _supported(robot, gripper):
        if result.returncode != 2 or "error:" not in result.stderr or "Traceback" in result.stderr:
            return f"{label}: expected a usage error, got exit {result.returncode}\n{result.stderr[-1500:]}"
        return None
    if result.returncode != 0:
        return f"{label}: exit {result.returncode}\n{result.stderr[-1500:]}"
    printed = yaml.safe_load(result.stdout)
    expected = load_runtime_config(robot, task=task, gripper=None if gripper == "default" else gripper)
    if printed["robot"]["robot_name"] != robot or printed["sha256"] != expected.sha256:
        return f"{label}: printed {printed['robot']['robot_name']} {printed['sha256']}, expected {expected.sha256}"
    return None


def test_wrappers_print_the_resolved_config_for_every_robot_and_gripper():
    cases = _cases()
    assert len(cases) == 64
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 2)) as pool:
        failures = [failure for failure in pool.map(_check, cases) if failure]
    assert not failures, "\n\n".join(failures)


def test_view_robot_script_parses_without_genesis():
    result = _run("examples/visualization/view_robot.py", "--help")
    assert result.returncode == 0, result.stderr[-1500:]
    assert "--gripper-demo" in result.stdout


def test_remaining_non_rl_example_scripts_parse_help_without_optional_extras():
    cases = (
        ("examples/visualization/view_tool.py", "--tool"),
        ("examples/kinematics/verify_robot.py", "--robot"),
        ("examples/kinematics/verify_fk.py", "--ip"),
        ("examples/kinematics/verify_ik.py", "--samples"),
    )

    def _run_help(case: tuple[str, str]) -> str | None:
        script, expected_flag = case
        result = _run(script, "--help")
        if result.returncode != 0:
            return f"{script}: {result.stderr[-1500:]}"
        if expected_flag not in result.stdout:
            return f"{script}: missing {expected_flag}"
        return None

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        failures = [failure for failure in pool.map(_run_help, cases) if failure]
    assert not failures, "\n".join(failures)


def test_non_rl_examples_reject_invalid_args_without_optional_extras():
    cases = (
        ("examples/visualization/view_robot.py", ("--robot", "lite6", "--gripper", "bio_gripper_g2")),
        ("examples/visualization/view_tool.py", ("--tool", "unknown")),
        ("examples/kinematics/verify_robot.py", ("--robot", "unknown")),
        ("examples/kinematics/verify_fk.py", ()),
        ("examples/kinematics/verify_ik.py", ()),
    )

    def _run_invalid(case: tuple[str, tuple[str, ...]]) -> str | None:
        script, args = case
        result = _run(script, *args)
        if result.returncode != 2 or "Traceback" in result.stderr:
            return f"{script} {args}: exit={result.returncode}\n{result.stderr}"
        return None

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        failures = [failure for failure in pool.map(_run_invalid, cases) if failure]
    assert not failures, "\n".join(failures)


def test_console_script_entries_help_and_errors_without_optional_extras():
    env = {key: value for key, value in os.environ.items() if key != "XARM_IP"}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    runner = (
        "import importlib, importlib.abc, sys\n"
        "class _NotInstalled(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        f"        if name.partition('.')[0] in {NOT_IN_DEV!r}:\n"
        "            raise ModuleNotFoundError(f'{name} is not installed by .[dev]')\n"
        "sys.meta_path.insert(0, _NotInstalled())\n"
        "mod_name, attr = sys.argv[1].split(':', 1)\n"
        "fn = getattr(importlib.import_module(mod_name), attr)\n"
        "raise SystemExit(fn(sys.argv[2:]))\n"
    )
    cases = (
        ("ufactory.cli.ft_sensor:main", ("--help",), 0),
        ("ufactory.cli.ft_sensor:main", ("status", "--robot", "lite6", "--ip", "192.0.2.1"), 2),
        ("ufactory.cli.kinematics_export:main", ("--help",), 0),
        ("ufactory.cli.kinematics_export:main", ("192.0.2.1",), 2),
        ("ufactory.cli.kinematics_export:main", ("--ip", "::1"), 2),
    )

    def _run_entry(case: tuple[str, tuple[str, ...], int]) -> str | None:
        target, argv, expected_code = case
        result = subprocess.run(
            [sys.executable, "-c", runner, target, *argv],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode != expected_code or "Traceback" in result.stderr:
            return f"{target} {argv}: exit={result.returncode}\n{result.stderr}"
        return None

    with ThreadPoolExecutor(max_workers=len(cases)) as pool:
        failures = [failure for failure in pool.map(_run_entry, cases) if failure]
    assert not failures, "\n".join(failures)

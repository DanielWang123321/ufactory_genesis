"""Run the example wrapper scripts as scripts, without the optional extras (fast tier, CI).

Each run executes inside a fresh interpreter that refuses to import the packages the CI ``.[dev]`` install
lacks, so a wrapper or console script that eagerly imports them fails here as well as in CI. Every supported
robot × gripper combination must print the same configuration as in-process resolution, and every
unsupported one must end with a usage error, not a traceback.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

from ufactory.config import dump_runtime_config, load_runtime_config

ROOT = Path(__file__).resolve().parents[2]
ROBOTS = ("xarm5", "xarm6", "xarm7", "uf850", "lite6")
XARM_FAMILY = ("xarm5", "xarm6", "xarm7", "uf850")
# Heavy simulation / hardware / RL runtime modules blocked when checking lazy CLI config printing.
NOT_IN_DEV = (
    "torch",
    "genesis",
    "trimesh",
    "mujoco",
    "xarm",
    "matplotlib",
    "rsl_rl",
    "tensordict",
    "stable_baselines3",
    "gymnasium",
    "scipy",
)
_BLOCK_HOOK = (
    "import contextlib, importlib, importlib.abc, io, json, runpy, sys\n"
    "class _NotInstalled(importlib.abc.MetaPathFinder):\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    f"        if name.partition('.')[0] in {NOT_IN_DEV!r}:\n"
    "            raise ModuleNotFoundError(f'{name} is not installed by .[dev]')\n"
    "sys.meta_path.insert(0, _NotInstalled())\n"
)
_BATCH_SCRIPT_RUNNER = (
    _BLOCK_HOOK + "cases = json.loads(sys.argv[1])\n"
    "results = []\n"
    "for script, args in cases:\n"
    "    out, err = io.StringIO(), io.StringIO()\n"
    "    code = 0\n"
    "    sys.argv = [script, *args]\n"
    "    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):\n"
    "        try:\n"
    "            runpy.run_path(script, run_name='__main__')\n"
    "        except SystemExit as exc:\n"
    "            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)\n"
    "        except BaseException as exc:\n"
    "            import traceback\n"
    "            traceback.print_exc(file=err)\n"
    "            code = 99\n"
    "    results.append({'code': code, 'stdout': out.getvalue(), 'stderr': err.getvalue()})\n"
    "print(json.dumps(results))\n"
)
_BATCH_ENTRY_RUNNER = (
    _BLOCK_HOOK + "cases = json.loads(sys.argv[1])\n"
    "results = []\n"
    "for target, argv in cases:\n"
    "    mod_name, attr = target.split(':', 1)\n"
    "    out, err = io.StringIO(), io.StringIO()\n"
    "    code = 0\n"
    "    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):\n"
    "        try:\n"
    "            fn = getattr(importlib.import_module(mod_name), attr)\n"
    "            ret = fn(list(argv))\n"
    "            code = 0 if ret is None else (ret if isinstance(ret, int) else 1)\n"
    "        except SystemExit as exc:\n"
    "            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)\n"
    "        except BaseException:\n"
    "            import traceback\n"
    "            traceback.print_exc(file=err)\n"
    "            code = 99\n"
    "    results.append({'code': code, 'stdout': out.getvalue(), 'stderr': err.getvalue()})\n"
    "print(json.dumps(results))\n"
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


def _clean_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key != "XARM_IP"}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def _run_scripts_batch(cases: list[tuple[str, tuple[str, ...]]]) -> list[dict]:
    payload = json.dumps([[script, list(args)] for script, args in cases])
    proc = subprocess.run(
        [sys.executable, "-c", _BATCH_SCRIPT_RUNNER, payload],
        cwd=ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


def _run_entries_batch(cases: list[tuple[str, tuple[str, ...]]]) -> list[dict]:
    payload = json.dumps([[target, list(argv)] for target, argv in cases])
    proc = subprocess.run(
        [sys.executable, "-c", _BATCH_ENTRY_RUNNER, payload],
        cwd=ROOT,
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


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


def test_wrappers_print_the_resolved_config_for_every_robot_and_gripper():
    cases = _cases()
    assert len(cases) == 64
    failures: list[str] = []
    for script in (PICK_PLACE, PACKAGING):
        group = [case for case in cases if case[0] == script]
        results = _run_scripts_batch([(s, (*args, "--print-config")) for s, _t, _r, _g, args in group])
        for (_script, task, robot, gripper, args), res in zip(group, results, strict=True):
            label = f"{script} {' '.join(args)}"
            if not _supported(robot, gripper):
                if res["code"] != 2 or "error:" not in res["stderr"] or "Traceback" in res["stderr"]:
                    failures.append(f"{label}: expected a usage error, got exit {res['code']}\n{res['stderr'][-1500:]}")
                continue
            if res["code"] != 0:
                failures.append(f"{label}: exit {res['code']}\n{res['stderr'][-1500:]}")
                continue
            printed = yaml.safe_load(res["stdout"])
            expected = load_runtime_config(robot, task=task, gripper=None if gripper == "default" else gripper)
            expected_dict = yaml.safe_load(dump_runtime_config(expected))
            if printed["robot"]["robot_name"] != robot or printed != expected_dict:
                failures.append(f"{label}: printed config mismatch for {printed['robot']['robot_name']}")
    assert not failures, "\n\n".join(failures)


def test_non_rl_example_scripts_help_and_invalid_args_without_optional_extras():
    help_cases = [
        ("examples/visualization/view_robot.py", ("--help",), "--gripper-demo"),
        ("examples/visualization/view_tool.py", ("--help",), "--tool"),
        ("examples/kinematics/verify_robot.py", ("--help",), "--robot"),
        ("examples/kinematics/verify_fk.py", ("--help",), "--ip"),
        ("examples/kinematics/verify_ik.py", ("--help",), "--samples"),
    ]
    invalid_cases = [
        ("examples/visualization/view_robot.py", ("--robot", "lite6", "--gripper", "bio_gripper_g2")),
        ("examples/visualization/view_tool.py", ("--tool", "unknown")),
        ("examples/kinematics/verify_robot.py", ("--robot", "unknown")),
        ("examples/kinematics/verify_fk.py", ()),
        ("examples/kinematics/verify_ik.py", ()),
    ]
    help_results = _run_scripts_batch([(s, a) for s, a, _ in help_cases])
    for (script, _args, expected_flag), res in zip(help_cases, help_results, strict=True):
        assert res["code"] == 0, f"{script}: {res['stderr'][-1500:]}"
        assert expected_flag in res["stdout"], f"{script}: missing {expected_flag}"

    invalid_results = _run_scripts_batch(invalid_cases)
    for (script, args), res in zip(invalid_cases, invalid_results, strict=True):
        assert res["code"] == 2 and "Traceback" not in res["stderr"], f"{script} {args}: {res}"


def test_console_script_entries_help_and_errors_without_optional_extras():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts: dict[str, str] = pyproject["project"]["scripts"]
    assert len(scripts) == 10
    cases: list[tuple[str, tuple[str, ...], int]] = [(target, ("--help",), 0) for target in scripts.values()]
    cases.extend(
        [
            ("ufactory.cli.ft_sensor:main", ("status", "--robot", "lite6", "--ip", "192.0.2.1"), 2),
            ("ufactory.cli.kinematics_export:main", ("192.0.2.1",), 2),
            ("ufactory.cli.kinematics_export:main", ("--ip", "::1"), 2),
        ]
    )
    results = _run_entries_batch([(target, argv) for target, argv, _ in cases])
    failures = [
        f"{target} {argv}: exit={res['code']} expected={expected}\n{res['stderr'][-1000:]}"
        for (target, argv, expected), res in zip(cases, results, strict=True)
        if res["code"] != expected or "Traceback" in res["stderr"]
    ]
    assert not failures, "\n".join(failures)

"""xArm6 representative subprocess smoke for public example entry points.

Five-robot physical CLI evidence belongs in ``project-check sdk-sim`` (parallel by IP).
Real-robot FK/IK/dynamics checks live in ``tests/hardware/test_real_robot.py``;
release evidence still uses ``project-check hardware`` inventory.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


pytestmark = pytest.mark.integration

PYTHON = sys.executable
NUMBA_CACHE_DIR = os.path.expanduser("~/.cache/numba")
REPRESENTATIVE = "xarm6"
PICK_PLACE = "examples/simulation/pick_place/run.py"
PACKAGING = "examples/simulation/packaging/run.py"


def _run(cmd: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env.setdefault("NUMBA_CACHE_DIR", NUMBA_CACHE_DIR)
    return subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def _run_pick_place(robot: str, args: list[str], timeout: int = 300) -> subprocess.CompletedProcess:
    return _run([PYTHON, PICK_PLACE, "--robot", robot, *args], timeout=timeout)


def _run_dynamics_cli(fn_name: str, args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    """Run a dynamics CLI entry in a fresh process (Genesis allows one init per process)."""
    code = f"import sys; from ufactory.cli.dynamics import {fn_name}; raise SystemExit({fn_name}(sys.argv[1:]))"
    return _run([PYTHON, "-c", code, *args], timeout=timeout)


def test_verify_robot_headless_representative():
    result = _run([PYTHON, "examples/kinematics/verify_robot.py", "--robot", REPRESENTATIVE])
    assert result.returncode == 0, result.stderr[-3000:]


def test_view_robot_headless_representative():
    result = _run([PYTHON, "examples/visualization/view_robot.py", "--robot", REPRESENTATIVE, "--headless"])
    assert result.returncode == 0, result.stderr[-3000:]


def test_pick_place_servo_j_dry_run_compiles_host_ik_representative():
    result = _run_pick_place(REPRESENTATIVE, ["--mode", "dry-run", "--executor", "servo_j"], timeout=600)
    assert result.returncode == 0, (
        f"{REPRESENTATIVE} servo_j dry-run failed (exit {result.returncode})\n"
        f"stdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )
    assert "[ik-compile] compiling servo_j trajectory with ArmController..." in result.stdout
    assert "[ik-compile] complete samples=" in result.stdout
    assert "[preflight] checking samples=" in result.stdout
    assert "preflight=PASS" in result.stdout
    assert "[preflight] complete status=PASS" in result.stdout


def test_packaging_dry_run_representative():
    result = _run([PYTHON, PACKAGING, "--robot", REPRESENTATIVE, "--mode", "dry-run", "--executor", "servo_j"])
    assert result.returncode == 0, result.stderr[-3000:]
    assert "preflight=PASS" in result.stdout


def test_dynamics_hardware_dry_run_cli_representative():
    result = _run_dynamics_cli("main_hardware_check", ["--robot", REPRESENTATIVE, "--dry-run"])
    assert result.returncode == 0, (
        f"main_hardware_check --dry-run exited {result.returncode}\n"
        f"stdout:\n{result.stdout[-4000:]}\n"
        f"stderr:\n{result.stderr[-4000:]}"
    )

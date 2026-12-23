"""Package imports and fast test collection must not require Torch / Genesis."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Entry points imported by CPU-only tests; blocking Torch / Genesis catches
# eager imports even on machines where the optional ``sim`` extra is installed.
_CHECK = """
import sys
sys.modules["torch"] = None
sys.modules["genesis"] = None
import ufactory.simulation
import ufactory.cameras
import ufactory.hardware.cameras
import ufactory.visualization
import ufactory.cli.args
import ufactory.cli.pick_place
import ufactory.cli.packaging
import ufactory.cli.dynamics
import ufactory.cli.observe
import ufactory.cli.kinematics
import ufactory.cli.view_tool
import ufactory.kinematics.genesis
import ufactory.manipulation.packaging.drop
import ufactory.manipulation.packaging.scene
import ufactory.manipulation.packaging.simulation
import ufactory.trajectory.mirror_executor
import ufactory.trajectory.scene
import ufactory.training.artifacts
import ufactory.training.asymmetric
import ufactory.training.train_config
from ufactory.simulation import (
    G2_PHYSICS_PROFILE,
    GenesisRuntimeManager,
    make_rigid_options,
    validate_g2_contact_substeps,
    validate_robotiq_contact_substeps,
)
from ufactory.grippers.g2 import gripper_g2_gap_m_to_sim_drive, gripper_g2_sim_drive_to_gap_m
for gap in (0, 0.010, 0.02415587200800565, 0.030, 0.060, 0.084):
    assert abs(gripper_g2_sim_drive_to_gap_m(gripper_g2_gap_m_to_sim_drive(gap)) - gap) < 1e-12
assert validate_g2_contact_substeps(dt=0.004, substeps=2) == 0.002
assert validate_robotiq_contact_substeps(dt=0.004, substeps=2) == 0.002
import pytest
raise SystemExit(
    pytest.main([
        "--collect-only",
        "-q",
        "tests/simulation",
        "tests/robots",
        "tests/kinematics",
        "tests/manipulation",
        "tests/trajectory",
        "tests/training",
    ])
)
"""


def test_package_imports_and_tests_collect_without_torch_or_genesis() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _CHECK],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

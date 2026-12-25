"""Unit tests for G2 and Robotiq substep guards (torchless), mimic constraints, drive setup, and collision wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from ufactory.config.models import G2_PHYSICS_PROFILE
from ufactory.grippers.robotiq import get_robotiq_spec
from ufactory.simulation.g2_model import G2_MAX_RIGID_SUBSTEP_DT_S, validate_g2_contact_substeps
from ufactory.simulation.linkage_collision import RobotiqContactCollisionBackend
from ufactory.simulation.robotiq_model import validate_robotiq_contact_substeps


class _G2Equality:
    def __init__(self, name: str) -> None:
        self.name = name
        self.sol_params: np.ndarray | None = None

    def set_sol_params(self, value: np.ndarray) -> None:
        self.sol_params = value.copy()


@dataclass
class _RobotiqEquality:
    name: str
    params: np.ndarray | None = None

    def set_sol_params(self, values: np.ndarray) -> None:
        self.params = np.asarray(values, dtype=np.float64)


class _FakeJoint:
    def __init__(self, idx: int) -> None:
        self.dofs_idx_local = [idx]


class _FakeRobotiqRobot:
    def __init__(self, variant: str, *, drop_equality: bool = False) -> None:
        from ufactory.simulation.robotiq_adapter import robotiq_mimic_equality_names

        spec = get_robotiq_spec(variant)
        names = sorted(robotiq_mimic_equality_names(variant))
        if drop_equality:
            names = names[:-1]
        self.equalities = [_RobotiqEquality(n) for n in names]
        self._joints = {name: _FakeJoint(i) for i, name in enumerate(spec.joint_names)}
        self.force_calls: list = []
        self.kp_calls: list = []
        self.kv_calls: list = []

    def get_joint(self, name: str) -> _FakeJoint:
        return self._joints[name]

    def get_dofs_position(self, idx: list[int]):
        import torch

        return torch.zeros((1, len(idx)), dtype=torch.float64)

    def control_dofs_force(self, vals, idx: list[int]) -> None:
        self.force_calls.append((vals, idx))

    def set_dofs_kp(self, vals, idx: list[int]) -> None:
        self.kp_calls.append((vals, idx))

    def set_dofs_kv(self, vals, idx: list[int]) -> None:
        self.kv_calls.append((vals, idx))

    def set_dofs_armature(self, vals, idx: list[int]) -> None:
        del vals, idx

    def set_dofs_damping(self, vals, idx: list[int]) -> None:
        del vals, idx

    def set_dofs_frictionloss(self, vals, idx: list[int]) -> None:
        del vals, idx


def test_g2_contact_substep_boundary_accepts_2_at_200hz_and_250hz() -> None:
    assert validate_g2_contact_substeps(dt=0.004, substeps=2) == pytest.approx(0.002)
    assert validate_g2_contact_substeps(dt=0.005, substeps=2) == pytest.approx(G2_MAX_RIGID_SUBSTEP_DT_S)


def test_g2_contact_substep_guard_rejects_excessive_substep_dt() -> None:
    with pytest.raises(ValueError, match=rf"{G2_PHYSICS_PROFILE}.*2\.5 ms.*substeps=1.*at least 2"):
        validate_g2_contact_substeps(dt=0.004, substeps=1)
    with pytest.raises(ValueError, match=rf"{G2_PHYSICS_PROFILE}.*2\.5 ms.*substeps=7.*at least 8"):
        validate_g2_contact_substeps(dt=0.02, substeps=7)


@pytest.mark.parametrize(
    ("dt", "substeps"),
    [(0.0, 32), (float("nan"), 32), (0.02, 0), (0.02, 31.5), (0.02, 32.0), (0.02, "32")],
)
def test_g2_contact_substep_guard_rejects_invalid_values(dt: float, substeps: object) -> None:
    with pytest.raises(ValueError):
        validate_g2_contact_substeps(dt=dt, substeps=substeps)


def test_robotiq_substep_guard() -> None:
    assert validate_robotiq_contact_substeps(dt=0.005, substeps=2, variant="robotiq_2f_85") == pytest.approx(0.0025)
    assert validate_robotiq_contact_substeps(dt=0.004, substeps=2, variant="robotiq_2f_140") == pytest.approx(0.002)
    with pytest.raises(ValueError, match="Use at least 2 substeps"):
        validate_robotiq_contact_substeps(dt=0.004, substeps=1, variant="robotiq_2f_140")
    with pytest.raises(ValueError, match="Use at least 8 substeps"):
        validate_robotiq_contact_substeps(dt=0.02, substeps=7, variant="robotiq_2f_140")
    with pytest.raises(ValueError):
        validate_robotiq_contact_substeps(dt=0.0, substeps=2)


def test_shared_g2_mimic_policy_configures_all_five_linkage_equalities() -> None:
    pytest.importorskip("torch")
    from ufactory.simulation.g2_adapter import (
        G2_MIMIC_CONSTRAINT_SOL_PARAMS,
        G2_MIMIC_EQUALITY_NAMES,
        configure_g2_mimic_constraints,
    )

    equalities = [_G2Equality(name) for name in sorted(G2_MIMIC_EQUALITY_NAMES)] + [_G2Equality("unrelated")]

    assert configure_g2_mimic_constraints(SimpleNamespace(equalities=equalities)) == 5
    expected = np.asarray(G2_MIMIC_CONSTRAINT_SOL_PARAMS, dtype=np.float64)
    np.testing.assert_array_equal(G2_MIMIC_CONSTRAINT_SOL_PARAMS, (0.02, 1.0, 0.9, 0.95, 0.001, 0.5, 2.0))
    for equality in equalities[:-1]:
        np.testing.assert_array_equal(equality.sol_params, expected)
    assert equalities[-1].sol_params is None


def test_shared_g2_mimic_policy_rejects_a_partial_linkage() -> None:
    pytest.importorskip("torch")
    from ufactory.simulation.g2_adapter import G2_MIMIC_EQUALITY_NAMES, configure_g2_mimic_constraints

    equalities = [_G2Equality(name) for name in sorted(G2_MIMIC_EQUALITY_NAMES)[:-1]]

    with pytest.raises(RuntimeError, match="missing G2 mimic equalities"):
        configure_g2_mimic_constraints(SimpleNamespace(equalities=equalities))


@pytest.mark.parametrize("variant", ["robotiq_2f_85", "robotiq_2f_140"])
def test_robotiq_mimic_constraints_and_drive_setup(variant: str) -> None:
    pytest.importorskip("torch")
    from ufactory.simulation.robotiq_adapter import (
        ROBOTIQ_MIMIC_CONSTRAINT_SOL_PARAMS,
        configure_robotiq_drive,
        configure_robotiq_mimic_constraints,
    )

    robot = _FakeRobotiqRobot(variant)
    assert configure_robotiq_mimic_constraints(robot, variant) == 5
    for eq in robot.equalities:
        np.testing.assert_allclose(eq.params, ROBOTIQ_MIMIC_CONSTRAINT_SOL_PARAMS)

    incomplete = _FakeRobotiqRobot(variant, drop_equality=True)
    with pytest.raises(RuntimeError, match="missing Robotiq mimic equalities"):
        configure_robotiq_mimic_constraints(incomplete, variant)

    drive, all_idx = configure_robotiq_drive(robot, variant)
    assert drive == [0]
    assert all_idx == list(range(6))
    assert len(robot.force_calls[0][1]) == 5


@pytest.mark.parametrize(("variant", "open_gap_m"), [("robotiq_2f_85", 0.085), ("robotiq_2f_140", 0.140)])
def test_robotiq_contact_collision_backend_clamps_gap_to_object_width(variant: str, open_gap_m: float) -> None:
    pytest.importorskip("trimesh")
    inner = MagicMock()
    backend = RobotiqContactCollisionBackend(inner, variant=variant, object_width_m=0.030)
    spec = get_robotiq_spec(variant)
    q = np.zeros(6)
    backend.check(q, stage="grip", gripper_drive=spec.gap_m_to_sim_drive(0.010))
    passed_drive = inner.check.call_args.kwargs["gripper_drive"]
    assert passed_drive == pytest.approx(spec.gap_m_to_sim_drive(0.030), abs=1e-6)

    with pytest.raises(ValueError):
        RobotiqContactCollisionBackend(inner, variant=variant, object_width_m=open_gap_m)

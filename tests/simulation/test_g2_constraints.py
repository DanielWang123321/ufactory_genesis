from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ufactory.simulation.g2_adapter import (
    G2_MAX_RIGID_SUBSTEP_DT_S,
    G2_MIMIC_CONSTRAINT_SOL_PARAMS,
    G2_MIMIC_EQUALITY_NAMES,
    G2_PHYSICS_PROFILE,
    configure_g2_mimic_constraints,
    validate_g2_contact_substeps,
)


class _Equality:
    def __init__(self, name: str) -> None:
        self.name = name
        self.sol_params: np.ndarray | None = None

    def set_sol_params(self, value: np.ndarray) -> None:
        self.sol_params = value.copy()


def test_g2_contact_substep_boundary_accepts_32_at_50_hz() -> None:
    assert validate_g2_contact_substeps(dt=0.02, substeps=32) == pytest.approx(G2_MAX_RIGID_SUBSTEP_DT_S)


def test_g2_contact_substep_guard_rejects_31_at_50_hz() -> None:
    with pytest.raises(ValueError, match=rf"{G2_PHYSICS_PROFILE}.*0\.625 ms.*substeps=31.*at least 32"):
        validate_g2_contact_substeps(dt=0.02, substeps=31)


@pytest.mark.parametrize(
    ("dt", "substeps"),
    [(0.0, 32), (float("nan"), 32), (0.02, 0), (0.02, 31.5), (0.02, 32.0), (0.02, "32")],
)
def test_g2_contact_substep_guard_rejects_invalid_values(dt: float, substeps: object) -> None:
    with pytest.raises(ValueError):
        validate_g2_contact_substeps(dt=dt, substeps=substeps)


def test_shared_g2_mimic_policy_configures_all_five_linkage_equalities() -> None:
    equalities = [_Equality(name) for name in sorted(G2_MIMIC_EQUALITY_NAMES)] + [_Equality("unrelated")]

    assert configure_g2_mimic_constraints(SimpleNamespace(equalities=equalities)) == 5
    expected = np.asarray(G2_MIMIC_CONSTRAINT_SOL_PARAMS, dtype=np.float64)
    np.testing.assert_array_equal(G2_MIMIC_CONSTRAINT_SOL_PARAMS, (0.02, 1.0, 0.9, 0.95, 0.001, 0.5, 2.0))
    for equality in equalities[:-1]:
        np.testing.assert_array_equal(equality.sol_params, expected)
    assert equalities[-1].sol_params is None


def test_shared_g2_mimic_policy_rejects_a_partial_linkage() -> None:
    equalities = [_Equality(name) for name in sorted(G2_MIMIC_EQUALITY_NAMES)[:-1]]

    with pytest.raises(RuntimeError, match="missing G2 mimic equalities"):
        configure_g2_mimic_constraints(SimpleNamespace(equalities=equalities))

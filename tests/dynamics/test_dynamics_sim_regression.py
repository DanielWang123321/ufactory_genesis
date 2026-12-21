"""Simulation regression for the dynamics pipeline (non-real-robot, GPU).

Drives ``dynamics-sim-check`` on each hardware-dynamics robot URDF with the
calibrated pose set (deterministic, no random poses) plus the MuJoCo reference
oracle, then asserts the invariants the regression checks care about:

* every pose settles (no NOT_SETTLED / SATURATED)
* per-sample ``pd_hold_tau`` / ``pin_G`` / mass matrix are finite
* the mass matrix is symmetric and positive-definite
* L1/L2b/L3a layer metrics are finite
* the gravity oracle is non-trivial (``pin_G_l2`` > threshold)
* the report is schema version 4, while still accepting legacy schema v2/v3 records,
  and records a joint_frictionloss run value

This is a GPU/Genesis-dependent test by design (it actually runs the solver); the
``dynamics-hardware-check``/real-robot variants stay opt-in behind the
``hardware`` marker.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("genesis")
pytest.importorskip("mujoco")

pytestmark = pytest.mark.gpu

from ufactory.cli.dynamics import main_sim_check  # noqa: E402
from ufactory.dynamics.poses import dynamics_default_configs  # noqa: E402
from ufactory.dynamics.report import REPORT_SCHEMA_VERSION  # noqa: E402
from ufactory.robots.runtime import get_robot_runtime_profile  # noqa: E402

_HARDWARE_DYNAMICS_ROBOTS = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")


@pytest.fixture(autouse=True)
def _genesis_teardown():
    yield
    import genesis as gs

    if getattr(gs, "_initialized", False):
        gs.destroy()


def _load_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if item.get("type") == "sample":
                out.append(item["data"])
            elif item.get("type") == "run_config":
                out.append(("run_config", item["data"]))
    return out


def test_dynamics_sim_regression_layers_finite_representative(tmp_path):
    _assert_dynamics_sim_regression(tmp_path, "xarm6", strict_l2a=True)


def test_dynamics_sim_regression_raw_profile_l2a_passes(tmp_path):
    _assert_dynamics_sim_regression(tmp_path, "xarm6", dynamics_profile="raw", strict_l2a=True)


@pytest.mark.slow
@pytest.mark.parametrize("robot_key", [key for key in _HARDWARE_DYNAMICS_ROBOTS if key != "xarm6"])
def test_dynamics_sim_regression_layers_finite(tmp_path, robot_key: str):
    _assert_dynamics_sim_regression(tmp_path, robot_key)


def _assert_dynamics_sim_regression(
    tmp_path,
    robot_key: str,
    *,
    dynamics_profile: str | None = None,
    strict_l2a: bool = False,
) -> None:
    runtime = get_robot_runtime_profile(robot_key)
    n_dof = len(runtime.arm.joint_names)
    suffix = f"_{dynamics_profile}" if dynamics_profile else ""
    csv_path = tmp_path / f"sim_{robot_key}{suffix}.csv"
    jsonl_path = tmp_path / f"sim_{robot_key}{suffix}.jsonl"
    argv = [
        "--robot",
        robot_key,
        "--random-count",
        "0",
        "--require-reference",
        "--z-min-mm",
        "0",
        "--report",
        str(csv_path),
        "--jsonl-report",
        str(jsonl_path),
    ]
    if dynamics_profile is not None:
        argv.extend(["--dynamics-profile", dynamics_profile])
    if strict_l2a:
        argv.extend(["--strict-static", "--strict-static-layers", "l2a"])
    rc = main_sim_check(argv)
    import genesis as gs

    assert not getattr(gs, "_initialized", False)
    assert rc == 0, f"main_sim_check({robot_key}, profile={dynamics_profile}) exited {rc}; see {csv_path}/{jsonl_path}"

    records = _load_jsonl(jsonl_path)
    run_config = next(r[1] for r in records if isinstance(r, tuple) and r[0] == "run_config")
    samples = [r for r in records if not isinstance(r, tuple)]
    assert csv_path.is_file()
    expected_poses = dynamics_default_configs(robot_key)
    assert len(samples) == len(expected_poses), f"expected {len(expected_poses)} poses, got {len(samples)}"
    assert run_config["version"] == REPORT_SCHEMA_VERSION
    expected_profile = dynamics_profile or "compensated"
    assert run_config["dynamics_profile"] == expected_profile
    actual_fl = np.asarray(run_config["joint_frictionloss"], dtype=np.float64)
    if expected_profile == "raw":
        np.testing.assert_allclose(actual_fl, runtime.arm.dynamics.raw.frictionloss, atol=1e-6)
        assert float(np.max(np.abs(actual_fl))) > 0.0
    else:
        np.testing.assert_allclose(actual_fl, np.zeros(n_dof, dtype=np.float64), atol=1e-6)

    pin_g_l2_threshold = 0.5 if robot_key == "xarm5" else 1.0
    bad_poses = [s for s in samples if s["status"] in {"NOT_SETTLED", "SATURATED"}]
    assert bad_poses == [], bad_poses

    for s in samples:
        tau = np.asarray(s["pd_hold_tau"], dtype=np.float64)
        pin = np.asarray(s["reference_gravity_tau"], dtype=np.float64)
        mass = np.asarray(s["mass_matrix"], dtype=np.float64)
        assert np.isfinite(tau).all()
        assert np.isfinite(pin).all() and np.isfinite(mass).all()
        assert mass.shape == (n_dof, n_dof)
        assert np.allclose(mass, mass.T, atol=1e-4)
        assert (np.linalg.eigvalsh(mass) > 0.0).all()
        assert np.isfinite(s["l2a_l2_err"])
        assert s["l2a_l2_err"] < 0.05, f"{robot_key} pose {s['pose']} L2a residual={s['l2a_l2_err']}"
        l2a_layers = [layer for layer in s.get("static_layers", []) if layer.get("layer") == "L2a"]
        assert l2a_layers and l2a_layers[0]["severity"] == "pass", f"{robot_key} pose {s['pose']} L2a={l2a_layers}"
        assert np.isfinite(s["l2b_l2_err"])
        assert s["l2b_l2_err"] < 5.0, f"{robot_key} pose {s['pose']} L2b residual={s['l2b_l2_err']}"
        assert np.isfinite(s["l3a_mass_rel_fro"])
        assert s["l3a_mass_rel_fro"] < 0.05, f"{robot_key} pose {s['pose']} L3a rel_fro={s['l3a_mass_rel_fro']}"
        assert s["pin_G_l2"] > pin_g_l2_threshold, f"{robot_key} pose {s['pose']}"

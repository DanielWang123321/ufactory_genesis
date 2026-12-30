"""Unit tests for layered static dynamics analysis (L2/L3)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from ufactory.dynamics.analysis import (
    LAYER_L2A,
    LAYER_L2B,
    LAYER_L3A,
    LAYER_L3B,
    StaticPoseAnalysis,
    analyze_current_vs_gravity,
    analyze_genesis_internal,
    analyze_mass_matrices,
    analyze_reference_vs_real,
    build_dynamics_sample,
    build_static_pose_analysis,
    estimate_pd_residual,
    motor_current_to_torque,
    parse_strict_static_layers,
    static_friction_band_nm,
    summarize_static_layers,
)
from ufactory.dynamics.report import (
    GenesisDynamicsSample,
    SafePose,
    ValidationStatus,
)
from ufactory.robots.runtime import get_robot_runtime_profile


def _runtime():
    return get_robot_runtime_profile("xarm6")


def _genesis_sample(
    *,
    pd_hold: np.ndarray | None = None,
    dof_force: np.ndarray | None = None,
    settled: bool = True,
) -> GenesisDynamicsSample:
    n = 6
    pd = np.asarray(pd_hold if pd_hold is not None else np.ones(n), dtype=np.float64)
    dof = np.asarray(dof_force if dof_force is not None else np.zeros(n), dtype=np.float64)
    return GenesisDynamicsSample(
        q_actual=np.zeros(n),
        qvel=np.zeros(n),
        pd_hold_tau=pd,
        actual_dof_force=dof,
        mass_matrix=np.eye(n),
        settled=settled,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )


def test_estimate_pd_residual_matches_formula():
    kp = np.array([100.0, 200.0])
    kv = np.array([10.0, 20.0])
    residual = estimate_pd_residual([0.1, 0.2], [0.0, 0.0], [0.05, 0.1], kp=kp, kv=kv)
    expected = np.array([100.0 * 0.1 - 10.0 * 0.05, 200.0 * 0.2 - 20.0 * 0.1])
    np.testing.assert_allclose(residual, expected)


def test_l2a_passes_when_dof_force_balanced():
    # At settled static hold Genesis get_dofs_control_force() == G(q) while
    # get_dofs_force() (net smooth DOF force balance) settles to ~0 Nm.
    sample = _genesis_sample(
        pd_hold=np.array([0.0, -8.38, -16.26, -0.13, -1.64, 0.0]),
        dof_force=np.zeros(6),
    )
    layer = analyze_genesis_internal(sample, runtime_profile=_runtime())
    assert layer.layer == LAYER_L2A
    assert layer.severity == "pass"
    assert layer.l2_err == pytest.approx(0.0)


def test_l2a_warns_or_fails_on_nonzero_dof_force_imbalance():
    warn_sample = _genesis_sample(dof_force=np.array([0.6, 0.0, 0.0, 0.0, 0.0, 0.0]))
    warn_layer = analyze_genesis_internal(warn_sample, runtime_profile=_runtime())
    assert warn_layer.severity == "warn"

    fail_sample = _genesis_sample(dof_force=np.ones(6))
    fail_layer = analyze_genesis_internal(fail_sample, runtime_profile=_runtime())
    assert fail_layer.severity == "fail"


def test_mass_matrix_relative_frobenius():
    m_gen = np.eye(6)
    m_ref = np.eye(6) * 1.02
    layer, rel = analyze_mass_matrices(m_gen, m_ref, runtime_profile=_runtime())
    assert layer.layer == LAYER_L3A
    assert rel > 0.0
    assert layer.severity in {"pass", "warn", "fail"}


def test_build_static_pose_analysis_without_reference_only_l2a():
    analysis = build_static_pose_analysis(
        "0",
        np.zeros(6),
        _genesis_sample(),
        runtime_profile=_runtime(),
        reference=None,
    )
    assert len(analysis.layers) == 1
    assert analysis.layers[0].layer == LAYER_L2A
    assert analysis.clamp_slack_est is not None


def test_build_static_pose_analysis_with_mock_reference():
    reference = MagicMock()
    reference.gravity.return_value = np.ones(6)
    reference.rnea.return_value = np.ones(6)
    reference.mass_matrix.return_value = np.eye(6)
    analysis = build_static_pose_analysis(
        "0",
        np.zeros(6),
        _genesis_sample(),
        runtime_profile=_runtime(),
        reference=reference,
        tau_real=np.ones(6),
    )
    layers = {layer.layer for layer in analysis.layers}
    assert LAYER_L2A in layers
    assert LAYER_L2B in layers
    assert LAYER_L3B in layers
    assert analysis.mass_rel_fro is not None
    # New L2b oracle: pd_hold_tau vs ref_G(q_actual). Here both are ones(6),
    # so the L2b residual must be ~0 (pass), confirming the gravity oracle is
    # the controller output compared to G(q), not the old ~0 ``gravity_est``.
    l2b = next(layer for layer in analysis.layers if layer.layer == LAYER_L2B)
    assert l2b.l2_err < 1e-6
    assert l2b.notes == "pd_hold_tau vs ref_G"


def test_l1_pass_unchanged_when_l3_warns_by_default():
    pose = SafePose("0", np.zeros(6), 108.0)
    runtime = _runtime()
    # pd_hold is ones(6). Put J1 gravity far enough above it that the residual
    # exceeds the absolute error limit (10% of the official max torque).
    gravity = np.zeros(6, dtype=np.float64)
    gravity[0] = 1.0 + float(runtime.dynamics.abs_err_limits[0]) + 5.0
    reference = MagicMock()
    reference.gravity.return_value = gravity
    reference.rnea.return_value = gravity
    reference.mass_matrix.return_value = np.eye(6) * 2.0
    sample = build_dynamics_sample(
        pose,
        _genesis_sample(),
        runtime_profile=runtime,
        tau_real=np.ones(6),
        reference=reference,
    )
    assert sample.status == ValidationStatus.PASS
    assert any(layer.severity != "pass" for layer in sample.static_layers) or sample.static_warnings
    # L2b compares pd_hold_tau with ref_G(q_actual). The J1 residual is above
    # the absolute error limit, so the layer must warn or fail.
    l2b = next(layer for layer in sample.static_layers if layer.layer == LAYER_L2B)
    assert l2b.severity in {"warn", "fail"}
    assert l2b.l2_err > 1.0


def test_strict_static_summary_flags_warn_layers():
    warn_layer = SimpleNamespace(layer=LAYER_L3B, severity="warn")
    analysis = StaticPoseAnalysis(pose="0", layers=[warn_layer])
    _, strict_fail = summarize_static_layers([analysis], strict_layers=frozenset({LAYER_L3B}))
    assert strict_fail is True


def test_parse_strict_static_layers_aliases():
    assert "L2a" in parse_strict_static_layers("l2a")
    assert "L2a" in parse_strict_static_layers("l2")
    assert "L3b" in parse_strict_static_layers("l3")
    assert len(parse_strict_static_layers("all")) == 4


@pytest.mark.parametrize(
    ("value", "expected_count"),
    [
        (None, 4),
        ("l2a,l3a", 2),
    ],
)
def test_parse_strict_static_layers_counts(value, expected_count):
    assert len(parse_strict_static_layers(value)) == expected_count


def test_analyze_reference_vs_real_uses_scaled_limits():
    runtime = _runtime()
    ref_g = np.zeros(6)
    tau_real = np.zeros(6)
    tau_real[0] = runtime.dynamics.abs_err_limits[0] * runtime.dynamics.ref_vs_real_abs_scale + 0.01
    layer = analyze_reference_vs_real(ref_g, tau_real, runtime_profile=runtime)
    assert layer.layer == LAYER_L3B
    assert layer.severity in {"warn", "fail"}


def test_pd_hold_check_xarm5_pose4_tracking_saturation_bypass():
    """Regression: pose 4 saturated pd_hold_tau on J4 while ref_G stays ~1 Nm."""
    from ufactory.dynamics.analysis import (
        evaluate_pd_hold_check,
        genesis_sample_for_torque_compare,
    )

    runtime = get_robot_runtime_profile("xarm5")
    target_q = np.deg2rad([90.0, -90.0, -60.0, 160.0, -90.0])
    q_actual = np.deg2rad([90.0, -90.216, -59.898, 155.574, -90.005])
    j4_effort = float(runtime.arm.effort_limits[3])
    sample = GenesisDynamicsSample(
        q_actual=q_actual,
        qvel=np.zeros(5),
        pd_hold_tau=np.array([0.0006, 11.318, -3.549, j4_effort, 0.0824]),
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=False,
        saturated=True,
        pos_err=float(np.abs(q_actual - target_q).max()),
        vel_mag=0.0,
    )
    reference = MagicMock()
    reference.gravity.side_effect = lambda q: np.array(
        [-0.0, 11.317, -3.548, -0.897, 0.0],
        dtype=np.float64,
    )

    gate = evaluate_pd_hold_check(sample, target_q, runtime_profile=runtime, reference=reference)
    assert gate.block_hardware is False
    assert gate.reason == "pd_tracking_saturation"
    assert gate.tracking_limited_joints == (3,)

    compare_sample = genesis_sample_for_torque_compare(sample, gate)
    assert compare_sample.settled is True
    assert compare_sample.saturated is False
    assert compare_sample.pd_hold_tau[3] == pytest.approx(-0.897, abs=0.05)


def test_analyze_current_vs_gravity_accepts_static_friction_band():
    """Real 2026-12-08 xArm6 P0 hold: Kt*I differs from G by up to ~6 Nm inside/near raw friction band."""
    runtime = _runtime()
    ref_g = np.array([0.0, -8.378, -16.259, -0.130, -1.642, 0.0], dtype=np.float64)
    kt = np.asarray(runtime.arm.dynamics.kt_output_nm_per_a, dtype=np.float64)
    kt_i_target = np.array([-6.03, -5.61, -13.67, 1.30, -3.08, 0.34], dtype=np.float64)
    current = kt_i_target / kt

    tau_cur = motor_current_to_torque(current, runtime)
    assert tau_cur is not None
    np.testing.assert_allclose(tau_cur, kt_i_target, atol=1e-9)

    band = static_friction_band_nm(runtime, 6)
    assert np.all(band > 0.0)
    res = analyze_current_vs_gravity(tau_cur, ref_g, runtime_profile=runtime)
    assert res.passed is True
    assert res.severity == "pass"
    # J2, J3, J4, J6 lie strictly inside raw frictionloss band -> zero excess
    assert res.excess_nm[1] == pytest.approx(0.0)
    assert res.excess_nm[2] == pytest.approx(0.0)
    assert res.excess_nm[3] == pytest.approx(0.0)
    assert res.excess_nm[5] == pytest.approx(0.0)
    assert res.excess_l2_nm < 2.0


def test_analyze_current_vs_gravity_flags_out_of_band_torque():
    runtime = _runtime()
    ref_g = np.zeros(6, dtype=np.float64)
    band = static_friction_band_nm(runtime, 6)
    # Push J2 well past friction_band + 1.5 * abs_err_limit
    bad_tau = np.zeros(6, dtype=np.float64)
    bad_tau[1] = float(band[1] + runtime.dynamics.abs_err_limits[1] * 1.8)
    res = analyze_current_vs_gravity(bad_tau, ref_g, runtime_profile=runtime)
    assert res.passed is False
    assert res.severity == "fail"
    assert res.excess_nm[1] > runtime.dynamics.abs_err_limits[1] * 1.5


def test_build_dynamics_sample_evaluates_current_friction_band():
    runtime = _runtime()
    pose = SafePose("0", np.zeros(6), 120.0)
    g_ref = np.array([0.0, -7.33, -9.85, -0.22, -0.91, 0.0], dtype=np.float64)
    genesis = _genesis_sample(pd_hold=g_ref, dof_force=np.zeros(6))
    kt = np.asarray(runtime.arm.dynamics.kt_output_nm_per_a, dtype=np.float64)
    band = static_friction_band_nm(runtime, 6)

    # Inside friction band: should pass with zero excess
    cur_ok = (g_ref + 0.5 * band) / kt
    sample_ok = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=g_ref,
        current_real=cur_ok,
        reference_gravity_tau=g_ref,
        n_real_samples=5,
    )
    assert sample_ok.tau_current_band_status == "pass"
    assert sample_ok.tau_current_excess_l2 == pytest.approx(0.0)

    # Far outside friction band: should fail and append diagnostic warning
    bad_offset = np.zeros(6, dtype=np.float64)
    bad_offset[1] = float(band[1] + runtime.dynamics.abs_err_limits[1] * 2.0)
    sample_bad = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=g_ref,
        current_real=(g_ref + bad_offset) / kt,
        reference_gravity_tau=g_ref,
        n_real_samples=5,
    )
    assert sample_bad.tau_current_band_status == "fail"
    assert any("Kt*I friction band" in w for w in sample_bad.static_warnings)


def test_evaluate_pd_hold_check_ok_and_all_block_cases():
    from ufactory.dynamics.analysis import (
        evaluate_pd_hold_check,
        genesis_sample_for_torque_compare,
    )

    runtime = get_robot_runtime_profile("xarm5")
    limits = np.asarray(runtime.arm.effort_limits, dtype=np.float64)
    target_q = np.zeros(5, dtype=np.float64)

    # Settled & unsaturated -> ok
    ok_sample = GenesisDynamicsSample(
        q_actual=target_q,
        qvel=np.zeros(5),
        pd_hold_tau=np.zeros(5),
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    ok_gate = evaluate_pd_hold_check(ok_sample, target_q, runtime_profile=runtime, reference=None)
    assert ok_gate.block_hardware is False
    assert ok_gate.reason == "ok"

    # Case 1: unsettled, no joint saturated
    unsettled = GenesisDynamicsSample(
        q_actual=target_q + 0.01,
        qvel=np.zeros(5),
        pd_hold_tau=np.zeros(5),
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=False,
        saturated=False,
        pos_err=0.01,
        vel_mag=0.0,
    )
    g1 = evaluate_pd_hold_check(unsettled, target_q, runtime_profile=runtime, reference=None)
    assert g1.block_hardware is True and g1.reason == "not_settled"

    # Case 2: saturated, reference=None
    sat_tau = np.zeros(5, dtype=np.float64)
    sat_tau[3] = limits[3]
    q_err = np.zeros(5, dtype=np.float64)
    q_err[3] = 0.08
    saturated = GenesisDynamicsSample(
        q_actual=q_err,
        qvel=np.zeros(5),
        pd_hold_tau=sat_tau,
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=True,
        saturated=True,
        pos_err=0.08,
        vel_mag=0.0,
    )
    g2 = evaluate_pd_hold_check(saturated, target_q, runtime_profile=runtime, reference=None)
    assert g2.block_hardware is True and g2.reason == "saturated"

    # Case 3: saturated, reference.gravity raises
    bad_ref = MagicMock()
    bad_ref.gravity.side_effect = RuntimeError("ref unavailable")
    g3 = evaluate_pd_hold_check(saturated, target_q, runtime_profile=runtime, reference=bad_ref)
    assert g3.block_hardware is True and g3.reason == "saturated"

    # Case 4a: saturated joint has high true gravity (|ref_G| >= limits * 0.25)
    high_g_ref = MagicMock()
    high_g = np.zeros(5, dtype=np.float64)
    high_g[3] = limits[3] * 0.5
    high_g_ref.gravity.return_value = high_g
    g4a = evaluate_pd_hold_check(saturated, target_q, runtime_profile=runtime, reference=high_g_ref)
    assert g4a.block_hardware is True and g4a.reason == "saturated"
    assert genesis_sample_for_torque_compare(saturated, g4a) is saturated

    # Case 4b: saturated joint is tracking-limited, but another non-saturated joint has larger error
    other_err = q_err.copy()
    other_err[1] = 0.20
    saturated_other_worst = GenesisDynamicsSample(
        q_actual=other_err,
        qvel=np.zeros(5),
        pd_hold_tau=sat_tau,
        actual_dof_force=np.zeros(5),
        mass_matrix=np.eye(5),
        settled=True,
        saturated=True,
        pos_err=0.20,
        vel_mag=0.0,
    )
    low_g_ref = MagicMock()
    low_g_ref.gravity.return_value = np.zeros(5, dtype=np.float64)
    g4b = evaluate_pd_hold_check(saturated_other_worst, target_q, runtime_profile=runtime, reference=low_g_ref)
    assert g4b.block_hardware is True and g4b.reason == "saturated"

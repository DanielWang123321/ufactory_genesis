"""Unit tests for dynamics static URDF checks, pose profiles, reports, plots, and comparisons."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ufactory.cli.dynamics import print_compare_table
from ufactory.dynamics.analysis import build_dynamics_sample, classify_torque_result, validate_urdf_dynamics
from ufactory.dynamics.plot import torque_plot_layout, write_torque_plot
from ufactory.dynamics.poses import dynamics_default_configs, xarm6_default_dynamics_configs
from ufactory.dynamics.report import (
    ABS_ERR_LIMITS,
    REPORT_SCHEMA_VERSION,
    DynamicsRunConfig,
    GenesisDynamicsSample,
    SafePose,
    ValidationStatus,
    compare_report_records,
    dynamics_report_paths,
    joint_torque_rows,
    read_report_records,
    sanitize_report_identity,
    torque_summary,
    write_csv_report,
    write_jsonl_report,
)
from ufactory.kinematics.calibration import build_calibrated_urdf
from ufactory.robots.paths import robot_urdf, xarm6_1305_urdf
from ufactory.robots.runtime import get_robot_runtime_profile


def test_xarm6_urdf_dynamics_static_checks_have_no_errors():
    issues = validate_urdf_dynamics(xarm6_1305_urdf())
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


def test_uf850_urdf_dynamics_static_checks_have_no_errors():
    issues = validate_urdf_dynamics(robot_urdf("uf850"))
    assert [issue for issue in issues if issue.severity == "ERROR"] == []


def test_sim_only_robot_urdf_dynamics_static_checks_have_no_errors():
    for robot_key in ("lite6", "xarm5", "xarm7"):
        issues = validate_urdf_dynamics(robot_urdf(robot_key))
        assert [issue for issue in issues if issue.severity == "ERROR"] == []


@pytest.mark.parametrize(
    ("robot_key", "expected_dof"),
    [
        ("xarm7", 7),
        ("uf850", 6),
        ("lite6", 6),
        ("xarm5", 5),
    ],
)
def test_non_xarm6_default_pose_set_is_balanced_hardware_profile(robot_key: str, expected_dof: int):
    runtime = get_robot_runtime_profile(robot_key)
    configs = dynamics_default_configs(robot_key, include_stress=True)
    names = {name for name, _ in configs}

    assert runtime.dynamics.supports_hardware_validation
    assert len(configs) == 20
    assert names == {str(i) for i in range(20)}
    assert {len(q) for _, q in configs} == {expected_dof}
    assert len(runtime.dynamics.abs_err_limits) == runtime.model.dof
    assert len(runtime.arm.effort_limits) == runtime.model.dof
    assert len(runtime.arm.kp) == runtime.model.dof
    assert len(runtime.arm.kv) == runtime.model.dof


def test_default_pose_set_is_enterprise_scale_and_excludes_stress_pose():
    configs = xarm6_default_dynamics_configs()
    names = {name for name, _ in configs}
    assert len(configs) == 20
    assert names == {str(i) for i in range(20)}
    stress_names = {name for name, _ in xarm6_default_dynamics_configs(include_stress=True)}
    assert stress_names == {str(i) for i in range(20)}


def test_torque_classification_distinguishes_bias_like_single_joint_failure():
    abs_err = np.array([0.1, 0.2, 0.1, 0.1, 0.1, ABS_ERR_LIMITS[5] + 0.05])
    rel_err = abs_err / (ABS_ERR_LIMITS / 0.10)
    status = classify_torque_result(
        settled=True,
        saturated=False,
        tau_real=np.zeros(6),
        abs_err=abs_err,
        rel_err=rel_err,
        l2_err=float(np.linalg.norm(abs_err)),
    )
    assert status == ValidationStatus.FAIL_BIAS


def test_report_jsonl_and_csv_roundtrip(tmp_path: Path):
    pose = SafePose("0", np.zeros(6), 108.0)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(6),
        qvel=np.zeros(6),
        pd_hold_tau=np.ones(6),
        actual_dof_force=np.zeros(6),
        mass_matrix=np.eye(6),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample = build_dynamics_sample(pose, genesis, tau_real=np.ones(6), n_real_samples=3)
    run_config = DynamicsRunConfig(robot_key="xarm6_1305", urdf_path=xarm6_1305_urdf(), mode="unit")

    jsonl = tmp_path / "report.jsonl"
    csv = tmp_path / "report.csv"
    write_jsonl_report([sample], jsonl, run_config=run_config)
    write_csv_report([sample], csv)

    assert read_report_records(jsonl)[0]["pose"] == "0"
    assert read_report_records(csv)[0]["pose"] == "0"
    csv_text = csv.read_text(encoding="utf-8")
    assert "schema_version,pose" in csv_text
    assert "torque_l2_err_nm" in csv_text
    assert "genesis_tau_J1_nm" in csv_text
    assert "sdk_tau_mean_J1_nm" in csv_text
    assert "l2a_l2_err_nm" in csv_text
    assert "l3a_mass_rel_fro" in csv_text
    assert read_report_records(csv)[0]["schema_version"] == REPORT_SCHEMA_VERSION


def test_default_dynamics_report_paths_use_identity_and_run_stamps(tmp_path: Path):
    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity="XI1305/ABC 123",
        report_root=tmp_path,
        stamp="20260702_103201",
    )

    assert sanitize_report_identity("XI1305/ABC 123") == "XI1305_ABC_123"
    assert (
        csv_path == tmp_path / "dyn_ver_XI1305_ABC_123" / "20260702_1032" / "dyn_ver_XI1305_ABC_123_20260702_103201.csv"
    )
    assert jsonl_path == csv_path.with_suffix(".jsonl")
    assert plot_path == csv_path.with_name("dyn_ver_XI1305_ABC_123_20260702_103201_torque.png")


def test_explicit_report_paths_take_precedence(tmp_path: Path):
    csv_path, jsonl_path, plot_path = dynamics_report_paths(
        identity="XI1305",
        report=tmp_path / "manual.csv",
        jsonl_report=tmp_path / "manual-report.jsonl",
        stamp="20260702_103201",
    )

    assert csv_path == tmp_path / "manual.csv"
    assert jsonl_path == tmp_path / "manual-report.jsonl"
    assert plot_path == tmp_path / "manual_torque.png"


def test_v3_report_rows_expose_human_readable_torque_fields(tmp_path: Path):
    runtime = get_robot_runtime_profile("xarm7")
    pose = SafePose("5", np.zeros(7), 500.0)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(7),
        qvel=np.zeros(7),
        pd_hold_tau=np.array([0.0, 20.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        actual_dof_force=np.zeros(7),
        mass_matrix=np.eye(7),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=np.array([0.0, 34.159194, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tau_real_std=np.array([0.0, 0.298257, 0.0, 0.0, 0.0, 0.0, 0.0]),
        n_real_samples=31,
    )

    csv = tmp_path / "report.csv"
    write_csv_report([sample], csv, runtime_profile=runtime)
    text = csv.read_text(encoding="utf-8")

    assert "genesis_tau_J2_nm" in text
    assert "sdk_tau_mean_J2_nm" in text
    assert "abs_limit_J2_nm" in text
    assert "20.824854" in text
    assert "34.159194" in text
    summary = torque_summary(sample, runtime_profile=runtime)
    assert summary["worst_joint"] == "J2"
    assert summary["torque_l2_limit_nm"] == runtime.dynamics.l2_err_limit
    rows = joint_torque_rows(sample, runtime_profile=runtime)
    assert rows[1]["genesis_tau_nm"] == 20.824854
    assert rows[1]["sdk_tau_mean_nm"] == 34.159194


def test_read_report_records_supports_legacy_v2_csv(tmp_path: Path):
    csv = tmp_path / "legacy.csv"
    csv.write_text(
        "schema_version,pose,status,l2_err,q1,pd_hold_tau1,tau_real1,abs_err1\n2,home,PASS,1.0,0.0,3.0,1.0,2.0\n",
        encoding="utf-8",
    )

    record = read_report_records(csv)[0]
    assert record["schema_version"] == "2"
    assert record["signed_err"] == [2.0]
    assert record["abs_err"] == [2.0]


def test_read_report_records_distinguishes_v4_and_v5_csv_and_jsonl(tmp_path: Path):
    import json

    assert REPORT_SCHEMA_VERSION == "5"
    csv_v4 = tmp_path / "v4.csv"
    csv_v4.write_text(
        "schema_version,pose,status,torque_l2_err_nm,pin_G_l2_nm,q_cmd_J1_rad,genesis_tau_J1_nm,sdk_tau_mean_J1_nm,abs_err_J1_nm\n"
        "4,home,PASS,1.5,12.0,0.0,3.5,2.0,1.5\n",
        encoding="utf-8",
    )
    csv_v5 = tmp_path / "v5.csv"
    csv_v5.write_text(
        "schema_version,pose,status,torque_l2_err_nm,ref_G_l2_nm,q_cmd_J1_rad,genesis_tau_J1_nm,sdk_tau_mean_J1_nm,abs_err_J1_nm\n"
        "5,home,PASS,1.2,12.0,0.0,3.2,2.0,1.2\n",
        encoding="utf-8",
    )
    rec_v4 = read_report_records(csv_v4)[0]
    rec_v5 = read_report_records(csv_v5)[0]
    assert rec_v4["schema_version"] == "4" and rec_v4["l2_err"] == pytest.approx(1.5)
    assert rec_v5["schema_version"] == "5" and rec_v5["l2_err"] == pytest.approx(1.2)

    jsonl_v4 = tmp_path / "v4.jsonl"
    jsonl_v4.write_text(
        json.dumps({"type": "run_config", "data": {"version": "4"}})
        + "\n"
        + json.dumps({"type": "sample", "data": {"pose": "home", "pin_G_l2": 12.0, "l2_err": 1.5}})
        + "\n",
        encoding="utf-8",
    )
    jsonl_v5 = tmp_path / "v5.jsonl"
    jsonl_v5.write_text(
        json.dumps({"type": "run_config", "data": {"version": "5"}})
        + "\n"
        + json.dumps({"type": "sample", "data": {"pose": "home", "ref_G_l2": 12.0, "l2_err": 1.2}})
        + "\n",
        encoding="utf-8",
    )
    j4 = read_report_records(jsonl_v4)[0]
    j5 = read_report_records(jsonl_v5)[0]
    assert j4["_schema_version"] == "4" and "pin_G_l2" in j4
    assert j5["_schema_version"] == "5" and "ref_G_l2" in j5


def test_failure_detail_prints_theory_sdk_and_thresholds(capsys):
    runtime = get_robot_runtime_profile("xarm7")
    pose = SafePose("5", np.zeros(7), 500.0)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(7),
        qvel=np.zeros(7),
        pd_hold_tau=np.array([0.0, 20.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        actual_dof_force=np.zeros(7),
        mass_matrix=np.eye(7),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=np.array([0.0, 40.824854, 0.0, 0.0, 0.0, 0.0, 0.0]),
        tau_real_std=np.array([0.0, 0.298257, 0.0, 0.0, 0.0, 0.0, 0.0]),
        n_real_samples=31,
    )

    print_compare_table([sample], runtime_profile=runtime)
    out = capsys.readouterr().out

    assert "genesis_tau_nm" in out
    assert "sdk_tau_mean_nm" in out
    assert "abs_limit_nm" in out
    assert "20.824854" in out
    assert "40.824854" in out


def test_torque_plot_layouts_and_generation(tmp_path: Path):
    pytest.importorskip("matplotlib")
    runtime6 = get_robot_runtime_profile("xarm6")
    runtime7 = get_robot_runtime_profile("xarm7")
    assert torque_plot_layout(6) == (2, 3)
    assert torque_plot_layout(7) == (3, 3)

    pose6 = SafePose("0", np.zeros(6), 100.0)
    genesis6 = GenesisDynamicsSample(
        q_actual=np.zeros(6),
        qvel=np.zeros(6),
        pd_hold_tau=np.ones(6),
        actual_dof_force=np.zeros(6),
        mass_matrix=np.eye(6),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample6 = build_dynamics_sample(pose6, genesis6, runtime_profile=runtime6, tau_real=np.ones(6), n_real_samples=3)
    out6 = tmp_path / "xarm6_torque.png"
    assert write_torque_plot([sample6], out6, runtime_profile=runtime6)
    assert out6.exists() and out6.stat().st_size > 0

    pose7 = SafePose("0", np.zeros(7), 100.0)
    genesis7 = GenesisDynamicsSample(
        q_actual=np.zeros(7),
        qvel=np.zeros(7),
        pd_hold_tau=np.ones(7),
        actual_dof_force=np.zeros(7),
        mass_matrix=np.eye(7),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    sample7 = build_dynamics_sample(pose7, genesis7, runtime_profile=runtime7, tau_real=np.ones(7), n_real_samples=3)
    out7 = tmp_path / "xarm7_torque.png"
    assert write_torque_plot([sample7], out7, runtime_profile=runtime7)
    assert out7.exists() and out7.stat().st_size > 0

    dry_run_sample = build_dynamics_sample(pose6, genesis6, runtime_profile=runtime6, skip_reason="dry-run")
    assert not write_torque_plot([dry_run_sample], tmp_path / "dry_run.png", runtime_profile=runtime6)


def test_compare_report_records_uses_signed_residuals():
    old = [{"signed_err": [1, 2, 3, 4, 5, 6]}]
    new = [{"signed_err": [2, 2, 3, 4, 5, 9]}]
    stats = compare_report_records(old, new)
    assert stats[0]["bias_delta"] == 1
    assert stats[5]["new_bias"] == 9


def test_report_compare_supports_seven_dof():
    old = [{"signed_err": [1, 2, 3, 4, 5, 6, 7]}]
    new = [{"signed_err": [1, 2, 3, 4, 5, 6, 9]}]
    stats = compare_report_records(old, new)
    assert len(stats) == 7
    assert stats[6]["bias_delta"] == 2


def test_calibrated_urdf_defaults_to_cache(tmp_path: Path):
    kinematics = {
        f"joint{i}": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0} for i in range(1, 7)
    }
    out = Path(build_calibrated_urdf(xarm6_1305_urdf(), kinematics, suffix="unit", output_dir=str(tmp_path)))
    assert out.parent == tmp_path
    assert out.name.endswith("_calib.urdf")
    assert out.exists()


def test_report_roundtrip_and_compare_table_include_physical_current_fields(tmp_path: Path, capsys):
    runtime = get_robot_runtime_profile("xarm6")
    pose = SafePose("0", np.zeros(6), 150.0)
    g_ref = np.array([0.0, -7.33, -9.85, -0.22, -0.91, 0.0], dtype=np.float64)
    genesis = GenesisDynamicsSample(
        q_actual=np.zeros(6),
        qvel=np.zeros(6),
        pd_hold_tau=g_ref,
        actual_dof_force=np.zeros(6),
        mass_matrix=np.eye(6),
        settled=True,
        saturated=False,
        pos_err=0.0,
        vel_mag=0.0,
    )
    kt = np.asarray(runtime.arm.dynamics.kt_output_nm_per_a, dtype=np.float64)
    current = (g_ref + np.array([1.0, 2.0, -1.5, 0.5, -0.4, 0.2])) / kt
    sample = build_dynamics_sample(
        pose,
        genesis,
        runtime_profile=runtime,
        tau_real=g_ref,
        current_real=current,
        current_real_std=np.full(6, 0.02),
        reference_gravity_tau=g_ref,
        n_real_samples=10,
    )

    csv_path = tmp_path / "with_current.csv"
    jsonl_path = tmp_path / "with_current.jsonl"
    run_config = DynamicsRunConfig(robot_key="xarm6_1305", urdf_path=xarm6_1305_urdf(), mode="unit")
    write_csv_report([sample], csv_path, runtime_profile=runtime)
    write_jsonl_report([sample], jsonl_path, run_config=run_config, runtime_profile=runtime)

    csv_text = csv_path.read_text(encoding="utf-8")
    assert "tau_current_excess_l2_nm" in csv_text
    assert "tau_current_band_status" in csv_text
    assert "real_current_mean_J1_a" in csv_text
    assert "real_tau_current_J2_nm" in csv_text
    assert "tau_current_excess_J2_nm" in csv_text

    jsonl_rec = read_report_records(jsonl_path)[0]
    assert jsonl_rec["has_current_torque"] is True
    assert jsonl_rec["tau_current_band_status"] == "pass"
    assert jsonl_rec["torque_compare"]["source_sdk_semantics"] == "controller_gravity_model_at_static_hold"
    assert jsonl_rec["torque_compare"]["source_physical_current"] == "kt_output_times_actual_current_mean"

    print_compare_table([sample], runtime_profile=runtime)
    out = capsys.readouterr().out
    assert "Physical motor current check" in out
    assert "PASS" in out

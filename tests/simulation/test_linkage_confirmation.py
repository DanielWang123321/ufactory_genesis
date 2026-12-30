"""Unit tests for G2 and Robotiq 2F-85/2F-140 state confirmation, deadlines, and acceptance summary."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.config import load_runtime_config
from ufactory.config.models import G2SimulationConfig, RobotiqSimulationConfig
from ufactory.simulation.g2_model import G2Model
from ufactory.trajectory.g2_confirmation import (
    GripForceConfirmer,
    ReleaseConfirmer,
    force_at_target,
    grip_timeout_s,
    is_adjacent_control_tick,
    prepare_g2_program,
    prepare_robotiq_program,
    release_at_target,
    release_timeout_s,
    robotiq_grip_timeout_s,
    robotiq_release_timeout_s,
    summarize,
)
from ufactory.trajectory.segments import Program, Segment


def build_program(config, speed_percent=50, position_mm=0):
    from ufactory.cli.pick_place import _build_program

    return prepare_g2_program(_build_program(config), G2SimulationConfig(position_mm, speed_percent, 50))


@pytest.fixture(scope="module")
def config():
    return load_runtime_config("xarm6")


def test_arm_path_matches_source_example(config):
    from ufactory.cli.pick_place import _build_program

    source = _build_program(config)
    replica = build_program(config)
    assert [seg.label for seg in replica.segments] == [
        seg.label for seg in source.segments if seg.label != "grip-settle"
    ]
    source_by_label = {seg.label: seg for seg in source.segments}
    for copied in replica.segments:
        original = source_by_label[copied.label]
        if original.kind != "gripper":
            np.testing.assert_array_equal(copied.samples(50)[0], original.samples(50)[0])
            assert copied.duration == original.duration
    assert next(seg for seg in replica.segments if seg.label == "grip").gap_end == 0
    assert next(seg for seg in replica.segments if seg.label == "release").gap_end == 0.084


def test_gripper_phases_use_deadlines_and_keep_arm_path(config):
    slow = build_program(config, speed_percent=10)
    fast = build_program(config, speed_percent=90)
    close = next(seg for seg in slow.segments if seg.label == "grip")
    assert close.duration == pytest.approx(84 / 22.5 + 1, abs=0.02)
    assert next(seg for seg in fast.segments if seg.label == "grip").duration == 2
    assert next(seg for seg in slow.segments if seg.label == "release").duration == pytest.approx(
        84 / 22.5 + 1, abs=0.02
    )
    assert next(seg for seg in fast.segments if seg.label == "release").duration == 2
    assert "grip-settle" not in [seg.label for seg in slow.segments]
    for original, copied in zip(fast.segments, slow.segments, strict=True):
        if original.kind != "gripper":
            np.testing.assert_array_equal(copied.samples(50)[0], original.samples(50)[0])


def successful_observations():
    rows = []
    for phase, length in (
        ("grip", 2),
        ("lift", 20),
        ("transit", 20),
        ("release", 2),
        ("retreat", 20),
        ("return-home", 20),
    ):
        held = phase in {"grip", "lift", "transit"}
        for _ in range(length):
            rows.append(
                {
                    "time_s": (len(rows) + 1) / 50,
                    "phase": phase,
                    "object_base_x_mm": 300.0,
                    "object_base_y_mm": 300.0 if phase != "grip" else 0.0,
                    "object_base_z_mm": 115.0 if phase in {"lift", "transit"} else 15.0,
                    "tool_base_x_mm": 300.0,
                    "tool_base_y_mm": 0.0,
                    "tool_base_z_mm": 250.0,
                    "object_in_tool_x_mm": 0.0,
                    "object_in_tool_y_mm": 0.0,
                    "object_in_tool_z_mm": -180.0,
                    "object_in_pad_x_mm": 0.0,
                    "object_in_pad_y_mm": 0.0,
                    "object_in_pad_z_mm": 0.0,
                    "sensor_force_n": 37.8 if held else 0.0,
                    "left_normal_n": 37.8 if held else 0.0,
                    "right_normal_n": 37.8 if held else 0.0,
                    "expected_static_force_n": 37.8,
                    "drive_torque_nm": 4.0,
                    "torque_limit_nm": 4.1,
                    "motor_torque_estimate_nm": 0.29,
                    "gap_mm": 30.0 if held else 84.0,
                    "home_error_mm": 0.5,
                    "object_speed_mm_s": 0.0,
                }
            )
    return rows


def test_success_requires_observed_lift_transport_and_release(config):
    result = summarize(successful_observations(), config)
    assert result["passed"]
    assert result["place_error_mm"] == 0
    assert result["carry_max_slip_mm"] == 0


@pytest.mark.parametrize(
    "phase,key,value,failed",
    [
        ("lift", "object_base_z_mm", 15, "lifted_50mm"),
        ("transit", "object_base_z_mm", 15, "transit_clearance_20mm"),
        ("transit", "right_normal_n", 0, "transit_bilateral_95percent"),
        ("transit", "object_in_pad_z_mm", -6, "carry_slip_within_5mm"),
        ("return-home", "object_base_x_mm", 330, "placed_within_10mm"),
        ("return-home", "left_normal_n", 1, "released"),
        ("transit", "drive_torque_nm", 4.2, "torque_within_limit"),
    ],
)
def test_metrics_reject_false_success(config, phase, key, value, failed):
    rows = deepcopy(successful_observations())
    for row in rows:
        if row["phase"] == phase:
            row[key] = value
    result = summarize(rows, config)
    assert not result["passed"]
    assert failed in result["failed_checks"]


def test_slip_is_relative_to_actual_pads_rather_than_flange(config):
    rows = successful_observations()
    for row in rows:
        if row["phase"] == "transit":
            row["object_in_tool_z_mm"] -= 10
    result = summarize(rows, config)
    assert result["passed"]
    assert result["carry_max_slip_mm"] == 0
    assert result["carry_max_tool_displacement_mm"] == 10


@pytest.mark.parametrize("offset,original_passed", [(30, True), (60, False)])
def test_original_position_thresholds_are_reported_alongside_dev_quality(config, offset, original_passed):
    rows = successful_observations()
    rows[-1]["object_base_x_mm"] += offset
    result = summarize(rows, config)
    assert not result["passed"]
    assert result["source_example_thresholds_passed"] is original_passed


def test_packaging_omits_post_release_placement_distance_gate(config):
    rows = [
        {**row, "phase": "post-release-settle" if row["phase"] == "retreat" else row["phase"]}
        for row in successful_observations()
    ]
    rows[-1]["object_base_x_mm"] += 40
    result = summarize(rows, config, packaging=True)
    assert "placed_within_10mm" not in result["transport_checks"]
    assert result["transport_passed"]
    assert result["passed"]
    assert result["source_example_thresholds_passed"]


def force_sample(tick, left=37.8, right=37.8, target=37.8):
    return {"time_s": tick / 50, "left_normal_n": left, "right_normal_n": right, "expected_static_force_n": target}


def test_force_confirmation_requires_two_frames():
    gate = GripForceConfirmer()
    assert not gate.observe(force_sample(1))
    assert gate.consecutive_frames == 1
    assert gate.observe(force_sample(2))
    assert gate.confirmed_time_s == 0.04


def test_single_frame_impact_does_not_trigger():
    gate = GripForceConfirmer()
    assert not gate.observe(force_sample(1))
    assert not gate.observe(force_sample(2, left=60, right=60))
    assert gate.consecutive_frames == 0
    assert gate.confirmed_time_s is None


def test_interruption_restarts_confirmation_count():
    gate = GripForceConfirmer()
    assert not gate.observe(force_sample(1))
    assert not gate.observe(force_sample(2, left=0, right=0))
    assert not gate.observe(force_sample(3))
    assert gate.consecutive_frames == 1
    assert gate.observe(force_sample(4))
    assert gate.confirmed_time_s == 0.08


def test_missing_control_sample_restarts_confirmation_count():
    gate = GripForceConfirmer()
    assert not gate.observe(force_sample(1))
    assert not gate.observe(force_sample(3))
    assert gate.observe(force_sample(4))


@pytest.mark.parametrize("left,right", [(0, 75.6), (75.6, 0), (0.2, 75.4), (75.4, 0.2)])
def test_single_sided_contact_cannot_confirm_even_if_average_is_on_target(left, right):
    gate = GripForceConfirmer()
    for tick in range(1, 5):
        assert not gate.observe(force_sample(tick, left, right))


@pytest.mark.parametrize("ratio,expected", [(0.949, False), (0.95, True), (1, True), (1.05, True), (1.051, False)])
def test_force_band_is_relative_five_percent(ratio, expected):
    assert force_at_target(force_sample(1, left=2 * ratio, right=2 * ratio, target=2)) is expected


@pytest.mark.parametrize("speed,force,gap", [(10, 10, 10), (50, 50, 30), (90, 100, 70)])
def test_confirmation_uses_speed_force_and_actual_gap_model(speed, force, gap):
    pytest.importorskip("torch")
    from ufactory.simulation.g2_controller import G2Controller

    model = G2Model.load()
    controller = G2Controller(model)
    controller.command(0, speed, force)
    target = model.static_force_n(controller.force_lookup(), gap)
    gate = GripForceConfirmer()
    assert not gate.observe(force_sample(1, target, target, target))
    assert gate.observe(force_sample(2, target, target, target))
    assert not force_at_target(force_sample(3, target * 1.06, target * 1.06, target))


def test_timeout_uses_current_reference_travel():
    assert grip_timeout_s(84, 0, 10) == pytest.approx(84 / 22.5 + 1)
    assert grip_timeout_s(40, 20, 10) == 2
    assert grip_timeout_s(84, 0, 50) == 2


def test_metrics_reject_delayed_lift_and_fixed_wait(config):
    rows = successful_observations()
    rows.insert(2, dict(rows[1]))
    for tick, row in enumerate(rows, start=1):
        row["time_s"] = tick / 50
    result = summarize(rows, config)
    assert not result["timing_passed"]
    assert not result["checks"]["lift_next_control_tick"]
    assert not result["checks"]["no_fixed_grip_wait"]
    assert result["transport_passed"]


def test_metrics_use_both_confirmation_frames_for_slip_baseline(config):
    rows = successful_observations()
    rows[0]["object_in_pad_z_mm"] = 2
    rows[1]["object_in_pad_z_mm"] = 4
    result = summarize(rows, config)
    assert result["carry_max_slip_mm"] == 3
    assert result["grip_force_confirmation_time_s"] == 0.04
    assert result["lift_start_time_s"] == 0.06
    assert result["force_to_lift_delay_s"] == pytest.approx(0.02)


def test_metrics_reject_lift_without_force_confirmation(config):
    rows = successful_observations()
    rows[1]["left_normal_n"] = 0
    result = summarize(rows, config)
    assert not result["timing_passed"]
    assert not result["checks"]["unconfirmed_grip_prevents_lift"]
    assert result["grip_confirmation_samples"] == []


def release_sample(tick, gap=84, left=0, right=0):
    return {"time_s": tick / 50, "gap_mm": gap, "left_normal_n": left, "right_normal_n": right}


def test_release_confirmation_requires_two_frames():
    gate = ReleaseConfirmer()
    assert not gate.observe(release_sample(1))
    assert gate.consecutive_frames == 1
    assert gate.observe(release_sample(2))
    assert gate.confirmed_time_s == 0.04


@pytest.mark.parametrize(
    "gap,left,right,expected",
    [
        (83, 0, 0, True),
        (85, 0, 0, True),
        (82.99, 0, 0, False),
        (85.01, 0, 0, False),
        (84, 0.2, 0.2, True),
        (84, 0.21, 0, False),
        (84, 0, 0.21, False),
        (30, 0, 0, False),
        (84, -1, 0, False),
        (float("nan"), 0, 0, False),
        (84, float("nan"), 0, False),
        (84, 0, float("inf"), False),
    ],
)
def test_release_requires_opening_and_both_contacts_clear(gap, left, right, expected):
    assert release_at_target(release_sample(1, gap, left, right)) is expected


@pytest.mark.parametrize("gap,left,right", [(82, 0, 0), (84, 0.3, 0), (84, 0, 0.3)])
def test_single_open_frame_and_interruption_do_not_confirm_release(gap, left, right):
    gate = ReleaseConfirmer()
    assert not gate.observe(release_sample(1))
    assert not gate.observe(release_sample(2, gap, left, right))
    assert gate.consecutive_frames == 0
    assert not gate.observe(release_sample(3))
    assert gate.observe(release_sample(4))
    assert gate.confirmed_time_s == 0.08


def test_release_missing_sample_restarts_count():
    gate = ReleaseConfirmer()
    assert not gate.observe(release_sample(1))
    assert not gate.observe(release_sample(3))
    assert gate.observe(release_sample(4))


def test_release_timeout_allows_position_reference_to_finish_feed():
    assert release_timeout_s(0, 10) == pytest.approx(84 / 22.5 + 1)
    assert release_timeout_s(30, 10) == pytest.approx(54 / 22.5 + 1)
    assert release_timeout_s(0, 50) == 2


def test_metrics_reject_extra_release_wait(config):
    rows = successful_observations()
    index = next(i for i, row in enumerate(rows) if row["phase"] == "retreat")
    rows.insert(index, dict(rows[index - 1]))
    for tick, row in enumerate(rows, start=1):
        row["time_s"] = tick / 50
    result = summarize(rows, config)
    assert not result["timing_passed"]
    assert not result["checks"]["retreat_next_control_tick"]
    assert not result["checks"]["no_fixed_release_wait"]
    assert result["transport_passed"]


@pytest.mark.parametrize("key,value", [("gap_mm", 82), ("left_normal_n", 0.3), ("right_normal_n", 0.3)])
def test_metrics_reject_retreat_without_release_confirmation(config, key, value):
    rows = successful_observations()
    for row in rows:
        if row["phase"] == "release":
            row[key] = value
            row["release_confirmed"] = True
    result = summarize(rows, config)
    assert not result["passed"]
    assert not result["checks"]["release_confirmed"]
    assert not result["checks"]["unconfirmed_release_prevents_retreat"]
    assert result["release_confirmation_samples"] == []


@pytest.mark.parametrize("fault", [None, "grip", "release"])
def test_confirmation_controls_next_tick_and_timeout_saves_failure(fault, monkeypatch, tmp_path):
    import json

    torch = pytest.importorskip("torch")
    import ufactory.trajectory.g2_replay as replay
    from ufactory.trajectory.g2_replay import replay_g2

    state = SimpleNamespace(command=84, phase_ticks={})
    position = torch.zeros(1, 3)
    robot = SimpleNamespace(
        get_dofs_position=lambda idx: torch.zeros(1, len(idx)), control_dofs_position=lambda *_: None
    )
    obj = SimpleNamespace(get_pos=lambda: position)
    adapter = SimpleNamespace(
        controller=SimpleNamespace(reference_gap_mm=torch.tensor([84.0], dtype=torch.float64)),
        reset=lambda *_: None,
        gap_mm=lambda: 84,
        apply=lambda *_: None,
        command=lambda p, *_: setattr(state, "command", p),
    )
    ctx = SimpleNamespace(
        robot=robot,
        scene=SimpleNamespace(step=lambda: None),
        obj=obj,
        ik_link=SimpleNamespace(get_pos=lambda: position),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
        home_pos_base=(0, 0, 0),
        obj_pos_base=(0, 0, 0),
        place_pos_base=(0, 0, 0),
        obj_size=(0.03, 0.03, 0.03),
        base_to_world=lambda p: p,
        g2_settings=G2SimulationConfig(),
        g2_controller=adapter,
    )

    def record(ctx, adapter, output, phase, time_s, previous, q_arm, dt):
        state.phase_ticks[phase] = state.phase_ticks.get(phase, 0) + 1
        closed = state.command == 0
        gap = 30 if closed else 84
        force = 10 if closed else 0
        if fault == "grip":
            force = 0
        if fault == "release" and phase == "release":
            gap, force = 30, 10
        row = dict(
            time_s=time_s,
            phase=phase,
            gap_mm=gap,
            left_normal_n=force,
            right_normal_n=force,
            expected_static_force_n=10,
            sensor_force_n=force,
            drive_torque_nm=1,
            torque_limit_nm=2,
            motor_torque_estimate_nm=0.1,
            object_speed_mm_s=0,
            home_error_mm=0,
        )
        for prefix in ("object_base", "object_in_pad", "object_in_tool"):
            row.update({f"{prefix}_{axis}_mm": 0 for axis in "xyz"})
        return row

    monkeypatch.setattr(replay, "_record", record)
    monkeypatch.setattr("ufactory.trajectory.sim_executor.assert_finite_replay_state", lambda *_a, **_kw: None)
    segments = [
        Segment("gripper", 2, 0, 0, label="grip", gap_start=0.084, gap_end=0),
        Segment("movej", 0.02, 1, 1, label="lift", q_start=np.zeros(1), q_end=np.zeros(1)),
        Segment("gripper", 2, 0, 0, label="release", gap_start=0, gap_end=0.084),
        Segment("movej", 0.02, 1, 1, label="retreat", q_start=np.zeros(1), q_end=np.zeros(1)),
    ]
    path = tmp_path / "result.json"
    report = replay_g2(
        Program(rate=50, segments=segments),
        ctx,
        final_metric_settle_s=0,
        csv_path=path.with_suffix(".csv"),
        sim_report_path=path,
    )
    saved = json.loads(path.read_text())
    if fault:
        assert not report.completed and report.timeout_phase == fault
        assert report.records[-1]["phase"] == fault
        assert state.phase_ticks[fault] == 100
        assert "retreat" not in state.phase_ticks
        if fault == "grip":
            assert "lift" not in state.phase_ticks
        assert not saved["completed"]
    else:
        assert report.completed
        assert state.phase_ticks["grip"] == state.phase_ticks["release"] == 2
        assert report.confirmations["grip"]["next_action_delay_s"] == 0.02
        assert report.confirmations["release"]["next_action_delay_s"] == 0.02
    assert path.with_suffix(".csv").read_text().count("\n") == len(report.records) + 1


def test_non_integer_100hz_250hz_alternating_intervals_confirm_and_reject_gaps(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    import ufactory.trajectory.g2_replay as replay
    from ufactory.trajectory.g2_replay import replay_g2

    for valid_dt in (0.008, 0.010, 0.012):
        assert is_adjacent_control_tick(valid_dt, 100.0, sim_rate_hz=250.0) is True
    for invalid_dt in (0.0, -0.01, 0.004, 0.016, 0.020, 0.024):
        assert is_adjacent_control_tick(invalid_dt, 100.0, sim_rate_hz=250.0) is False
    assert is_adjacent_control_tick(0.020, 50.0, sim_rate_hz=250.0) is True
    assert is_adjacent_control_tick(0.016, 50.0, sim_rate_hz=250.0) is False
    assert is_adjacent_control_tick(0.024, 50.0, sim_rate_hz=250.0) is False
    assert is_adjacent_control_tick(0.008, 100.0, sim_rate_hz=None) is False

    fgate = GripForceConfirmer(100.0, sim_rate_hz=250.0)
    assert not fgate.observe(
        {"time_s": 0.008, "left_normal_n": 35.0, "right_normal_n": 35.0, "expected_static_force_n": 35.0}
    )
    assert fgate.observe(
        {"time_s": 0.020, "left_normal_n": 35.0, "right_normal_n": 35.0, "expected_static_force_n": 35.0}
    )
    assert fgate.confirmed_time_s == pytest.approx(0.020)

    fgate_gap = GripForceConfirmer(100.0, sim_rate_hz=250.0)
    assert not fgate_gap.observe(
        {"time_s": 0.008, "left_normal_n": 35.0, "right_normal_n": 35.0, "expected_static_force_n": 35.0}
    )
    assert not fgate_gap.observe(
        {"time_s": 0.028, "left_normal_n": 35.0, "right_normal_n": 35.0, "expected_static_force_n": 35.0}
    )
    assert fgate_gap.consecutive_frames == 1
    assert fgate_gap.observe(
        {"time_s": 0.040, "left_normal_n": 35.0, "right_normal_n": 35.0, "expected_static_force_n": 35.0}
    )

    rgate = ReleaseConfirmer(100.0, sim_rate_hz=250.0, open_position_mm=84.0)
    assert not rgate.observe({"time_s": 0.040, "gap_mm": 84.0, "left_normal_n": 0.0, "right_normal_n": 0.0})
    assert rgate.observe({"time_s": 0.048, "gap_mm": 84.0, "left_normal_n": 0.0, "right_normal_n": 0.0})
    assert rgate.confirmed_time_s == pytest.approx(0.048)

    state = SimpleNamespace(command=84.0, phase_ticks={})
    position = torch.zeros(1, 3)
    robot = SimpleNamespace(
        get_dofs_position=lambda idx: torch.zeros(1, len(idx)),
        control_dofs_position=lambda *_: None,
    )
    adapter = SimpleNamespace(
        open_gap_mm=84.0,
        controller=SimpleNamespace(reference_gap_mm=torch.tensor([84.0], dtype=torch.float64)),
        reset=lambda *_: None,
        gap_mm=lambda: 84.0 if state.command > 40 else 30.0,
        apply=lambda *_: None,
        command=lambda p, *_: setattr(state, "command", p),
    )
    ctx = SimpleNamespace(
        robot=robot,
        scene=SimpleNamespace(step=lambda: None),
        obj=SimpleNamespace(get_pos=lambda: position),
        ik_link=SimpleNamespace(get_pos=lambda: position),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
        home_pos_base=(0.0, 0.0, 0.0),
        obj_pos_base=(0.0, 0.0, 0.0),
        place_pos_base=(0.0, 0.0, 0.0),
        obj_size=(0.03, 0.03, 0.03),
        base_to_world=lambda p: p,
        g2_settings=G2SimulationConfig(),
        g2_controller=adapter,
        sim_rate_hz=250.0,
    )

    def _record(_ctx, _adapter, _output, phase, time_s, _prev_gap, _q_arm, _dt):
        state.phase_ticks[phase] = state.phase_ticks.get(phase, 0) + 1
        closed = state.command == 0
        gap = 30.0 if closed else 84.0
        force = 10.0 if (phase in {"grip", "lift", "transit"} and closed) else 0.0
        z_mm = 115.0 if phase in {"lift", "transit"} else 15.0
        return {
            "time_s": time_s,
            "phase": phase,
            "gap_mm": gap,
            "left_normal_n": force,
            "right_normal_n": force,
            "expected_static_force_n": 10.0,
            "sensor_force_n": force,
            "drive_torque_nm": 1.0,
            "torque_limit_nm": 2.0,
            "motor_torque_estimate_nm": 0.1,
            "object_speed_mm_s": 0.0,
            "home_error_mm": 0.0,
            "object_base_x_mm": 0.0,
            "object_base_y_mm": 0.0,
            "object_base_z_mm": z_mm,
            "object_in_pad_x_mm": 0.0,
            "object_in_pad_y_mm": 0.0,
            "object_in_pad_z_mm": 0.0,
            "object_in_tool_x_mm": 0.0,
            "object_in_tool_y_mm": 0.0,
            "object_in_tool_z_mm": 0.0,
        }

    monkeypatch.setattr(replay, "_record", _record)
    monkeypatch.setattr("ufactory.trajectory.sim_executor.assert_finite_replay_state", lambda *_a, **_kw: None)
    segments = [
        Segment("gripper", 0.24, 0.0, 0.0, label="grip", gap_start=0.084, gap_end=0.0),
        Segment("movej", 0.01, 1.0, 1.0, label="lift", q_start=np.zeros(1), q_end=np.zeros(1)),
        Segment("movej", 0.01, 1.0, 1.0, label="transit", q_start=np.zeros(1), q_end=np.zeros(1)),
        Segment("gripper", 0.24, 0.0, 0.0, label="release", gap_start=0.0, gap_end=0.084),
        Segment("movej", 0.01, 1.0, 1.0, label="retreat", q_start=np.zeros(1), q_end=np.zeros(1)),
        Segment("movej", 0.01, 1.0, 1.0, label="return-home", q_start=np.zeros(1), q_end=np.zeros(1)),
    ]
    report = replay_g2(
        Program(rate=100, segments=segments),
        ctx,
        final_metric_settle_s=0.0,
        csv_path=tmp_path / "g2_100hz_confirm.csv",
        sim_report_path=tmp_path / "g2_100hz_confirm.json",
    )
    assert report.completed is True, report.failure_reason
    assert report.timeout_phase is None
    assert state.phase_ticks["grip"] == 2
    assert state.phase_ticks["release"] == 2
    assert report.confirmations["grip"]["confirmed_time_s"] == pytest.approx(0.020)
    assert report.confirmations["grip"]["next_action_delay_s"] == pytest.approx(0.008)
    assert report.confirmations["release"]["next_action_delay_s"] in {0.008, 0.012}
    assert report.acceptance["timing_passed"] is True
    assert report.acceptance["timing_checks"]["grip_force_confirmed"] is True
    assert report.acceptance["timing_checks"]["lift_next_control_tick"] is True
    assert report.acceptance["timing_checks"]["release_confirmed"] is True
    assert report.acceptance["timing_checks"]["retreat_next_control_tick"] is True
    assert report.timing_passed is True


@pytest.mark.parametrize(("variant", "open_mm"), [("robotiq_2f_85", 85.0), ("robotiq_2f_140", 140.0)])
def test_prepare_robotiq_program_and_deadlines(variant: str, open_mm: float) -> None:
    program = Program(
        rate=50.0,
        segments=[
            Segment("gripper", 1.0, 0.0, 0.0, gap_start=open_mm / 1000.0, gap_end=0.022, label="grip"),
            Segment("gripper", 0.5, 0.0, 0.0, gap_start=0.022, gap_end=0.022, label="grip-settle"),
            Segment("gripper", 0.2, 0.0, 0.0, gap_start=0.022, gap_end=0.029, label="pre-release-relax"),
            Segment("gripper", 0.5, 0.0, 0.0, gap_start=0.022, gap_end=0.022, label="pre-release-settle"),
            Segment("gripper", 1.0, 0.0, 0.0, gap_start=0.022, gap_end=open_mm / 1000.0, label="release"),
        ],
    )
    settings = RobotiqSimulationConfig(position_mm=18.0, speed_percent=40.0, force_percent=60.0)
    prepared = prepare_robotiq_program(program, settings, variant)
    labels = [s.label for s in prepared.segments]
    assert labels == ["grip", "pre-release-settle", "release"]
    assert prepared.segments[0].gap_start == pytest.approx(open_mm / 1000.0)
    assert prepared.segments[0].gap_end == pytest.approx(0.018)
    assert prepared.segments[0].duration == pytest.approx(robotiq_grip_timeout_s(variant, open_mm, 18.0, 40.0))
    assert prepared.segments[2].duration == pytest.approx(robotiq_release_timeout_s(variant, 18.0, 40.0))

    with pytest.raises(ValueError, match="speed_percent > 0"):
        prepare_robotiq_program(program, replace(settings, speed_percent=0.0), variant)


@pytest.mark.parametrize(("variant", "open_mm"), [("robotiq_2f_85", 85.0), ("robotiq_2f_140", 140.0)])
def test_release_gate_and_summarize_accepts_variant_open_gap(variant: str, open_mm: float) -> None:
    del variant
    gate = ReleaseConfirmer(50.0, open_position_mm=open_mm)
    assert not gate.observe({"time_s": 0.02, "gap_mm": open_mm - 0.3, "left_normal_n": 0.0, "right_normal_n": 0.0})
    assert gate.observe({"time_s": 0.04, "gap_mm": open_mm, "left_normal_n": 0.0, "right_normal_n": 0.0})

    force_gate = GripForceConfirmer(50.0)
    assert not force_gate.observe(
        {"time_s": 0.02, "left_normal_n": 100.0, "right_normal_n": 100.0, "expected_static_force_n": 100.0}
    )
    assert force_gate.observe(
        {"time_s": 0.04, "left_normal_n": 100.0, "right_normal_n": 100.0, "expected_static_force_n": 100.0}
    )

    def _row(t: float, phase: str, *, gap: float, left: float, right: float, z: float, obj_xy: tuple[float, float]):
        return {
            "time_s": t,
            "phase": phase,
            "gap_mm": gap,
            "left_normal_n": left,
            "right_normal_n": right,
            "expected_static_force_n": 100.0,
            "drive_torque_nm": 2.0,
            "torque_limit_nm": 5.0,
            "motor_torque_estimate_nm": 0.4,
            "sensor_force_n": (left + right) / 2.0,
            "object_base_x_mm": obj_xy[0],
            "object_base_y_mm": obj_xy[1],
            "object_base_z_mm": z,
            "object_in_pad_x_mm": 0.0,
            "object_in_pad_y_mm": 0.0,
            "object_in_pad_z_mm": 0.0,
            "object_in_tool_x_mm": 0.0,
            "object_in_tool_y_mm": 0.0,
            "object_in_tool_z_mm": 150.0,
            "object_speed_mm_s": 0.0,
            "home_error_mm": 0.5,
        }

    rows = [
        _row(0.02, "grip", gap=30.0, left=100.0, right=100.0, z=15.0, obj_xy=(300.0, 0.0)),
        _row(0.04, "grip", gap=30.0, left=100.0, right=100.0, z=15.0, obj_xy=(300.0, 0.0)),
        _row(0.06, "lift", gap=30.0, left=100.0, right=100.0, z=80.0, obj_xy=(300.0, 0.0)),
        _row(0.08, "transit", gap=30.0, left=100.0, right=100.0, z=80.0, obj_xy=(300.0, 300.0)),
        _row(0.10, "release", gap=open_mm, left=0.0, right=0.0, z=15.0, obj_xy=(300.0, 300.0)),
        _row(0.12, "release", gap=open_mm, left=0.0, right=0.0, z=15.0, obj_xy=(300.0, 300.0)),
        _row(0.14, "retreat", gap=open_mm, left=0.0, right=0.0, z=15.0, obj_xy=(300.0, 300.0)),
        *[
            _row(0.16 + 0.02 * i, "return-home", gap=open_mm, left=0.0, right=0.0, z=15.0, obj_xy=(300.0, 300.0))
            for i in range(10)
        ],
    ]
    cfg = SimpleNamespace(
        motion=SimpleNamespace(rate_hz=50.0),
        task=SimpleNamespace(
            parameters={
                "fixed_object_position_m": (0.3, 0.0, 0.015),
                "fixed_target_position_m": (0.3, 0.3, 0.015),
                "object_size_m": (0.03, 0.03, 0.03),
            }
        ),
    )
    summary = summarize(rows, cfg, open_position_mm=open_mm)
    assert summary["passed"] is True, summary["failed_checks"]
    assert summary["timing_passed"] is True
    assert summary["transport_passed"] is True

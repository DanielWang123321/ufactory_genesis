"""Regressions for Bio Gripper G2 pick-and-place deferred startup, rounded transport, and level return."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.trajectory import bio_g2_replay as pick_place


@pytest.fixture
def transport_phases():
    return tuple(p for p in pick_place.default_phases() if p.name in pick_place.TRANSPORT_PHASE_NAMES)


@pytest.fixture
def ik_sim():
    sim = object.__new__(pick_place.XArm6BioG2PickPlaceSimulation)
    sim.frames = pick_place.BioG2TaskFrames.load()
    sim.robot_params = sim.frames.robot_params
    sim.arm_joint_names = sim.robot_params.arm.joint_names
    sim.flange_link = object()
    sim.measured_pose = lambda: {"flange_position_error_mm": 0, "flange_rotation_error_rad": 0}
    sim.arm_dof_idx = list(range(6))
    sim.arm_limits = pick_place.arm_joint_limits()
    sim.executor = "servo_j"
    sim.transport_speed_mm_s = pick_place.DEFAULT_TRANSPORT_SPEED_MM_S

    def solve(grasp_xyz, seed_q=None, grasp_quat=None):
        xyz = np.asarray(grasp_xyz)
        return np.r_[xyz, xyz * 0.5]

    sim.solve_arm_ik = solve
    return sim


@pytest.mark.parametrize("substeps", [2, 8])
def test_scene_is_hidden_even_for_visual_run(monkeypatch, substeps):
    gs = pytest.importorskip("genesis")

    class SceneRequested(Exception):
        pass

    def capture_scene(**kwargs):
        assert kwargs["show_viewer"] is False
        assert kwargs["sim_options"].substeps == substeps
        assert kwargs["sim_options"].dt == pytest.approx(0.004)
        assert kwargs["viewer_options"].refresh_rate == 30
        assert kwargs["viewer_options"].realtime_factor is None
        assert kwargs["rigid_options"].constraint_timeconst == pytest.approx(0.005)
        assert kwargs["rigid_options"].tolerance is None
        raise SceneRequested

    from ufactory.simulation import GenesisRuntimeManager

    monkeypatch.setattr(GenesisRuntimeManager, "is_active", classmethod(lambda cls: True))
    monkeypatch.setattr(gs, "backend", gs.cpu, raising=False)
    monkeypatch.setattr(gs, "device", SimpleNamespace(type="cpu"), raising=False)
    monkeypatch.setattr(gs, "np_float", np.float32, raising=False)
    monkeypatch.setattr(gs, "Scene", capture_scene)
    with pytest.raises(SceneRequested):
        pick_place.XArm6BioG2PickPlaceSimulation(backend="cpu", headless=False, substeps=substeps)


def test_prepare_resets_exact_home_before_opening_viewer(ik_sim):
    events = []
    compile_trajectory = ik_sim.compile_trajectory

    def compile_hidden(phases):
        events.append("compile")
        return compile_trajectory(phases)

    def reset(home, initial_gap_mm):
        events.append("reset_and_warmup")
        home_tcp = ik_sim.frames.flange_to_tcp_pose(ik_sim.frames.home_flange(pick_place.ROBOT_BASE_POS))
        np.testing.assert_array_equal(home, ik_sim.solve_arm_ik(home_tcp[:3, 3]))
        assert initial_gap_mm == 150.0

    ik_sim.compile_trajectory = compile_hidden
    ik_sim.reset = reset
    ik_sim.start_viewer = lambda: events.append("present_initial_frame")
    ticks = ik_sim.prepare(pick_place.default_phases())
    assert events == ["compile", "reset_and_warmup", "present_initial_frame"]
    assert ticks[0]["phase"] == "enter_task"
    np.testing.assert_allclose(ik_sim.joint_targets[0][0], ik_sim.home_arm_q, atol=1e-8)


def test_reset_warms_up_without_visual_updates(ik_sim):
    calls = []

    def record(name):
        return lambda *args, **kwargs: calls.append((name, args, kwargs))

    ik_sim.headless = False
    ik_sim.scene = SimpleNamespace(reset=record("scene_reset"), step=record("step"))
    ik_sim.robot = SimpleNamespace(
        geoms=[],
        set_dofs_position=record("arm_position"),
        set_dofs_velocity=record("arm_velocity"),
        control_dofs_position_velocity=record("arm_hold"),
    )
    ik_sim.reagent_kit = SimpleNamespace(
        geoms=[],
        set_pos=record("kit_position"),
        set_quat=record("kit_quat"),
        set_dofs_velocity=record("kit_velocity"),
    )
    ik_sim.controller = SimpleNamespace(reset=record("gripper_reset"), apply=record("gripper_apply"))
    ik_sim.control_arm = record("compensated_arm_hold")
    home = ik_sim.solve_arm_ik(pick_place.HOME_GRASP_POS)
    ik_sim.last_arm_q = np.full(6, 1.0)
    stale_stream = ik_sim._new_joint_stream(np.ones(6))
    stale_stream.pending_tick = {"phase": "transit"}
    stale_stream.pending_q = np.ones(6)
    ik_sim._joint_stream = stale_stream
    ik_sim.reset(home)
    assert ik_sim._joint_stream is not stale_stream
    assert ik_sim._joint_stream.pending_tick is None
    assert ik_sim._joint_stream.pending_q is None
    np.testing.assert_array_equal(ik_sim.last_arm_q, home)
    np.testing.assert_array_equal(ik_sim._joint_stream.previous_q, home)
    np.testing.assert_array_equal(next(c[1][0] for c in calls if c[0] == "arm_position"), home)
    steps = [c for c in calls if c[0] == "step"]
    assert len(steps) == 10
    assert all(c[2] == {"update_visualizer": False} for c in steps)
    assert ik_sim.time_s == 0.0


@pytest.mark.parametrize("headless", [False, True])
def test_viewer_waits_for_first_present_without_stepping(monkeypatch, headless):
    from ufactory.visualization import viewer as viewer_module

    events = []
    window = SimpleNamespace(_uf_frame_ready=False)

    def update(*, force):
        assert force
        events.append("refresh")
        if events.count("refresh") == 2:
            window._uf_frame_ready = True

    viewer = SimpleNamespace(_pyrender_viewer=window, is_alive=lambda: True, update=update)
    sim = object.__new__(pick_place.XArm6BioG2PickPlaceSimulation)
    sim.headless = headless
    sim.scene = SimpleNamespace(visualizer=SimpleNamespace(viewer=None))

    def start(scene):
        events.append("start_deferred_viewer")
        scene.visualizer.viewer = viewer

    monkeypatch.setattr(viewer_module, "start_deferred_viewer", start)
    monkeypatch.setattr(pick_place.time, "sleep", lambda _: None)
    sim.start_viewer()
    assert events == ([] if headless else ["start_deferred_viewer", "refresh", "refresh"])
    assert window._uf_frame_ready is (not headless)


@pytest.mark.parametrize("closed", [False, True])
def test_viewer_fails_if_initial_frame_cannot_be_presented(monkeypatch, closed):
    from ufactory.visualization import viewer as viewer_module

    sim = object.__new__(pick_place.XArm6BioG2PickPlaceSimulation)
    sim.headless = False
    viewer = SimpleNamespace(_pyrender_viewer=SimpleNamespace(), is_alive=lambda: not closed)
    sim.scene = SimpleNamespace(visualizer=SimpleNamespace(viewer=viewer))
    monkeypatch.setattr(viewer_module, "start_deferred_viewer", lambda _: None)
    times = iter((0.0, 31.0))
    monkeypatch.setattr(pick_place.time, "monotonic", lambda: next(times))
    with pytest.raises(RuntimeError, match="Viewer closed" if closed else "Timed out"):
        sim.start_viewer()


def test_transport_bezier_joins_are_c2_and_trimmed_by_20mm(transport_phases):
    segments = pick_place.transport_path_segments(transport_phases)
    assert len(segments) == 5
    for idx in (1, 3):
        controls = segments[idx]
        corner = np.asarray(transport_phases[idx // 2].end_grasp_xyz)
        assert np.linalg.norm(controls[0] - corner) == pytest.approx(0.020)
        assert np.linalg.norm(controls[-1] - corner) == pytest.approx(0.020)
        np.testing.assert_array_equal(segments[idx - 1][-1], controls[0])
        np.testing.assert_array_equal(segments[idx + 1][0], controls[-1])
        incoming = segments[idx - 1][-1] - segments[idx - 1][0]
        outgoing = segments[idx + 1][-1] - segments[idx + 1][0]
        start_velocity = 5 * (controls[1] - controls[0])
        end_velocity = 5 * (controls[-1] - controls[-2])
        for tangent, line in ((start_velocity, incoming), (end_velocity, outgoing)):
            assert np.linalg.norm(tangent) > 0
            np.testing.assert_allclose(tangent / np.linalg.norm(tangent), line / np.linalg.norm(line), atol=1e-12)
        np.testing.assert_allclose(20 * (controls[2] - 2 * controls[1] + controls[0]), 0, atol=1e-12)
        np.testing.assert_allclose(20 * (controls[-1] - 2 * controls[-2] + controls[-3]), 0, atol=1e-12)
        curve = pick_place.bezier_positions(controls, np.linspace(0, 1, 1001))
        bounds = np.array([controls[0], corner, controls[-1]])
        assert np.all(curve >= bounds.min(axis=0) - 1e-12)
        assert np.all(curve <= bounds.max(axis=0) + 1e-12)


def test_transport_arc_length_and_vertical_approach(transport_phases):
    xyz = pick_place.sample_transport_path(transport_phases, np.linspace(0, 1, 4001))
    np.testing.assert_array_equal(xyz[0], transport_phases[0].start_grasp_xyz)
    np.testing.assert_array_equal(xyz[-1], transport_phases[-1].end_grasp_xyz)
    step_lengths = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    assert step_lengths.max() / step_lengths.min() < 1.001
    blend_entry_z = transport_phases[0].end_grasp_xyz[2] - 0.020
    near_pick = xyz[(xyz[:, 2] < blend_entry_z - 1e-8) & (xyz[:, 1] < 0)]
    near_place = xyz[(xyz[:, 2] < blend_entry_z - 1e-8) & (xyz[:, 1] > 0)]
    assert len(near_pick) > 100 and len(near_place) > 100
    np.testing.assert_allclose(near_pick[:, :2], np.tile(pick_place.PICK_XY, (len(near_pick), 1)), atol=1e-12)
    np.testing.assert_allclose(near_place[:, :2], np.tile(pick_place.PLACE_XY, (len(near_place), 1)), atol=1e-12)
    assert xyz[:, 2].max() == pytest.approx(0.523)


def test_transport_duration_and_nonzero_phase_boundary_velocities(ik_sim):
    ticks = ik_sim.compile_trajectory(pick_place.default_phases())
    transport = [t for t in ticks if t["phase"] in pick_place.TRANSPORT_PHASE_NAMES]
    phases = tuple(p for p in pick_place.default_phases() if p.name in pick_place.TRANSPORT_PHASE_NAMES)
    timing = pick_place.transport_timing(phases, 250)
    assert len(transport) * pick_place.DT == pytest.approx(timing["duration_s"])
    assert len(transport) * pick_place.DT == pytest.approx(sum(p.duration_s for p in phases))
    velocities = [ik_sim.joint_targets[t["target_index"]][1] for t in transport]
    np.testing.assert_array_equal(velocities[0], 0)
    np.testing.assert_array_equal(velocities[-1], 0)
    for idx in (i for i in range(1, len(transport)) if transport[i]["phase"] != transport[i - 1]["phase"]):
        assert transport[idx]["phase_step"] == 0
        before, after = velocities[idx - 1], velocities[idx]
        assert np.linalg.norm(before) > 0.05
        assert np.linalg.norm(after) > 0.05
        assert np.dot(before, after) > 0
        assert transport[idx - 1]["target_speed_mm_s"] == pytest.approx(250)
        assert transport[idx]["target_speed_mm_s"] == pytest.approx(250)


def test_retreat_reaches_548mm_before_level_return(ik_sim):
    phases = {p.name: p for p in pick_place.default_phases()}
    retreat, home = phases["retreat_up"], phases["return_home"]
    assert retreat.start_grasp_xyz[:2] == retreat.end_grasp_xyz[:2] == pick_place.PLACE_XY
    assert retreat.end_grasp_xyz == home.start_grasp_xyz
    assert home.start_grasp_xyz[2] == home.end_grasp_xyz[2] == pytest.approx(0.548)
    ticks = ik_sim.compile_trajectory(pick_place.default_phases())
    for phase_name in ("retreat_up", "return_home"):
        speeds = np.array([t["target_speed_mm_s"] for t in ticks if t["phase"] == phase_name])
        assert speeds.max() == pytest.approx(250.0)
    return_xyz = np.array([t["target_grasp_xyz"] for t in ticks if t["phase"] == "return_home"])
    np.testing.assert_allclose(return_xyz[:, 2], 0.548, atol=1e-12)
    np.testing.assert_allclose(return_xyz[-1], pick_place.HOME_GRASP_POS, atol=1e-12)


@pytest.fixture
def run_rows():
    rows = []
    for phase in pick_place.default_phases():
        for idx in range(3 if phase.name == "grasp_align" else 2):
            kit_z = pick_place.REAGENT_KIT_REST_Z * 1000
            grasp_z = phase.end_grasp_xyz[2] * 1000
            if phase.name in pick_place.TRANSPORT_PHASE_NAMES:
                kit_z = grasp_z = {
                    "lift": (470, 510),
                    "transit": (523, 503),
                    "place_descend": (480, 438.5),
                }[phase.name][idx]
            opened = phase.name in ("release", "retreat_up", "return_home", "home_settle")
            rows.append(
                {
                    "phase": phase.name,
                    "kit_x_mm": pick_place.PLACE_XY[0] * 1000,
                    "kit_y_mm": pick_place.PLACE_XY[1] * 1000,
                    "kit_z_mm": kit_z,
                    "grasp_x_mm": phase.end_grasp_xyz[0] * 1000,
                    "grasp_y_mm": phase.end_grasp_xyz[1] * 1000,
                    "grasp_z_mm": grasp_z,
                    "gap_mm": (114.0 if idx == 0 else 150.0) if opened else 110.0,
                    "left_normal_n": 0.0 if opened else pick_place.finger_force_n(50),
                    "right_normal_n": 0.0 if opened else pick_place.finger_force_n(50),
                    "nest_finger_contacts": 0,
                    "position_resets": 1,
                    "left_gap_mm": 32.26,
                    "right_gap_mm": 32.26,
                    "gap_difference_mm": 0.0,
                    "ee_error_mm": 0.0,
                    "flange_error_mm": 0.0,
                    "flange_rotation_error_rad": 0.0,
                    "robot_table_contacts": 0,
                    "robot_nest_contacts": 0,
                    "relative_x_mm": 0.0,
                    "relative_y_mm": 0.0,
                    "relative_z_mm": 0.0,
                }
            )
    return rows


def test_slip_ignores_normal_vertical_path_motion(run_rows):
    evaluation = pick_place.evaluate_run(run_rows, force_percent=50)
    assert evaluation["passed"]
    assert evaluation["metrics"]["transport_vertical_slip_mm"] == pytest.approx(0)


def test_home_guard_keeps_minimum_hold_and_requires_consecutive_finite_pose_samples():
    guard = pick_place.HomePoseGuard()
    good = {"flange_error_mm": 0.4, "flange_rotation_error_rad": 0.0008}
    for _ in range(14):
        guard.update(good)
    assert not guard.ready
    guard.update(good)
    assert guard.ready
    for bad in (0.5001, float("nan")):
        guard.update(good | {"flange_error_mm": bad})
        assert not guard.ready
        for _ in range(2):
            guard.update(good)
            assert not guard.ready
        guard.update(good)
        assert guard.ready


def test_home_guard_timeout_records_pose_error():
    guard = pick_place.HomePoseGuard()
    for _ in range(round(pick_place.HOME_SETTLE_TIMEOUT_S / pick_place.DT)):
        guard.update({"flange_error_mm": 0.8, "flange_rotation_error_rad": 0.002})
    with pytest.raises(pick_place.HomePoseError, match="timeout after 2.00s.*position=0.800000mm"):
        guard.require_ready()


def test_return_acceptance_uses_flange_instead_of_task_tcp(run_rows):
    run_rows[-1]["grasp_x_mm"] = 999.0
    assert pick_place.evaluate_run(run_rows, 50)["passed"]
    run_rows[-1]["flange_error_mm"] = 0.5001
    result = pick_place.evaluate_run(run_rows, 50)
    assert not result["checks"]["return_flange_position_le_0_5mm"]
    run_rows[-1]["flange_error_mm"] = 0
    run_rows[-1]["flange_rotation_error_rad"] = 0.001001
    assert not pick_place.evaluate_run(run_rows, 50)["checks"]["return_flange_rotation_le_1e_3rad"]


@pytest.mark.parametrize("phase", pick_place.TRANSPORT_PHASE_NAMES)
def test_slip_detects_kit_moving_relative_to_grasp_center(run_rows, phase):
    next(row for row in run_rows if row["phase"] == phase)["kit_z_mm"] -= 3.1
    evaluation = pick_place.evaluate_run(run_rows, force_percent=50)
    assert not evaluation["checks"]["transit_vertical_slip_le_3mm"]
    assert evaluation["metrics"]["transport_vertical_slip_mm"] == pytest.approx(3.1)


@pytest.mark.parametrize("speed", [50, 166, 250, 500, 2000])
def test_transport_speed_limit_plateau_and_recomputed_duration(transport_phases, speed):
    timing = pick_place.transport_timing(transport_phases, speed)
    distances = timing["progress"] * timing["length_m"]
    average_speed = np.diff(np.r_[0.0, distances]) / pick_place.DT * 1000
    assert average_speed.max() <= speed + 1e-8
    assert timing["speeds_m_s"].max() * 1000 <= speed + 1e-8
    assert timing["speeds_m_s"][-1] == pytest.approx(0, abs=1e-12)
    assert np.all(np.diff(distances) >= 0)
    assert timing["progress"][-1] == pytest.approx(1)
    if speed <= 500:
        plateau = average_speed[np.isclose(average_speed, speed, atol=1e-8)]
        assert len(plateau) * pick_place.DT > 0.1
        assert 0.40 <= timing["ramp_s"] < 0.421
    phases = pick_place.default_phases(speed)
    assert sum(p.duration_s for p in phases if p.name in pick_place.TRANSPORT_PHASE_NAMES) == pytest.approx(
        timing["duration_s"]
    )


def alignment_row(left=32.26, right=32.26, ee=0.1):
    return {"phase": "grasp_align", "left_gap_mm": left, "right_gap_mm": right, "ee_error_mm": ee}


def test_alignment_requires_three_consecutive_samples():
    guard = pick_place.AlignmentGuard()
    for row in (alignment_row(), alignment_row(), alignment_row(right=31.0), alignment_row(), alignment_row()):
        guard.update(row)
        assert not guard.ready
    guard.update(alignment_row())
    assert guard.ready


@pytest.mark.parametrize(
    "row",
    [
        alignment_row(right=31.0),
        alignment_row(ee=0.501),
        alignment_row(left=-0.1, right=-0.1),
        alignment_row(ee=float("nan")),
    ],
)
def test_alignment_timeout_prevents_any_close_command(row):
    calls = []

    def step(tick, **kwargs):
        calls.append(tick)
        return row

    sim = SimpleNamespace(headless=True, step=step)
    ticks = [{"phase": "grasp_align"}] * 20 + [{"phase": "grip", "gripper_target_mm": 71}]
    with pytest.raises(pick_place.AlignmentError, match="timeout after 0.40s"):
        list(pick_place.execute_trajectory(sim, ticks, 166, 50))
    assert len(calls) == 20
    assert all(t["phase"] == "grasp_align" for t in calls)


def test_alignment_closes_as_soon_as_three_samples_pass():
    calls = []

    def step(tick, **kwargs):
        calls.append(tick)
        return alignment_row() | {"phase": tick["phase"]}

    sim = SimpleNamespace(headless=True, step=step)
    ticks = [{"phase": "grasp_align"}] * 20 + [{"phase": "grip", "gripper_target_mm": 71}]
    rows = list(pick_place.execute_trajectory(sim, ticks, 166, 50))
    assert len(rows) == 4
    assert calls[-1]["gripper_target_mm"] == 71


def test_grip_force_guard_advances_to_lift_after_sustained_hold():
    calls = []

    def step(tick, **kwargs):
        calls.append(tick)
        return alignment_row() | {
            "phase": tick["phase"],
            "left_normal_n": 11.8,
            "right_normal_n": 11.9,
            "gap_speed_mm_s": 0.0,
        }

    sim = SimpleNamespace(headless=True, step=step)
    ticks = (
        [{"phase": "grasp_align"}] * 20
        + [{"phase": "grip", "gripper_target_mm": 71}]
        + [{"phase": "grip", "gripper_target_mm": None}] * 79
        + [{"phase": "lift", "gripper_target_mm": None}] * 2
    )
    rows = list(pick_place.execute_trajectory(sim, ticks, 200, 50))
    grip_rows = [r for r in rows if r["phase"] == "grip"]
    lift_rows = [r for r in rows if r["phase"] == "lift"]
    assert len(grip_rows) == pick_place.GRIP_HOLD_STEPS
    assert len(lift_rows) == 2


def test_grip_timeout_prevents_lift_when_contact_force_is_insufficient():
    def step(tick, **kwargs):
        return alignment_row() | {
            "phase": tick["phase"],
            "left_normal_n": 2.0,
            "right_normal_n": 2.0,
            "gap_speed_mm_s": 0.0,
        }

    sim = SimpleNamespace(headless=True, step=step)
    ticks = (
        [{"phase": "grasp_align"}] * 3
        + [{"phase": "grip", "gripper_target_mm": 71}] * 10
        + [{"phase": "lift", "gripper_target_mm": None}]
    )
    with pytest.raises(pick_place.GripTimeoutError, match="grip timeout"):
        list(pick_place.execute_trajectory(sim, ticks, 200, 50))


def test_closing_push_and_3d_relative_motion_are_measured(run_rows):
    row = next(r for r in run_rows if r["phase"] == "grip")
    row["kit_x_mm"] += 0.31
    row = next(r for r in run_rows if r["phase"] == "transit")
    row["relative_x_mm"] = 1.2
    row["relative_y_mm"] = 1.6
    result = pick_place.evaluate_run(run_rows, 50)
    assert not result["checks"]["closing_horizontal_push_le_0_30mm"]
    assert result["metrics"]["transport_relative_displacement_3d_mm"] == pytest.approx(2)


def test_steady_transport_force_excludes_supported_grip_and_rounded_corners(run_rows):
    transit = next(r for r in run_rows if r["phase"] == "transit")
    run_rows.remove(transit)
    for idx in range(10):
        run_rows.insert(
            -1,
            transit
            | {
                "left_normal_n": 12.1 if idx < 5 else 20,
                "right_normal_n": 11.7 if idx < 5 else 4,
                "target_tcp_velocity_z_mm_s": 0 if idx < 5 else 10,
                "target_speed_mm_s": 250,
            },
        )
    result = pick_place.evaluate_run(run_rows, 50)
    assert result["metrics"]["transport_steady_sample_count"] == 5
    assert result["metrics"]["transport_steady_left_normal_n"] == pytest.approx(12.1)
    assert result["metrics"]["transport_steady_right_normal_n"] == pytest.approx(11.7)


@pytest.mark.parametrize(
    ("error", "should_fail"),
    [
        (np.zeros(6), False),
        (np.array([1.1e-5, 0, 0, 0, 0, 0]), False),
        (np.array([1.1e-4, 0, 0, 0, 0, 0]), True),
        (np.array([0, 0, 0, 0, 0, 1.1e-4]), True),
    ],
)
def test_ik_tolerances_and_error_validation(error, should_fail, ik_sim):
    sim = ik_sim
    del sim.solve_arm_ik
    sim.arm_dof_idx = list(range(6))
    sim.adapter = SimpleNamespace(indices=[6, 7])
    sim.controller = SimpleNamespace(reference_q_m=0.02)
    sim.gripper_base_link = object()
    sim.last_arm_q = np.zeros(6)
    sim.arm_limits = pick_place.arm_joint_limits()
    sim.ik_total_ms = 0.0
    sim.ik_calls = 0
    sim.max_ik_position_error_m = sim.max_ik_rotation_error_rad = 0.0

    def solve(**kwargs):
        assert kwargs["pos_tol"] == 1e-5
        assert kwargs["rot_tol"] == 1e-4
        assert kwargs["return_error"] is True
        return np.zeros(8), error

    sim.robot = SimpleNamespace(n_dofs=8, inverse_kinematics=solve)
    if should_fail:
        with pytest.raises(RuntimeError, match="IK failed"):
            sim.solve_arm_ik(pick_place.HOME_GRASP_POS)
    else:
        np.testing.assert_array_equal(sim.solve_arm_ik(pick_place.HOME_GRASP_POS), 0.0)
        assert sim.max_ik_position_error_m == pytest.approx(np.linalg.norm(error[:3]))


def test_control_arm_uses_integral_servo_and_measured_velocity(ik_sim):
    torch = pytest.importorskip("torch")
    from ufactory.simulation.joint_servo import JointServoDrive, reset_arm_servo

    calls = []
    sim = ik_sim
    sim.arm_dof_idx = list(range(6))
    measured_q = np.arange(8, dtype=np.float64) * 0.01
    measured_qd = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0], dtype=np.float64)
    sim.adapter = SimpleNamespace(
        indices=[7, 6],
        positions=lambda: measured_q,
        velocities=lambda: measured_qd,
    )
    seeded_gravity = np.arange(6, dtype=np.float64) + 1.0
    gravity_calls = 0

    def compute_gravity(q_rad):
        nonlocal gravity_calls
        gravity_calls += 1
        np.testing.assert_allclose(q_rad, measured_q[:6])
        return seeded_gravity

    sim.arm_controller = SimpleNamespace(dynamics=object(), compute_gravity=compute_gravity)
    sim.arm_servo = JointServoDrive.from_robot_params(
        sim.robot_params,
        enable_delay=False,
        enable_integral=True,
        num_envs=1,
        device="cpu",
        dtype=torch.float64,
    )
    reset_arm_servo(sim.arm_servo, measured_q[:6], arm_controller=sim.arm_controller)
    assert gravity_calls == 1
    sim.robot = SimpleNamespace(
        control_dofs_position_velocity=lambda *args: calls.append(args),
    )
    # Matching target_q == measured_q and target_dq == measured_qd yields zero velocity error,
    # keeping integral torque equal to the seeded G(q0) without windup or per-step feedforward.
    target = measured_q[:6].copy()
    dq = measured_qd[:6].copy()
    sim.control_arm(target, dq)
    assert gravity_calls == 1
    np.testing.assert_allclose(calls[0][0], target + seeded_gravity / pick_place.XARM6_KP)
    np.testing.assert_allclose(calls[0][1], dq)


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_transport_cli_rejects_invalid_speed(value):
    from ufactory.cli import pick_place as pick_place_cli

    with pytest.raises(SystemExit) as exc:
        pick_place_cli.main(
            [
                "--robot",
                "xarm6",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sim",
                "--transport-speed-mm-s",
                value,
            ]
        )
    assert exc.value.code == 2


def test_substeps_default_and_config_override(monkeypatch, tmp_path):
    from ufactory.cli import pick_place as pick_place_cli

    with pytest.raises(SystemExit):
        pick_place_cli.main(["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim", "--substeps", "16"])
    pytest.importorskip("mujoco")
    from ufactory.safety.interfaces import CollisionResult
    from ufactory.simulation import bio_g2_collision

    class _StubBioCollision:
        def __init__(self, _frames=None) -> None:
            pass

        def check(self, _q_rad, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
            del stage, gripper_drive
            return CollisionResult(colliding=False, min_distance_m=0.08)

        def check_all(self, q_rad, *, stage: str, gripper_drive: float | None = None):
            return (self.check(q_rad, stage=stage, gripper_drive=gripper_drive),)

    monkeypatch.setattr(bio_g2_collision, "BioG2WorkstationCollisionBackend", _StubBioCollision)

    seen = []
    monkeypatch.setattr(
        pick_place,
        "run_bio_g2_pick_place",
        lambda **kwargs: seen.append(kwargs) or {"passed": True, "metrics": {}},
    )
    report_path = tmp_path / "trajectory_check.json"
    sim_report_path = tmp_path / "sim.json"
    assert (
        pick_place_cli.main(
            [
                "--robot",
                "xarm6",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sim",
                "--report",
                str(report_path),
                "--sim-report",
                str(sim_report_path),
            ]
        )
        == 0
    )
    assert pick_place.DEFAULT_SUBSTEPS == 2
    assert (seen[-1]["substeps"], seen[-1]["transport_speed_mm_s"]) == (2, 250)
    assert seen[-1]["summary_path"] == sim_report_path
    import json

    assert json.loads(report_path.read_text(encoding="utf-8"))["passed"] is True
    override_yaml = tmp_path / "bio_8.yaml"
    override_yaml.write_text("format_version: 1\nsimulation:\n  substeps: 8\n", encoding="utf-8")
    assert (
        pick_place_cli.main(
            ["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim", "--config", str(override_yaml)]
        )
        == 0
    )
    assert seen[-1]["substeps"] == 8


@pytest.mark.parametrize(
    "position_delta, force_delta, passed",
    [(0.49, 0.19, True), (0.51, 0.19, False), (0.49, 0.21, False)],
)
def test_substep_comparison_enforces_position_and_force_thresholds(position_delta, force_delta, passed):
    first = {
        "substeps": 2,
        "backend": "gpu",
        "speed_mm_s": 166,
        "transport_speed_mm_s": 250,
        "force_percent": 50,
        "passed": True,
        "microplate": {"mass_kg": 0.1},
        "metrics": {
            "final_kit_xyz_mm": [380.0, 120.0, 437.175],
            "grip_steady_left_normal_n": 11.9,
            "grip_steady_right_normal_n": 11.9,
        },
    }
    second = first | {
        "substeps": 8,
        "metrics": first["metrics"]
        | {
            "final_kit_xyz_mm": [380.0 + position_delta, 120.0, 437.175],
            "grip_steady_left_normal_n": 11.9 + force_delta,
        },
    }
    assert pick_place.compare_substeps(first, second)["passed"] is passed
    first["metrics"].update(transport_steady_left_normal_n=12.0, transport_steady_right_normal_n=11.8)
    second["metrics"].update(transport_steady_left_normal_n=12.0 + force_delta, transport_steady_right_normal_n=11.8)
    second["metrics"]["grip_steady_left_normal_n"] += 10
    comparison = pick_place.compare_substeps(first, second)
    assert comparison["passed"] is passed
    assert comparison["force_comparison_phase"] == "transit"
    assert comparison["grip_force_difference_left_right_n"][0] == pytest.approx(10 + force_delta)


def test_joint_sample_is_reused_only_within_same_physics_step():
    sim_clock = SimpleNamespace(cur_step_global=0)
    reads = []
    adapter = object.__new__(pick_place.PickPlaceAdapter)
    adapter.scene = SimpleNamespace(sim=sim_clock)
    adapter.indices, adapter.right, adapter.left = [7, 6], 7, 6
    adapter._sample_step = None

    def positions():
        reads.append(sim_clock.cur_step_global)
        return np.arange(8) * 0.01 + sim_clock.cur_step_global

    vel_reads = []

    def velocities():
        vel_reads.append(sim_clock.cur_step_global)
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1])

    adapter.entity = SimpleNamespace(
        get_dofs_position=positions,
        get_dofs_velocity=velocities,
    )
    np.testing.assert_allclose(adapter.positions(), np.arange(8) * 0.01)
    np.testing.assert_allclose(adapter.velocities(), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1, 0.1]))
    assert adapter.state() == pytest.approx((0.07, 0.1, 0.06, -0.1))
    assert reads == [0]
    assert vel_reads == [0]
    sim_clock.cur_step_global = 1
    assert adapter.state() == pytest.approx((1.07, 0.1, 1.06, -0.1))
    assert reads == [0, 1]
    assert vel_reads == [0, 1]


def test_playback_does_not_yield_or_sleep_when_computation_is_late(monkeypatch):
    clock_values = iter([0.0, 0.03, 0.06, 0.09, 0.12])
    sleeps = []
    monkeypatch.setattr(pick_place.time, "perf_counter", lambda: next(clock_values))
    monkeypatch.setattr(pick_place.time, "sleep", sleeps.append)
    sim = SimpleNamespace(headless=False, step=lambda tick, **kwargs: alignment_row() | {"phase": tick["phase"]})
    ticks = [{"phase": "grasp_align"}] * 20 + [{"phase": "grip", "gripper_target_mm": 71}]
    assert len(list(pick_place.execute_trajectory(sim, ticks, 166, 50))) == 4
    assert sleeps == []


def test_playback_resets_debt_after_slow_step_to_prevent_return_fast_forward(monkeypatch):
    # Step 1 is slow (takes 0.10s > DT=0.02s); step 2 is fast (takes 0.008s < DT=0.02s).
    # The pacer must sleep 0.012s after step 2 instead of fast-forwarding to pay back step 1's debt.
    clock_values = iter([0.0, 0.10, 0.108, 0.128, 0.148])
    sleeps = []
    monkeypatch.setattr(pick_place.time, "perf_counter", lambda: next(clock_values))
    monkeypatch.setattr(pick_place.time, "sleep", sleeps.append)
    sim = SimpleNamespace(headless=False, step=lambda tick, **kwargs: alignment_row() | {"phase": tick["phase"]})
    ticks = [{"phase": "grasp_align"}] * 20 + [{"phase": "grip", "gripper_target_mm": 71}]
    assert len(list(pick_place.execute_trajectory(sim, ticks, 166, 50))) == 4
    assert len(sleeps) == 3
    assert sleeps[0] == pytest.approx(0.012)


def test_contact_telemetry_reads_native_sensors():
    sim = object.__new__(pick_place.XArm6BioG2PickPlaceSimulation)
    sim.left_kit_force_sensor = SimpleNamespace(read=lambda: np.array([0.5, -12.0, 0.1]))
    sim.right_kit_force_sensor = SimpleNamespace(read=lambda: np.array([-0.3, 11.5, 0.2]))
    sim.left_nest_contact_sensor = SimpleNamespace(read=lambda: np.array([False]))
    sim.right_nest_contact_sensor = SimpleNamespace(read=lambda: np.array([False]))
    sim.table_robot_contact_sensor = SimpleNamespace(read=lambda: np.array([False]))
    sim.pick_nest_robot_contact_sensor = SimpleNamespace(read=lambda: np.array([False]))
    sim.place_nest_robot_contact_sensor = SimpleNamespace(read=lambda: np.array([False]))

    assert sim.contact_telemetry() == (12.0, 11.5, 0)
    assert sim.last_environment_contacts == {"robot_table_contacts": 0, "robot_nest_contacts": 0}

    sim.right_nest_contact_sensor = SimpleNamespace(read=lambda: np.array([True]))
    sim.table_robot_contact_sensor = SimpleNamespace(read=lambda: np.array([True]))
    sim.pick_nest_robot_contact_sensor = SimpleNamespace(read=lambda: np.array([True]))
    assert sim.contact_telemetry([1.0, 0.0, 0.0, 0.0]) == (12.0, 11.5, 1)
    assert sim.last_environment_contacts == {"robot_table_contacts": 1, "robot_nest_contacts": 1}


@pytest.fixture
def cli_module():
    from ufactory.cli import pick_place as cli_pick_place

    return cli_pick_place


@pytest.mark.parametrize("robot", ("xarm5", "xarm6", "xarm7", "uf850"))
def test_common_flange_home_and_complete_tcp_roundtrip(robot):
    from ufactory.trajectory.bio_g2_frames import HOME_GRASP_XYZ_M, BioG2TaskFrames, pose_matrix

    frames = BioG2TaskFrames.load(robot)
    home = frames.home_flange()
    np.testing.assert_array_equal(home, BioG2TaskFrames.load("xarm6").home_flange())
    np.testing.assert_array_equal(frames.flange_to_tcp, BioG2TaskFrames.load("xarm6").flange_to_tcp)
    home_grasp = frames.flange_to_tcp_pose(home)
    np.testing.assert_allclose(home_grasp[:3, 3], HOME_GRASP_XYZ_M, atol=1e-15)
    np.testing.assert_allclose(home_grasp[:3, :3], np.diag([1.0, -1.0, -1.0]), atol=1e-15)
    q = np.array([0.4, 0.3, -0.2, 0.1])
    flange = pose_matrix([0.3, 0.1, 0.5], q)
    tcp = frames.flange_to_tcp_pose(flange)
    np.testing.assert_allclose(frames.tcp_to_flange(tcp), flange, atol=2e-16)
    np.testing.assert_allclose(tcp[:3, 3], flange[:3, 3] + flange[:3, :3] @ frames.flange_to_tcp[:3, 3])
    assert len(frames.ik_seed) == frames.robot_params.model.dof
    assert pick_place.arm_joint_limits(robot).shape == (frames.robot_params.model.dof, 3)
    if robot == "xarm7":
        np.testing.assert_array_equal(frames.ik_seed, [0, 0, 0, 0.5, -np.pi, -0.5, np.pi])


def test_four_models_share_every_public_task_target_and_command():
    from ufactory.trajectory.bio_g2_frames import SUPPORTED_ROBOTS, BioG2TaskFrames

    reference = None
    for robot in SUPPORTED_ROBOTS:
        ticks = pick_place.sample_task_trajectory(BioG2TaskFrames.load(robot), pick_place.default_phases())
        public = [t for t in ticks if t["phase"] not in {"enter_task", "return_flange", "home_settle"}]
        if reference is None:
            reference = public
        for first, second in zip(reference, public, strict=True):
            for key in first:
                np.testing.assert_array_equal(first[key], second[key], err_msg=f"{robot}: {key}")


@pytest.mark.parametrize("robot", ("xarm5", "xarm6", "xarm7", "uf850"))
def test_transitions_use_quintic_positions_and_shortest_slerp_before_final_settle(robot):
    from ufactory.trajectory.bio_g2_frames import BioG2TaskFrames, pose_components, pose_matrix, rotation_error_rad

    frames = BioG2TaskFrames.load(robot)
    ticks = pick_place.sample_task_trajectory(frames, pick_place.default_phases())
    home_xyz, home_quat = pose_components(frames.flange_to_tcp_pose(frames.home_flange(pick_place.ROBOT_BASE_POS)))
    task_xyz, task_quat = np.asarray(pick_place.TASK_START_TCP_WORLD_M), pick_place.DOWN_QUAT_WXYZ
    for name, start_xyz, end_xyz, start_quat, end_quat in (
        ("enter_task", home_xyz, task_xyz, home_quat, task_quat),
        ("return_flange", task_xyz, home_xyz, task_quat, home_quat),
    ):
        transition = [t for t in ticks if t["phase"] == name]
        assert len(transition) * pick_place.DT == pytest.approx(0.4)
        for idx, tick in enumerate(transition):
            u = (idx + 1) / len(transition)
            s = 6 * u**5 - 15 * u**4 + 10 * u**3
            np.testing.assert_allclose(tick["target_grasp_xyz"], start_xyz + s * (end_xyz - start_xyz), atol=1e-15)
            assert rotation_error_rad(start_quat, tick["target_grasp_quat_wxyz"]) == pytest.approx(
                s * rotation_error_rad(start_quat, end_quat), abs=5e-8
            )
            assert np.linalg.norm(tick["target_grasp_quat_wxyz"]) == pytest.approx(1)
            assert tick["gripper_target_mm"] is None
        np.testing.assert_allclose(transition[-1]["target_grasp_xyz"], end_xyz, atol=1e-16)
        assert rotation_error_rad(transition[-1]["target_grasp_quat_wxyz"], end_quat) < 5e-8
    assert list(dict.fromkeys(t["phase"] for t in ticks))[-2:] == ["return_flange", "home_settle"]
    for tick in (t for t in ticks if t["phase"] == "home_settle"):
        flange = frames.tcp_to_flange(pose_matrix(tick["target_grasp_xyz"], tick["target_grasp_quat_wxyz"]))
        np.testing.assert_allclose(flange, frames.home_flange(pick_place.ROBOT_BASE_POS), atol=2e-16)


def test_slerp_handles_antipodal_and_half_turn_quaternions():
    from ufactory.trajectory.bio_g2_frames import quaternion_slerp

    np.testing.assert_array_equal(quaternion_slerp([1, 0, 0, 0], [-1, 0, 0, 0], 0.5), [1, 0, 0, 0])
    q = quaternion_slerp([1, 0, 0, 0], [0, 0, 0, 1], 0.5)
    np.testing.assert_allclose(q, [2**-0.5, 0, 0, 2**-0.5])


@pytest.mark.parametrize(
    ("robot", "executor"),
    [
        ("xarm5", "servo_j"),
        ("xarm6", "servo_cartesian"),
        ("xarm6", "servo_j"),
        ("xarm7", "servo_cartesian"),
        ("uf850", "servo_j"),
    ],
)
def test_bio_cli_accepts_four_robots_and_passes_safety_gate(monkeypatch, robot, executor, cli_module, tmp_path):
    import json

    pytest.importorskip("mujoco")
    calls = []
    monkeypatch.setattr(
        pick_place, "run_bio_g2_pick_place", lambda **kw: calls.append(kw) or {"passed": True, "metrics": {}}
    )
    report_path = tmp_path / f"{robot}_{executor}_trajectory_check.json"
    assert (
        cli_module.main(
            [
                "--robot",
                robot,
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sim",
                "--executor",
                executor,
                "--report",
                str(report_path),
            ]
        )
        == 0
    )
    assert calls[0]["robot"] == robot
    assert calls[0]["executor"] == executor
    assert json.loads(report_path.read_text(encoding="utf-8"))["passed"] is True


def test_other_grippers_default_to_servo_j_and_lite6_rejects_bio(cli_module, monkeypatch):
    from ufactory.manipulation.commands import build_arm_controller
    from ufactory.safety.interfaces import CollisionResult
    from ufactory.trajectory.bio_g2_frames import BioG2TaskFrames

    class _StubCollision:
        def check(self, q_rad, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
            return CollisionResult(colliding=False, min_distance_m=0.08)

        def check_all(self, q_rad, *, stage: str, gripper_drive: float | None = None):
            return (self.check(q_rad, stage=stage, gripper_drive=gripper_drive),)

    with pytest.raises(SystemExit) as exc:
        cli_module.main(["--robot", "lite6", "--mode", "sim", "--gripper", "bio_gripper_g2"])
    assert exc.value.code == 2
    with pytest.raises(ValueError, match="robot"):
        BioG2TaskFrames.load("lite6")
    monkeypatch.setattr(
        cli_module,
        "_backends",
        lambda cfg, path, **_kw: (build_arm_controller(cfg, path), _StubCollision()),
    )
    assert cli_module.main(["--robot", "xarm6", "--mode", "dry-run"]) == 0


@pytest.mark.parametrize("position,rotation", [(0.5001, 0), (0, 0.001001)])
def test_initial_pose_check_prevents_viewer_opening(position, rotation):
    from ufactory.trajectory.bio_g2_frames import BioG2TaskFrames

    sim = object.__new__(pick_place.BioG2PickPlaceSimulation)
    sim.executor = "servo_cartesian"
    sim.frames = BioG2TaskFrames.load()
    sim.transport_speed_mm_s = 250
    sim._solve_home = lambda: setattr(sim, "home_arm_q", np.zeros(6))
    sim.reset = lambda *a, **kw: None
    sim.measured_pose = lambda: {"flange_position_error_mm": position, "flange_rotation_error_rad": rotation}
    sim.start_viewer = lambda: pytest.fail("viewer opened outside flange home tolerance")
    with pytest.raises(pick_place.HomePoseError):
        sim.prepare(pick_place.default_phases())


@pytest.mark.parametrize("field", ["target_grasp_xyz", "target_grasp_quat_wxyz"])
def test_invalid_pose_still_saves_finite_json_and_separate_joint_artifact(tmp_path, field):
    import json
    from pathlib import Path

    from ufactory.trajectory.bio_g2_frames import BioG2TaskFrames

    frames = BioG2TaskFrames.load()
    tick = pick_place.sample_task_trajectory(frames, pick_place.default_phases())[0]
    tick[field][0] = np.nan
    sim = SimpleNamespace(
        frames=frames,
        robot_params=frames.robot_params,
        arm_joint_names=frames.robot_params.arm.joint_names,
        executor="servo_cartesian",
        cartesian_targets=[tick],
        joint_targets=[],
        joint_rows=[],
    )
    files = pick_place.save_trajectory_artifacts(sim, tmp_path / "failure.json")

    def read(path):
        return json.loads(path.read_text(), parse_constant=lambda value: pytest.fail(f"Invalid JSON: {value}"))

    targets, joints = read(Path(files["cartesian_targets"])), read(Path(files["joint_targets"]))
    assert "invalid_pose" in targets["samples"][0]["tcp"]
    assert targets["samples"][0]["flange"] is None
    assert joints["compiled"] == joints["executed"] == []


def test_collision_audit_expands_both_fingers_and_detects_table_penetration():
    pytest.importorskip("mujoco")
    from ufactory.simulation.bio_g2_collision import audit_collisions
    from ufactory.trajectory.bio_g2_frames import BioG2TaskFrames

    frames = BioG2TaskFrames.load()
    result = audit_collisions(frames, {"initial_arm_q_rad": [0, -0.2, 0.04, 0, 0.65, 0], "executed": []})
    exhaustive = audit_collisions(
        frames, {"initial_arm_q_rad": [0, -0.2, 0.04, 0, 0.65, 0], "executed": []}, exhaustive=True
    )
    assert result["min_distance_mm"] == exhaustive["min_distance_mm"]
    assert result["collision_count"] == exhaustive["collision_count"]
    assert result["mimic_expanded"]
    assert result["sample_count"] == 1
    assert not result["passed"]
    assert {c["category"] for c in result["collisions"]} == {"table"}
    assert result["min_distance_mm"]["self"] > 20


def test_collision_audit_detects_self_penetration():
    """Wrist folded back (J5 = 3.1 rad): the left finger enters the upper arm (link2) by about 17 mm."""
    pytest.importorskip("mujoco")
    from ufactory.simulation.bio_g2_collision import audit_collisions
    from ufactory.trajectory.bio_g2_frames import BioG2TaskFrames

    frames = BioG2TaskFrames.load("xarm6")
    result = audit_collisions(frames, {"initial_arm_q_rad": [0, -0.4, -0.6, 0, 3.1, 0], "executed": []})
    assert not result["passed"]
    assert result["collisions"]
    for collision in result["collisions"]:
        assert collision["category"] == "self"
        assert collision["first"].startswith("link2") and "left_finger" in collision["second"]
    assert result["min_distance_mm"]["self"] < -10
    assert result["min_distance_mm"]["table"] > 100 and result["min_distance_mm"]["nest"] > 100


def test_collision_audit_rejects_nan_left_finger_and_empty_samples():
    pytest.importorskip("mujoco")
    from ufactory.simulation.bio_g2_collision import audit_collisions
    from ufactory.trajectory.bio_g2_frames import BioG2TaskFrames

    frames = BioG2TaskFrames.load("xarm6")
    with pytest.raises(ValueError, match="no auditable samples"):
        audit_collisions(frames, {"initial_arm_q_rad": None, "executed": []})

    row = {
        "target_index": 0,
        "phase": "approach",
        "right_finger_m": 0.0,
        "left_finger_m": float("nan"),
    }
    for name, val in zip(frames.robot_params.arm.joint_names, frames.ik_seed, strict=True):
        row[f"target_{name}_rad"] = float(val)
        row[f"actual_{name}_rad"] = float(val)
    with pytest.raises(ValueError, match="non-finite left finger"):
        audit_collisions(frames, {"initial_arm_q_rad": None, "executed": [row]})

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.config import load_runtime_config, resolve_manipulation_object_spec
from ufactory.manipulation.packaging import (
    build_packaging_program,
    packaging_layout,
    packaging_obstacles,
    validate_payload_box_clearance,
)
from ufactory.trajectory.scene import TrajSceneContext
from ufactory.trajectory.sim_executor import PhaseStatus, SimReport


def test_packaging_config_is_versioned_in_robot_base_frame() -> None:
    config = load_runtime_config("xarm6", task="packaging_showcase")
    grasp_config = load_runtime_config("xarm6")
    layout = packaging_layout(config)

    assert config.task.name == "packaging_showcase"
    assert resolve_manipulation_object_spec(config).size_m == pytest.approx((0.03, 0.03, 0.03))
    assert resolve_manipulation_object_spec(config) == resolve_manipulation_object_spec(grasp_config)
    assert layout.object_position_m == pytest.approx((0.300, 0.0, 0.015))
    assert layout.home_position_m == pytest.approx((0.300, 0.0, 0.300))
    assert layout.object_position_m == pytest.approx(grasp_config.task.parameters["fixed_object_position_m"])
    assert layout.home_position_m == pytest.approx(grasp_config.task.parameters["default_ee_position_m"])
    assert layout.home_position_m[:2] == pytest.approx(layout.object_position_m[:2])
    assert layout.target_position_m == pytest.approx((0.300, 0.300, 0.018))
    assert layout.target_position_m[:2] == pytest.approx(grasp_config.task.parameters["fixed_target_position_m"][:2])
    assert layout.box_center_xy_m == pytest.approx(layout.target_position_m[:2])
    assert layout.box_outer_size_m == pytest.approx((0.300, 0.200, 0.150))
    assert layout.box_outer_size_m[0] > layout.box_outer_size_m[1]
    assert layout.release_object_bottom_clearance_m == pytest.approx(0.05)
    assert layout.release_object_center_m[2] - layout.object_size_m[2] / 2 == pytest.approx(layout.box_rim_z_m + 0.05)


def test_packaging_program_uses_shared_lspb_phases_without_box_descent() -> None:
    config = load_runtime_config("xarm6", task="packaging_showcase")
    layout = packaging_layout(config)
    program = build_packaging_program(config)
    labels = [segment.label for segment in program.segments]

    assert labels == [
        "home->pregrasp",
        "descend",
        "grip",
        "grip-settle",
        "lift",
        "transit",
        "pre-release-settle",
        "release",
        "post-release-settle",
        "return-transit",
        "return-home",
    ]
    assert "place-descend" not in labels
    approach = program.segments[labels.index("home->pregrasp")]
    assert approach.pose_start is not None
    assert approach.pose_end is not None
    assert approach.pose_start[:2] == pytest.approx(approach.pose_end[:2])
    transit = program.segments[labels.index("transit")]
    assert transit.pose_end is not None
    assert transit.pose_end == pytest.approx(
        (layout.box_center_xy_m[0], layout.box_center_xy_m[1], layout.release_link6_z_m)
    )
    grip = program.segments[labels.index("grip")]
    assert grip.gap_start == pytest.approx(0.084)
    assert grip.gap_end == pytest.approx(0.022)

    compensated = build_packaging_program(config, cartesian_xy_offset_m=(0.0025, 0.0))
    compensated_approach = compensated.segments[labels.index("home->pregrasp")]
    compensated_transit = compensated.segments[labels.index("transit")]
    assert compensated_approach.pose_start is not None
    assert compensated_approach.pose_end is not None
    assert compensated_approach.pose_start[:2] == pytest.approx((0.3025, 0.0))
    assert compensated_approach.pose_end[:2] == pytest.approx((0.3025, 0.0))
    assert compensated_transit.pose_end is not None
    assert compensated_transit.pose_end[:2] == pytest.approx((0.3025, 0.300))

    centered_place = build_packaging_program(
        config,
        cartesian_xy_offset_m=(0.0025, 0.0),
        place_xy_offset_m=(0.0, 0.0),
    )
    centered_lift = centered_place.segments[labels.index("lift")]
    centered_transit = centered_place.segments[labels.index("transit")]
    centered_return = centered_place.segments[labels.index("return-transit")]
    assert centered_lift.pose_end is not None
    assert centered_lift.pose_end[:2] == pytest.approx((0.3025, 0.0))
    assert centered_transit.pose_end is not None
    assert centered_transit.pose_end[:2] == pytest.approx((0.300, 0.300))
    assert centered_return.pose_end is not None
    assert centered_return.pose_end[:2] == pytest.approx((0.3025, 0.0))


def test_packaging_display_rotates_base_x_long_box_to_world_y() -> None:
    from ufactory.manipulation.packaging.scene import ROBOT_XY, TABLE_ORIGIN_X, TABLE_TOP_SIZE, make_layout

    display_layout = make_layout()
    expected_center = (ROBOT_XY[0] - 0.300, ROBOT_XY[1] + 0.300)

    assert display_layout.box_center_xy == pytest.approx(expected_center)
    assert display_layout.place_xy == pytest.approx(expected_center)
    assert display_layout.box_outer == pytest.approx((0.200, 0.300, 0.150))
    assert display_layout.box_outer[1] > display_layout.box_outer[0]

    table_min_x = TABLE_ORIGIN_X
    table_max_x = TABLE_ORIGIN_X + TABLE_TOP_SIZE[0]
    table_half_y = TABLE_TOP_SIZE[1] / 2.0
    assert display_layout.box_center_xy[0] - display_layout.box_outer[0] / 2.0 >= table_min_x
    assert display_layout.box_center_xy[0] + display_layout.box_outer[0] / 2.0 <= table_max_x
    assert abs(display_layout.box_center_xy[1]) + display_layout.box_outer[1] / 2.0 <= table_half_y


def test_packaging_robot_import_preserves_glb_pbr_materials(monkeypatch: pytest.MonkeyPatch) -> None:
    from ufactory.manipulation.packaging import scene as packaging_scene

    events: list[str] = []
    fallback_surface = object()
    robot = object()

    class _PbrScope:
        def __enter__(self):
            events.append("pbr-enter")

        def __exit__(self, exc_type, exc_value, traceback):
            del exc_type, exc_value, traceback
            events.append("pbr-exit")

    class _Scene:
        def add_entity(self, morph, *, surface):
            assert events == ["pbr-enter"]
            assert morph["file"] == "calibrated-xarm6.urdf"
            assert surface is fallback_surface
            events.append("add-robot")
            return robot

    monkeypatch.setattr(packaging_scene, "glb_pbr_surfaces", _PbrScope)
    monkeypatch.setattr(packaging_scene, "glb_view_surface", lambda: fallback_surface)
    monkeypatch.setitem(
        packaging_scene.__dict__, "gs", SimpleNamespace(morphs=SimpleNamespace(URDF=lambda **kwargs: kwargs))
    )
    layout = SimpleNamespace(robot_xy=(0.65, -0.337), table_top_z=0.75)

    result = packaging_scene._add_packaging_robot(_Scene(), layout, "calibrated-xarm6.urdf")

    assert result is robot
    assert events == ["pbr-enter", "add-robot", "pbr-exit"]


def test_cardboard_box_uses_five_solid_box_primitives(monkeypatch: pytest.MonkeyPatch) -> None:
    from ufactory.manipulation.packaging import scene as packaging_scene

    recorded: list[tuple[dict[str, object], dict[str, object], tuple[float, float, float]]] = []

    class _Scene:
        def add_entity(self, morph, *, material, surface) -> None:
            recorded.append((morph, material, surface))

    monkeypatch.setitem(
        packaging_scene.__dict__,
        "gs",
        SimpleNamespace(
            morphs=SimpleNamespace(Box=lambda **kwargs: kwargs),
            materials=SimpleNamespace(Rigid=lambda **kwargs: kwargs),
        ),
    )
    monkeypatch.setattr(packaging_scene, "color_rough", lambda color: color)

    layout = packaging_scene.make_layout()
    packaging_scene.add_cardboard_box(_Scene(), layout)

    cx, cy = layout.box_center_xy
    ox, oy, oz = layout.box_outer
    t = layout.box_wall
    floor_z = layout.table_top_z
    floor_thickness = layout.box_floor_thickness
    inner_z0 = layout.box_inner_floor_z
    expected_panels = [
        ((ox, oy, floor_thickness), (cx, cy, floor_z + floor_thickness / 2)),
        ((ox, t, oz), (cx, cy - oy / 2 + t / 2, inner_z0 + oz / 2)),
        ((ox, t, oz), (cx, cy + oy / 2 - t / 2, inner_z0 + oz / 2)),
        ((t, oy - 2 * t, oz), (cx - ox / 2 + t / 2, cy, inner_z0 + oz / 2)),
        ((t, oy - 2 * t, oz), (cx + ox / 2 - t / 2, cy, inner_z0 + oz / 2)),
    ]

    assert len(recorded) == 5
    for (morph, material, surface), (exp_size, exp_pos) in zip(recorded, expected_panels, strict=True):
        assert morph["fixed"] is True
        assert morph["size"] == pytest.approx(exp_size)
        assert morph["pos"] == pytest.approx(exp_pos)
        assert material["friction"] == pytest.approx(0.8)
        assert surface == packaging_scene.CARDBOARD_COLOR

    assert not (Path(__file__).resolve().parents[2] / "assets" / "scenes" / "packaging_showcase").exists()


def test_display_home_is_directly_above_cube_center() -> None:
    from ufactory.manipulation.packaging.scene import make_layout
    from ufactory.manipulation.packaging.simulation import _world_home

    display_layout = make_layout()
    home_world = _world_home(display_layout)

    assert home_world[0] == pytest.approx(display_layout.obj_spawn_xy[0])
    assert home_world[1] == pytest.approx(display_layout.obj_spawn_xy[1])
    assert home_world[2] == pytest.approx(display_layout.table_top_z + 0.300)


def test_packaging_obstacles_include_hollow_box_and_object() -> None:
    layout = packaging_layout(load_runtime_config("xarm6", task="packaging_showcase"))
    obstacles = packaging_obstacles(layout)
    names = {obstacle.name for obstacle in obstacles}

    assert names == {
        "table",
        "box_floor",
        "box_wall_x_min",
        "box_wall_x_max",
        "box_wall_y_min",
        "box_wall_y_max",
        "object",
    }
    validate_payload_box_clearance(layout, margin_m=0.005)


def test_payload_clearance_rejects_excessive_margin() -> None:
    layout = packaging_layout(load_runtime_config("xarm6", task="packaging_showcase"))
    with pytest.raises(ValueError, match="does not fit"):
        validate_payload_box_clearance(layout, margin_m=0.2)


def test_scene_context_base_yaw_round_trip() -> None:
    ctx = TrajSceneContext.__new__(TrajSceneContext)
    ctx.base_pos_world = (0.65, -0.337, 0.75)
    ctx.base_yaw_rad = math.pi / 2

    world = ctx.base_to_world((0.337, 0.0, 0.015))
    assert world == pytest.approx((0.65, 0.0, 0.765))
    assert ctx.world_to_base(world) == pytest.approx((0.337, 0.0, 0.015))


def test_packaging_cli_print_config_does_not_start_simulation(capsys: pytest.CaptureFixture[str]) -> None:
    from ufactory.cli.packaging import main

    assert main(["--print-config"]) == 0
    output = capsys.readouterr().out
    assert "name: packaging_showcase" in output
    assert "release_object_bottom_clearance_m: 0.05" in output


def test_packaging_real_requires_confirmation_before_connection() -> None:
    from ufactory.cli.packaging import main

    with pytest.raises(SystemExit):
        main(["--mode", "real", "--executor", "servo_j", "--ip", "192.0.2.1"])


@pytest.mark.parametrize(
    ("repeat_args", "expected_cycles"),
    [
        ([], None),
        (["--cycles", "3"], 3),
    ],
)
def test_packaging_cli_parses_simulation_repetition(
    monkeypatch: pytest.MonkeyPatch,
    repeat_args: list[str],
    expected_cycles: int | None,
) -> None:
    from ufactory.cli import packaging

    captured: dict[str, object] = {}

    def _fake_run_sim(args, config) -> int:
        captured["cycles"] = args.cycles
        return 0

    monkeypatch.setattr(packaging, "_run_sim", _fake_run_sim)

    assert packaging.main(["--mode", "sim", *repeat_args]) == 0
    assert captured == {"cycles": expected_cycles}


@pytest.mark.parametrize("value", ["0", "-1"])
def test_packaging_cli_rejects_non_positive_cycles(value: str) -> None:
    from ufactory.cli.packaging import main

    with pytest.raises(SystemExit):
        main(["--mode", "sim", "--cycles", value])


def test_packaging_cli_rejects_cycles_outside_simulation() -> None:
    from ufactory.cli.packaging import main

    with pytest.raises(SystemExit):
        main(["--mode", "dry-run", "--cycles", "2"])


def test_packaging_cli_rejects_unknown_loop_flag() -> None:
    from ufactory.cli.packaging import main

    with pytest.raises(SystemExit):
        main(["--mode", "sim", "--loop"])


@pytest.mark.parametrize("cycles", [None, 3])
def test_packaging_cli_passes_repetition_and_records_directly(monkeypatch, cycles) -> None:
    from ufactory.cli import packaging
    from ufactory.manipulation.packaging import simulation

    received = []
    monkeypatch.setattr(
        simulation, "run_packaging_simulation", lambda options, config: received.append((options, config)) or 0
    )
    argv = [
        "--mode",
        "sim",
        "--playback-speed",
        "1.5",
        "--table-height",
        "0.8",
        "--speed-percent",
        "90",
        "--force-percent",
        "80",
        "--position-mm",
        "20",
        "--csv",
        "out.csv",
        "--sim-report",
        "sim.json",
        "--report",
        "trajectory_check.json",
    ]
    if cycles is not None:
        argv += ["--cycles", str(cycles)]
    assert packaging.main(argv) == 0
    options, config = received[0]
    assert options.cycles == cycles
    assert options.speed == 1.5
    assert options.table_height == 0.8
    assert options.csv == Path("out.csv")
    assert options.sim_report == Path("sim.json")
    assert options.report == Path("trajectory_check.json")
    assert config.simulation.g2.speed_percent == 90
    assert config.simulation.g2.force_percent == 80
    assert config.simulation.g2.position_mm == 20


def test_packaging_showcase_resolves_default_and_explicit_repetition() -> None:
    from ufactory.manipulation.packaging.simulation import _cycle_indices, _cycle_limit

    assert _cycle_limit(None) == 1
    assert _cycle_limit(3) == 3
    assert list(_cycle_indices(1)) == [1]
    assert list(_cycle_indices(3)) == [1, 2, 3]


def test_packaging_cycle_reset_restores_position_orientation_and_velocity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from ufactory.manipulation.packaging import simulation as showcase

    monkeypatch.setitem(showcase.__dict__, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32))

    class _Block:
        def __init__(self) -> None:
            self.pos_call = None
            self.quat_call = None

        def set_pos(self, value, *, zero_velocity: bool) -> None:
            self.pos_call = (value, zero_velocity)

        def set_quat(self, value, *, zero_velocity: bool) -> None:
            self.quat_call = (value, zero_velocity)

    block = _Block()
    layout = SimpleNamespace(obj_spawn_xy=(0.65, -0.037), table_top_z=0.75, obj_spawn_center_z=0.015)

    showcase._reset_block(block, layout)

    assert block.pos_call is not None
    assert block.quat_call is not None
    assert block.pos_call[0][0].tolist() == pytest.approx([0.65, -0.037, 0.765])
    assert block.quat_call[0][0].tolist() == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert block.pos_call[1] is True
    assert block.quat_call[1] is True


def test_packaging_cycle_preparation_clears_release_control_and_restores_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from ufactory.manipulation.packaging import simulation as showcase

    monkeypatch.setitem(showcase.__dict__, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32))
    held: dict[str, object] = {}

    class _Robot:
        def __init__(self) -> None:
            self.force_call = None

        def control_dofs_force(self, value, indices) -> None:
            self.force_call = (value, indices)

    class _Block:
        def __init__(self) -> None:
            self.pos_call = None
            self.quat_call = None

        def set_pos(self, value, *, zero_velocity: bool) -> None:
            self.pos_call = (value, zero_velocity)

        def set_quat(self, value, *, zero_velocity: bool) -> None:
            self.quat_call = (value, zero_velocity)

    def _fake_hold(robot, scene, ctx, *, steps: int) -> None:
        held.update(robot=robot, scene=scene, ctx=ctx, steps=steps)

    monkeypatch.setattr(showcase, "hold_robot_home", _fake_hold)
    robot = _Robot()
    block = _Block()
    scene = object()
    ctx = SimpleNamespace(gripper_dof_idx=[10], all_gripper_dof_idx=[10, 11, 12, 13, 14, 15])
    layout = SimpleNamespace(obj_spawn_xy=(0.65, -0.037), table_top_z=0.75, obj_spawn_center_z=0.015)

    showcase.prepare_packaging_cycle(scene, robot, block, layout, ctx, speed=1.0)

    assert robot.force_call is not None
    assert robot.force_call[0].tolist() == [[0.0, 0.0, 0.0, 0.0, 0.0]]
    assert robot.force_call[1] == [11, 12, 13, 14, 15]
    assert block.pos_call is not None and block.pos_call[1] is True
    assert block.quat_call is not None and block.quat_call[1] is True
    assert held == {"robot": robot, "scene": scene, "ctx": ctx, "steps": showcase.SETTLE_STEPS}


def test_packaging_sim_skips_preload_relax_and_steps_release_target() -> None:
    from ufactory.manipulation.packaging.simulation import _with_sim_release_timing
    from ufactory.trajectory.segments import Program, Segment

    grip = Segment(
        kind="gripper",
        duration=2.0,
        v_max=0.0,
        a_max=0.5,
        label="grip",
        gap_start=0.084,
        gap_end=0.022,
        samples_count=100,
    )
    pre_release = Segment(
        kind="gripper",
        duration=0.5,
        v_max=0.0,
        a_max=0.5,
        label="pre-release-settle",
        gap_start=0.022,
        gap_end=0.022,
        samples_count=25,
    )
    release = Segment(
        kind="gripper",
        duration=2.0,
        v_max=0.0,
        a_max=0.5,
        label="release",
        gap_start=0.022,
        gap_end=0.084,
        samples_count=100,
    )
    program = Program(rate=50.0, segments=[grip, pre_release, release])

    tuned = _with_sim_release_timing(program, speed=1.0)

    assert program.segments[1].gap_end == pytest.approx(0.022)
    assert program.segments[2].duration == pytest.approx(2.0)
    assert tuned.segments[0] is grip
    assert tuned.segments[1] is pre_release
    assert len(tuned.segments) == 3
    assert tuned.segments[2].label == "release"
    assert tuned.segments[2].gap_start == pytest.approx(0.022)
    assert tuned.segments[2].gap_end == pytest.approx(0.084)
    assert tuned.segments[2].duration == pytest.approx(0.02)
    assert tuned.segments[2].samples_count == 1


@pytest.mark.parametrize(
    ("lift_z_mm", "place_error_mm", "home_drift_mm", "expected"),
    [
        (900.0, 5.0, 2.0, None),
        (900.0, 45.0, 2.0, None),
        (800.0, 5.0, 2.0, "grasp/lift failed"),
        (900.0, 5.0, 12.0, "home drift"),
    ],
)
def test_packaging_cycle_failure_reason(
    lift_z_mm: float,
    place_error_mm: float,
    home_drift_mm: float,
    expected: str | None,
) -> None:
    from ufactory.manipulation.packaging.simulation import _cycle_failure_reason

    report = SimReport(
        phases=[PhaseStatus("lift", 0, 1, 0.02, 1.0, 1.0, obj_pos_mm=(0.0, 0.0, lift_z_mm))],
        place_error_mm=place_error_mm,
        home_drift_mm=home_drift_mm,
    )
    display_layout = SimpleNamespace(table_top_z=0.75)
    task_layout = SimpleNamespace()

    reason = _cycle_failure_reason(report, display_layout, task_layout)
    if expected is None:
        assert reason is None
    else:
        assert reason is not None and expected in reason


@pytest.mark.parametrize("transport_passed", [True, False])
def test_packaging_g2_cycle_requires_transport_acceptance(transport_passed: bool) -> None:
    from ufactory.config.models import G2_PHYSICS_PROFILE
    from ufactory.manipulation.packaging.simulation import _cycle_failure_reason

    report = SimReport(
        phases=[PhaseStatus("lift", 0, 1, 0.02, 1.0, 1.0, obj_pos_mm=(0.0, 0.0, 900.0))],
        home_drift_mm=2.0,
        physics_profile=G2_PHYSICS_PROFILE,
        transport_passed=transport_passed,
    )
    reason = _cycle_failure_reason(report, SimpleNamespace(table_top_z=0.75), SimpleNamespace())

    assert reason == (None if transport_passed else "transport acceptance failed")


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.integration
def test_packaging_physics_grasp_and_drop_regression() -> None:
    torch = pytest.importorskip("torch")
    from ufactory.manipulation.packaging.scene import build_packaging_scene
    from ufactory.manipulation.packaging.simulation import (
        init_showcase_robot,
        prepare_packaging_cycle,
        trajectory_context,
    )
    from ufactory.simulation import GenesisRuntimeManager
    from ufactory.trajectory.g2_confirmation import prepare_g2_program
    from ufactory.trajectory.ik import compile_cartesian_program_to_joint_stream
    from ufactory.trajectory.sim_executor import replay_sim

    config = load_runtime_config("xarm6", task="packaging_showcase")
    with GenesisRuntimeManager(config.simulation):
        scene, robot, block, display_layout = build_packaging_scene(show_viewer=False)
        showcase_ctx = init_showcase_robot(robot, display_layout, scene)
        prepare_packaging_cycle(scene, robot, block, display_layout, showcase_ctx)
        traj_ctx = trajectory_context(scene, robot, block, display_layout, showcase_ctx, config)
        source = build_packaging_program(
            config,
            q_home=traj_ctx.home_qpos[traj_ctx.arm_dof_idx],
        )
        program = compile_cartesian_program_to_joint_stream(source, traj_ctx)
        program = prepare_g2_program(program, config.simulation.g2)

        release_start: dict[str, float] = {}
        release_ticks: list[tuple[str, int, float, float]] = []
        horizontal_center_errors_m: dict[str, float] = {}
        bilateral_contact: dict[str, bool] = {}

        def _finger_span() -> float:
            left = traj_ctx.left_finger.get_pos()[0]
            right = traj_ctx.right_finger.get_pos()[0]
            return max(abs(float(left[0] - right[0])), abs(float(left[1] - right[1])))

        def _on_phase(_status, segment) -> None:
            if segment.label in {"home->pregrasp", "grip"}:
                obj = block.get_pos()[0]
                finger_mid = (traj_ctx.left_finger.get_pos()[0] + traj_ctx.right_finger.get_pos()[0]) / 2.0
                horizontal_center_errors_m[segment.label] = math.hypot(
                    float(finger_mid[0] - obj[0]),
                    float(finger_mid[1] - obj[1]),
                )
            if segment.label == "grip":
                contacts = block.get_contacts(with_entity=robot)
                valid = contacts["valid_mask"][0]
                link_a = contacts["link_a"][0]
                link_b = contacts["link_b"][0]
                for name, finger in (("left", traj_ctx.left_finger), ("right", traj_ctx.right_finger)):
                    finger_contact = valid & ((link_a == finger.idx) | (link_b == finger.idx))
                    bilateral_contact[name] = bool(torch.any(finger_contact).item())
            if segment.label == "transit":
                release_start["object_z"] = float(block.get_pos()[0][2])
                release_start["finger_span"] = _finger_span()
            if segment.label == "post-release-settle":
                release_start["settled_finger_span"] = _finger_span()

        def _on_tick(segment, tick: int) -> None:
            if segment.label in {
                "pre-release-settle",
                "pre-release-relax",
                "release",
                "post-release-settle",
            }:
                release_ticks.append((segment.label, tick, float(block.get_pos()[0][2]), _finger_span()))

        report = replay_sim(
            program,
            traj_ctx,
            stabilize_grasp_weld=False,
            on_phase=_on_phase,
            on_tick=_on_tick,
        )

        phases = {phase.label: phase for phase in report.phases}
        table_top_mm = display_layout.table_top_z * 1000.0
        assert phases["lift"].obj_pos_mm[2] > table_top_mm + 100.0
        transit_obj_xy = np.asarray(phases["transit"].obj_pos_mm[:2]) / 1000.0
        assert np.linalg.norm(transit_obj_xy - np.asarray(display_layout.box_center_xy)) < 0.025
        assert report.home_drift_mm < 10.0
        assert max(phase.eside_arm_mm for phase in report.phases) < 20.0
        assert horizontal_center_errors_m["home->pregrasp"] < 0.001
        assert horizontal_center_errors_m["grip"] < 0.001
        assert bilateral_contact == {"left": True, "right": True}
        assert release_ticks
        start_z = release_start["object_z"]
        start_span = release_start["finger_span"]
        first_drop = next(sample for sample in release_ticks if sample[2] < start_z - 0.002)
        assert first_drop[0] == "release"
        assert first_drop[3] > start_span + 0.0015
        assert release_start["settled_finger_span"] > start_span + 0.050
        final = np.asarray(phases["post-release-settle"].obj_pos_mm) / 1000.0
        half_x = display_layout.box_outer[0] / 2.0 - display_layout.box_wall
        half_y = display_layout.box_outer[1] / 2.0 - display_layout.box_wall
        assert abs(final[0] - display_layout.box_center_xy[0]) < half_x
        assert abs(final[1] - display_layout.box_center_xy[1]) < half_y


def test_init_showcase_robot_validates_collision_args_and_wires_arm_torque_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ufactory.manipulation.packaging import simulation as pkg_sim
    from ufactory.manipulation.packaging.scene import make_layout

    layout = make_layout()
    for bad_sens in (True, -1, 6):
        with pytest.raises(ValueError, match="collision_sensitivity"):
            pkg_sim.init_showcase_robot(object(), layout, object(), collision_sensitivity=bad_sens)
    with pytest.raises(TypeError, match="collision_rebound"):
        pkg_sim.init_showcase_robot(object(), layout, object(), collision_rebound=1)  # type: ignore[arg-type]

    torch = pytest.importorskip("torch")
    from ufactory.robots.paths import robot_urdf
    from ufactory.simulation import ArmJointTorqueAdapter, JointServoDrive

    cfg = load_runtime_config("xarm6", task="packaging_showcase")
    urdf_path = str(robot_urdf("xarm6"))

    class _FakeRobot:
        _ufactory_model_path = urdf_path

        def get_dofs_position(self, idx):
            return torch.zeros((1, len(idx)), dtype=torch.float32)

        def get_dofs_velocity(self, idx):
            return torch.zeros((1, len(idx)), dtype=torch.float32)

        def get_dofs_control_force(self, idx):
            return torch.zeros((1, len(idx)), dtype=torch.float32)

    class _FakeLink:
        def get_pos(self):
            return torch.zeros((1, 3), dtype=torch.float32)

    monkeypatch.setitem(pkg_sim.__dict__, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32))
    monkeypatch.setattr(
        pkg_sim,
        "_setup_robot",
        lambda *_a, **_kw: (
            _FakeLink(),
            _FakeLink(),
            _FakeLink(),
            list(range(6)),
            [6],
            [6],
            torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        ),
    )
    monkeypatch.setattr(pkg_sim, "_init_home_qpos", lambda *_a, **_kw: torch.zeros((1, 7), dtype=torch.float32))
    monkeypatch.setattr(pkg_sim, "_measure_finger_offset", lambda *_a, **_kw: 0.17)
    monkeypatch.setattr(JointServoDrive, "from_runtime_profile", lambda *_a, **_kw: object())
    monkeypatch.setattr("ufactory.simulation.reset_arm_servo", lambda *_a, **_kw: None)

    ctx = pkg_sim.init_showcase_robot(
        _FakeRobot(),
        layout,
        SimpleNamespace(step=lambda: None),
        runtime_config=cfg,
        calibrated_g2=False,
    )
    assert isinstance(ctx.arm_torque_adapter, ArmJointTorqueAdapter)
    assert ctx.arm_torque_adapter.arm_controller is ctx.arm_controller


def _write_synthetic_calibration(
    tmp_path: Path,
    base_urdf: Path,
    *,
    robot_key: str,
    joint_names: tuple[str, ...],
    serial: str = "NOMINAL",
    joint2_dx_m: float = 0.0005,
) -> tuple[Path, str, float]:
    import hashlib
    import xml.etree.ElementTree as ET

    import yaml

    root = ET.parse(base_urdf).getroot()
    joints_by_name = {joint.get("name"): joint for joint in root.findall("joint")}
    joints_payload: dict[str, dict[str, float]] = {}
    expected_joint2_x = 0.0
    for name in joint_names:
        origin = joints_by_name[name].find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        if name == "joint2":
            xyz[0] += joint2_dx_m
            expected_joint2_x = xyz[0]
        joints_payload[name] = {
            "x": xyz[0],
            "y": xyz[1],
            "z": xyz[2],
            "roll": rpy[0],
            "pitch": rpy[1],
            "yaw": rpy[2],
        }
    cal_path = tmp_path / f"{robot_key}_synthetic_cal.yaml"
    payload = {
        "format_version": 1,
        "robot_key": robot_key,
        "serial_number": serial,
        "units": {"position": "m", "angle": "rad"},
        "joints": joints_payload,
    }
    cal_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    digest = hashlib.sha256(cal_path.read_bytes()).hexdigest()
    return cal_path, digest, expected_joint2_x


def test_packaging_cli_forwards_calibration_in_sim_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    from ufactory.cli import packaging
    from ufactory.manipulation.packaging import simulation

    received = []
    monkeypatch.setattr(
        simulation, "run_packaging_simulation", lambda options, config: received.append((options, config)) or 0
    )
    assert packaging.main(["--mode", "sim", "--calibration", "cal.yaml"]) == 0
    assert len(received) == 1
    assert received[0][0].calibration == Path("cal.yaml")


def test_packaging_sim_rejects_invalid_calibration_before_genesis(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from ufactory.manipulation.packaging import simulation as pkg_sim
    from ufactory.manipulation.packaging.scene import resolve_packaging_base_urdf

    def _forbid(*_args, **_kwargs):
        pytest.fail("Genesis must not be initialized for invalid calibration")

    monkeypatch.setattr(pkg_sim, "require_genesis_capabilities", _forbid)
    monkeypatch.setattr(pkg_sim, "GenesisRuntimeManager", _forbid)

    xarm6_cfg = load_runtime_config("xarm6", task="packaging_showcase")
    with pytest.raises(FileNotFoundError):
        pkg_sim.run_packaging_simulation(
            pkg_sim.PackagingSimulationOptions(calibration=tmp_path / "missing.yaml"),
            xarm6_cfg,
        )

    lite6_cfg = load_runtime_config("lite6", task="packaging_showcase")
    wrong_cal, _digest, _x = _write_synthetic_calibration(
        tmp_path,
        Path(resolve_packaging_base_urdf(lite6_cfg)),
        robot_key=lite6_cfg.robot.key,
        joint_names=lite6_cfg.robot.joint_names,
    )
    with pytest.raises(ValueError, match="robot_key"):
        pkg_sim.run_packaging_simulation(
            pkg_sim.PackagingSimulationOptions(calibration=wrong_cal),
            xarm6_cfg,
        )


@pytest.mark.parametrize("robot", ["xarm6", "lite6"])
def test_packaging_sim_resolves_calibrated_glb_urdf(tmp_path: Path, robot: str) -> None:
    import hashlib
    import xml.etree.ElementTree as ET

    from ufactory.manipulation.commands import model_and_hashes
    from ufactory.manipulation.packaging.scene import resolve_packaging_base_urdf
    from ufactory.manipulation.packaging.simulation import _resolve_sim_robot_model

    config = load_runtime_config(robot, task="packaging_showcase")
    base_urdf = Path(resolve_packaging_base_urdf(config))

    nom_urdf, nom_hash, nom_yaml = _resolve_sim_robot_model(config, None)
    assert nom_urdf == base_urdf
    assert nom_hash == hashlib.sha256(f"NOMINAL:{config.robot.key}".encode()).hexdigest()
    assert nom_yaml is None

    cal_path, expected_sha, expected_j2_x = _write_synthetic_calibration(
        tmp_path,
        base_urdf,
        robot_key=config.robot.key,
        joint_names=config.robot.joint_names,
        joint2_dx_m=0.0005,
    )
    cal_urdf, cal_hash, cal_yaml = _resolve_sim_robot_model(config, cal_path)
    shared_urdf, _shared_urdf_sha, shared_cal_hash = model_and_hashes(config, cal_path, None, base_urdf=base_urdf)
    assert (cal_urdf, cal_hash) == (shared_urdf, shared_cal_hash)
    assert cal_hash == expected_sha
    assert cal_yaml == str(cal_path.resolve())
    assert cal_urdf != base_urdf

    root = ET.parse(cal_urdf).getroot()
    joint2_origin = root.find("joint[@name='joint2']/origin")
    assert joint2_origin is not None
    actual_j2_x = float(joint2_origin.get("xyz", "0 0 0").split()[0])
    assert actual_j2_x == pytest.approx(expected_j2_x)

    base_visual_meshes = [mesh.get("filename", "") for mesh in ET.parse(base_urdf).getroot().findall(".//visual//mesh")]
    visual_meshes = [mesh.get("filename", "") for mesh in root.findall(".//visual//mesh")]
    assert visual_meshes
    assert visual_meshes == base_visual_meshes
    arm_visual_meshes = [
        mesh.get("filename", "")
        for link in root.findall("link")
        if link.get("name") in {"link_base", *(f"link{i}" for i in range(1, config.robot.dof + 1))}
        for mesh in link.findall("./visual//mesh")
    ]
    assert arm_visual_meshes
    assert all(name.endswith(".glb") for name in arm_visual_meshes), arm_visual_meshes


def test_packaging_sim_body_wires_calibration_to_gate_and_context(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import hashlib

    from ufactory.manipulation import commands as manip_commands
    from ufactory.manipulation.packaging import simulation as pkg_sim
    from ufactory.manipulation.packaging.scene import make_layout, resolve_packaging_base_urdf
    from ufactory.trajectory import trajectory_check as check_mod

    config = load_runtime_config("xarm6", task="packaging_showcase")
    base_urdf = Path(resolve_packaging_base_urdf(config))
    cal_path, expected_sha, _ = _write_synthetic_calibration(
        tmp_path,
        base_urdf,
        robot_key=config.robot.key,
        joint_names=config.robot.joint_names,
    )
    cal_urdf, _cal_hash, cal_yaml_path = pkg_sim._resolve_sim_robot_model(config, cal_path)
    layout = make_layout(runtime_config=config)

    captured: dict[str, object] = {}

    class _FakeArray:
        def __init__(self, values: np.ndarray) -> None:
            self._values = values

        def detach(self) -> _FakeArray:
            return self

        def cpu(self) -> _FakeArray:
            return self

        def numpy(self) -> np.ndarray:
            return self._values

        def __getitem__(self, idx):
            return _FakeArray(self._values[idx])

    class _FakeLink:
        def __init__(self, pos: list[float]) -> None:
            self._pos = pos

        def get_pos(self) -> list[list[float]]:
            return [self._pos]

    class _FakeGate:
        def __init__(self, **_kwargs) -> None:
            pass

        def check_trajectory(self, _program, *, executor: str):
            del executor
            return SimpleNamespace(passed=False, to_dict=lambda: {"passed": False})

    def _fake_build_scene(*_args, robot_urdf_path=None, **_kwargs):
        captured["scene_urdf_path"] = robot_urdf_path
        fake_robot = SimpleNamespace(_ufactory_model_path=robot_urdf_path)
        return SimpleNamespace(), fake_robot, SimpleNamespace(), layout

    def _fake_init_robot(robot, _layout, _scene, *, kinematics_yaml_path=None, calibration_sha256=None, **_kwargs):
        captured["init_yaml_path"] = kinematics_yaml_path
        captured["init_cal_sha256"] = calibration_sha256
        return pkg_sim.ShowcaseRobotCtx(
            ik_link=_FakeLink([0.0, 0.0, 0.3]),
            left_finger=_FakeLink([0.0, 0.04, 0.1]),
            right_finger=_FakeLink([0.0, -0.04, 0.1]),
            arm_dof_idx=list(range(6)),
            gripper_dof_idx=[6],
            all_gripper_dof_idx=[6],
            down_quat=np.array([[1.0, 0.0, 0.0, 0.0]]),  # type: ignore[arg-type]
            home_pos=[0.0, 0.0, 0.3],
            home_qpos_saved=_FakeArray(np.zeros((1, 7), dtype=np.float64)),  # type: ignore[arg-type]
            kinematics_yaml_path=kinematics_yaml_path,
            calibration_sha256=calibration_sha256,
        )

    def _fake_create_gate(_cfg, **kwargs):
        captured.setdefault("gate_cal_sha256", []).append(kwargs["calibration_sha256"])  # type: ignore[attr-defined]
        return _FakeGate(**kwargs)

    captured_traj_ctx: list[TrajSceneContext] = []
    orig_traj_ctx = pkg_sim.trajectory_context

    def _spy_traj_ctx(*args, **kwargs):
        ctx = orig_traj_ctx(*args, **kwargs)
        captured_traj_ctx.append(ctx)
        return ctx

    monkeypatch.setattr(pkg_sim, "build_packaging_scene", _fake_build_scene)
    monkeypatch.setattr(pkg_sim, "init_showcase_robot", _fake_init_robot)
    monkeypatch.setattr(pkg_sim, "hold_robot_home", lambda *_a, **_kw: None)
    monkeypatch.setattr(pkg_sim, "prepare_packaging_cycle", lambda *_a, **_kw: None)
    monkeypatch.setattr(pkg_sim, "trajectory_context", _spy_traj_ctx)
    monkeypatch.setattr(pkg_sim, "compile_cartesian_program_to_joint_stream", lambda prog, _ctx: prog)
    monkeypatch.setattr(manip_commands, "build_packaging_backends", lambda *_a, **_kw: (object(), object()))
    monkeypatch.setattr(check_mod, "create_safety_gate", _fake_create_gate)

    options = pkg_sim.PackagingSimulationOptions(calibration=cal_path, executor="servo_cartesian")
    rc = pkg_sim._run_packaging_sim_body(
        options,
        config,
        robot_urdf_path=cal_urdf,
        calibration_sha256=expected_sha,
        kinematics_yaml_path=cal_yaml_path,
    )
    out = capsys.readouterr().out
    assert rc == 1  # stubbed check_trajectory returns passed=False
    assert f"calibration={cal_yaml_path} sha256={expected_sha[:12]}" in out
    assert captured["scene_urdf_path"] == str(cal_urdf)
    assert captured["init_yaml_path"] == cal_yaml_path
    assert captured["init_cal_sha256"] == expected_sha
    assert captured_traj_ctx[0].kinematics_yaml_path == cal_yaml_path
    assert captured["gate_cal_sha256"] == [expected_sha]

    # Direct callers leaving calibration_sha256=None fall back to the NOMINAL hash.
    nominal_ctx = _fake_init_robot(
        SimpleNamespace(_ufactory_model_path=str(base_urdf)),
        layout,
        SimpleNamespace(),
        kinematics_yaml_path=None,
        calibration_sha256=None,
    )
    pkg_sim.run_pick_place_cycle(
        SimpleNamespace(),
        SimpleNamespace(_ufactory_model_path=str(base_urdf)),
        SimpleNamespace(),
        layout,
        ctx=nominal_ctx,
        robot_key=config.robot.key,
        executor="servo_cartesian",
        runtime_config=config,
    )
    expected_nominal = hashlib.sha256(f"NOMINAL:{config.robot.key}".encode()).hexdigest()
    assert captured["gate_cal_sha256"] == [expected_sha, expected_nominal]

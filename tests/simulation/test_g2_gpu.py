"""Representative G2 GPU acceptance: manipulation, faults, RL and dynamic demos."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

PICK_CASES = [
    ("xarm6", "servo_cartesian", 10, 10),
    ("xarm6", "servo_cartesian", 90, 100),
    ("xarm6", "servo_j", 50, 50),
    ("uf850", "servo_j", 50, 50),
]
PACKAGING_CASES = [
    ("xarm6", "servo_cartesian", 2),
]


def _paths(base_dir: Path, suite: str, name: str):
    directory = base_dir / suite
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{name}.csv", directory / f"{name}.json", directory / f"{name}.trajectory_check.json"


@pytest.mark.integration
@pytest.mark.parametrize("robot,executor,speed,force", PICK_CASES)
def test_pick_place_timing_matrix(robot, executor, speed, force, tmp_path):
    _pick_case(robot, speed, force, executor, tmp_path=tmp_path)


def _pick_case(robot, speed, force, executor, *, tmp_path: Path, fault=None, monkeypatch=None):
    import genesis as gs

    from ufactory.cli.pick_place import _backends, _build_ik_scene, _build_program, _home_xyz_m
    from ufactory.config import load_runtime_config
    from ufactory.safety.statistics import compute_motion_statistics
    from ufactory.simulation import GenesisRuntimeManager
    from ufactory.trajectory.g2_confirmation import prepare_g2_program
    from ufactory.trajectory.ik import compile_cartesian_program_to_joint_stream
    from ufactory.trajectory.sim_executor import replay_sim
    from ufactory.trajectory.trajectory_check import create_safety_gate

    config = load_runtime_config(
        robot, overrides={"simulation.g2.speed_percent": speed, "simulation.g2.force_percent": force}
    )
    name = f"{robot}_{executor}_s{speed}_f{force}" + (f"_{fault}" if fault else "")
    csv, report_path, check_path = _paths(tmp_path, "faults" if fault else "pick-matrix", name)
    with GenesisRuntimeManager(config.simulation):
        assert str(gs.device).startswith("cuda")
        ctx = _build_ik_scene(config, calibration=None, calibrated_g2=True)
        cartesian_program = prepare_g2_program(
            _build_program(config, q_home=ctx.home_qpos[ctx.arm_dof_idx]), config.simulation.g2
        )
        program = (
            compile_cartesian_program_to_joint_stream(cartesian_program, ctx)
            if executor == "servo_j"
            else cartesian_program
        )
        kinematics, collision = _backends(config, Path(ctx.robot_urdf_path), calibrated_g2=True)
        q_home_arm = np.asarray(ctx.home_qpos, dtype=np.float64)[list(ctx.arm_dof_idx)]
        offset_m = np.asarray(kinematics.forward(q_home_arm), dtype=np.float64)[:3] - _home_xyz_m(config)
        assert np.linalg.norm(offset_m) <= 1e-5, offset_m
        gate = create_safety_gate(
            config,
            kinematics=kinematics,
            collision=collision,
            urdf_path=ctx.robot_urdf_path,
            calibration_sha256="0" * 64,
            scene_sha256=hashlib.sha256(json.dumps(asdict(config.simulation), sort_keys=True).encode()).hexdigest(),
        )
        cart_timeline, cart_violations = gate._build_timeline(cartesian_program)
        assert cart_timeline is not None and not cart_violations, cart_violations
        cart_stats = compute_motion_statistics(cart_timeline.q_rad, cart_timeline.xyz_m, rate_hz=cartesian_program.rate)
        assert cart_stats.max_cartesian_acceleration_m_s2 <= config.motion.cartesian_acceleration_m_s2 * 1.001 + 1e-12
        check_report = gate.check_trajectory(program, executor=executor)
        check_path.write_text(json.dumps(check_report.to_dict(), indent=2) + "\n")
        assert check_report.passed, check_path
        gate.approve_simulation(program, check_report)
        if fault == "no-contact":
            ctx.obj.set_pos(ctx.obj.get_pos().new_tensor([[2, 2, 0.5]]), zero_velocity=True)
        elif fault == "blocked-release":
            original = ctx.g2_controller.command

            def command(position, speed=50, force=50):
                if position == 84 and ctx.g2_controller.controller.position_mm < 84:
                    return
                original(position, speed, force)

            monkeypatch.setattr(ctx.g2_controller, "command", command)
        report = replay_sim(program, ctx, csv_path=csv, sim_report_path=report_path)
        if fault:
            expected = "grip" if fault == "no-contact" else "release"
            assert not report.completed and report.timeout_phase == expected, report_path
            assert report.records[-1]["phase"] == expected
            forbidden = (
                {"lift", "transit", "retreat", "return-home"} if expected == "grip" else {"retreat", "return-home"}
            )
            assert not forbidden.intersection(phase.label for phase in report.phases)
            assert report.metric_settle_ticks == 0
        else:
            assert report.completed and report.timing_passed, report_path
            assert report.transport_passed, (report_path, report.acceptance["failed_checks"])
            assert all(item["next_action_delay_s"] == 0.02 for item in report.confirmations.values())


@pytest.mark.integration
@pytest.mark.parametrize(("executor", "fault"), [("servo_cartesian", "no-contact"), ("servo_j", "blocked-release")])
def test_pick_place_timeout_stops_following_motion(executor, fault, monkeypatch, tmp_path):
    _pick_case("xarm6", 50, 50, executor, tmp_path=tmp_path, fault=fault, monkeypatch=monkeypatch)


@pytest.mark.integration
@pytest.mark.parametrize("robot,executor,cycles", PACKAGING_CASES)
def test_packaging_timing_and_cycle_reset(robot, executor, cycles, tmp_path):
    import genesis as gs

    from ufactory.config import load_runtime_config
    from ufactory.manipulation.packaging.scene import build_packaging_scene
    from ufactory.manipulation.packaging.simulation import (
        SETTLE_STEPS,
        hold_robot_home,
        init_showcase_robot,
        prepare_packaging_cycle,
        run_pick_place_cycle,
    )
    from ufactory.simulation import GenesisRuntimeManager

    config = load_runtime_config(robot, task="packaging_showcase")
    with GenesisRuntimeManager(config.simulation):
        assert str(gs.device).startswith("cuda")
        scene, arm, block, layout = build_packaging_scene(show_viewer=False, runtime_config=config)
        ctx = init_showcase_robot(arm, layout, scene, runtime_config=config)
        hold_robot_home(arm, scene, ctx, steps=SETTLE_STEPS)
        for cycle in range(cycles):
            csv, report_path, check_path = _paths(tmp_path, "pack-matrix", f"{robot}_{executor}_cycle{cycle + 1}")
            prepare_packaging_cycle(scene, arm, block, layout, ctx)
            report = run_pick_place_cycle(
                scene,
                arm,
                block,
                layout,
                ctx=ctx,
                executor=executor,
                runtime_config=config,
                csv_path=csv,
                sim_report_path=report_path,
                check_report_path=check_path,
            )
            assert report.completed and report.timing_passed, report_path
            assert report.transport_passed, (report_path, report.acceptance["failed_checks"])
            assert report.confirmations["release"]["next_phase"] == "post-release-settle"
            assert report.confirmations["release"]["next_action_delay_s"] == 0.02
            assert any(phase.label == "post-release-settle" and phase.ticks >= 2 for phase in report.phases)


@pytest.mark.integration
def test_dynamic_demo_opens_and_closes_without_teleport(monkeypatch, tmp_path):
    import genesis as gs

    from ufactory.robots.paths import robot_visual_glb_urdf
    from ufactory.robots.registry import get_robot_profile
    from ufactory.simulation import GenesisRuntimeManager
    from ufactory.visualization.robot_viewer import run_glb_viewer

    devices: list[str] = []
    orig_enter = GenesisRuntimeManager.__enter__

    def spy_enter(self):
        entered = orig_enter(self)
        devices.append(str(gs.device))
        return entered

    monkeypatch.setattr(GenesisRuntimeManager, "__enter__", spy_enter)
    result = run_glb_viewer(
        get_robot_profile("xarm6"),
        robot_visual_glb_urdf("xarm6", with_gripper_g2=True),
        headless=True,
        gripper_demo=True,
    )
    assert devices and all(dev.startswith("cuda") for dev in devices)
    assert not GenesisRuntimeManager.is_active()
    directory = tmp_path / "viewers"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "xarm6.json").write_text(json.dumps(result, indent=2) + "\n")
    assert result["ticks"] >= 100
    assert 0.0 < result["max_step_delta_mm"] <= 5.0
    assert result["min_gap_mm"] <= 1
    assert result["max_gap_mm"] >= 83
    assert abs(result["final_gap_mm"] - 84) <= 1

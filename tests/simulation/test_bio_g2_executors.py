"""Bio G2 executor selection, online IK continuity, validation, and failure reports."""

from __future__ import annotations

import csv
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.trajectory import bio_g2_replay as replay


@pytest.fixture
def ik_sim():
    sim = object.__new__(replay.XArm6BioG2PickPlaceSimulation)
    sim.frames = replay.BioG2TaskFrames.load()
    sim.runtime = sim.frames.runtime
    sim.arm_joint_names = sim.runtime.arm.joint_names
    sim.arm_dof_idx = list(range(6))
    sim.arm_limits = replay.arm_joint_limits()
    sim.last_arm_q = np.asarray(replay.XARM6_DEFAULT_QPOS)
    sim.max_ik_position_error_m = sim.max_ik_rotation_error_rad = 0.0
    sim.ik_total_ms = 0.0
    sim.ik_calls = 0
    sim.adapter = SimpleNamespace(indices=[6, 7])
    sim.controller = SimpleNamespace(reference_q_m=0.02)
    sim.flange_link = SimpleNamespace(get_pos=lambda: np.zeros(3), get_quat=lambda: replay.DOWN_QUAT_WXYZ)
    sim.measured_pose = lambda: {"flange_position_error_mm": 0, "flange_rotation_error_rad": 0}
    sim.joint_rows = []
    sim.last_environment_contacts = {"robot_table_contacts": 0, "robot_nest_contacts": 0}
    return sim


def _stub_bio_g2_collision(monkeypatch: pytest.MonkeyPatch) -> None:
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


@pytest.mark.parametrize("executor", replay.EXECUTORS)
def test_cli_passes_selected_executor(monkeypatch, executor, tmp_path):
    pytest.importorskip("mujoco")
    from ufactory.cli import pick_place

    _stub_bio_g2_collision(monkeypatch)
    calls = []
    report_path = tmp_path / "trajectory_check.json"
    sim_report_path = tmp_path / "sim_report.json"

    def run(**kwargs):
        calls.append(kwargs)
        return {"passed": True, "metrics": {"place_xy_error_mm": 0.4, "home_return_error_mm": 0.1}}

    monkeypatch.setattr(replay, "run_bio_g2_pick_place", run)
    override_yaml = tmp_path / "substeps_8.yaml"
    override_yaml.write_text("format_version: 1\nsimulation:\n  substeps: 8\n", encoding="utf-8")
    assert (
        pick_place.main(
            [
                "--robot",
                "xarm6",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sim",
                "--executor",
                executor,
                "--config",
                str(override_yaml),
                "--visual",
                "--csv",
                str(tmp_path / "samples.csv"),
                "--report",
                str(report_path),
                "--sim-report",
                str(sim_report_path),
            ]
        )
        == 0
    )
    assert calls[0]["executor"] == executor
    assert calls[0]["substeps"] == 8
    assert calls[0]["headless"] is False
    assert calls[0]["summary_path"] == sim_report_path
    check_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert check_report["passed"] is True
    sim_summary = json.loads(sim_report_path.read_text(encoding="utf-8"))
    assert sim_summary["checked_program_sha256"] == check_report["program_sha256"]


def test_cli_bio_g2_sim_report_does_not_fall_back_to_trajectory_check_report(monkeypatch, tmp_path):
    pytest.importorskip("mujoco")
    from ufactory.cli import pick_place

    _stub_bio_g2_collision(monkeypatch)
    calls = []
    report_path = tmp_path / "trajectory_check_only.json"

    def run(**kwargs):
        calls.append(kwargs)
        return {"passed": True, "metrics": {"place_xy_error_mm": 0.4, "home_return_error_mm": 0.1}}

    monkeypatch.setattr(replay, "run_bio_g2_pick_place", run)
    rc = pick_place.main(
        [
            "--robot",
            "xarm6",
            "--gripper",
            "bio_gripper_g2",
            "--mode",
            "sim",
            "--report",
            str(report_path),
        ]
    )
    assert rc == 0
    assert len(calls) == 1
    assert calls[0]["summary_path"] is None
    check_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert check_report["passed"] is True
    assert "program_sha256" in check_report
    assert "metrics" not in check_report


def test_bio_g2_sim_requires_mujoco(monkeypatch):
    from ufactory.cli import pick_place

    monkeypatch.setitem(sys.modules, "mujoco", None)
    with pytest.raises(RuntimeError, match=r"MuJoCo is required.*pip install ufactory-genesis"):
        pick_place.main(
            [
                "--robot",
                "xarm6",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sim",
            ]
        )


@pytest.mark.parametrize("executor", replay.EXECUTORS)
def test_cli_safety_gate_rejects_unreachable_and_colliding_targets_fail_closed(monkeypatch, executor, tmp_path):
    pytest.importorskip("mujoco")
    from ufactory.cli import pick_place

    orig_sample = replay.sample_cartesian_trajectory

    def unreachable(*args, **kwargs):
        ticks = orig_sample(*args, **kwargs)
        ticks[20]["target_grasp_xyz"] = np.array([10.0, 0.0, 1.0])
        return ticks

    monkeypatch.setattr(replay, "sample_cartesian_trajectory", unreachable)
    monkeypatch.setattr(
        replay,
        "run_bio_g2_pick_place",
        lambda **_kw: pytest.fail("SafetyGate must reject unsafe Bio G2 trajectory before execution"),
    )
    report_path = tmp_path / "rejected_trajectory_check.json"
    sim_report_path = tmp_path / "must_not_exist.json"
    rc = pick_place.main(
        [
            "--robot",
            "xarm6",
            "--gripper",
            "bio_gripper_g2",
            "--mode",
            "sim",
            "--executor",
            executor,
            "--report",
            str(report_path),
            "--sim-report",
            str(sim_report_path),
        ]
    )
    assert rc == 1
    assert not sim_report_path.exists()
    check_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert check_report["passed"] is False
    assert check_report["violations"]

    def table_collision(*args, **kwargs):
        ticks = orig_sample(*args, **kwargs)
        ticks[20]["target_grasp_xyz"] = np.array([0.38, 0.0, 0.405])
        return ticks

    monkeypatch.setattr(replay, "sample_cartesian_trajectory", table_collision)
    collision_report = tmp_path / "collision_trajectory_check.json"
    rc2 = pick_place.main(
        [
            "--robot",
            "xarm6",
            "--gripper",
            "bio_gripper_g2",
            "--mode",
            "sim",
            "--executor",
            executor,
            "--report",
            str(collision_report),
        ]
    )
    assert rc2 == 1
    col_check = json.loads(collision_report.read_text(encoding="utf-8"))
    assert col_check["passed"] is False
    assert any(v["type"] in {"environment_collision", "z_min", "clearance"} for v in col_check["violations"]), (
        col_check["violations"]
    )


def test_python_and_parser_default_to_servo_cartesian(monkeypatch):
    import inspect

    from ufactory.cli import pick_place

    for entry in (replay.run_bio_g2_pick_place, replay.XArm6BioG2PickPlaceSimulation):
        assert inspect.signature(entry).parameters["executor"].default == "servo_cartesian"
        assert inspect.signature(entry).parameters["robot"].default == "xarm6"

    with pytest.raises(SystemExit):
        pick_place.main(["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim", "--executor", "unknown"])
    with pytest.raises(ValueError, match="executor"):
        replay.run_bio_g2_pick_place(executor="unknown")

    pytest.importorskip("mujoco")
    _stub_bio_g2_collision(monkeypatch)
    seen: list[str] = []
    monkeypatch.setattr(
        replay,
        "run_bio_g2_pick_place",
        lambda **kwargs: seen.append(kwargs["executor"]) or {"passed": True, "metrics": {}},
    )
    assert pick_place.main(["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim"]) == 0
    assert (
        pick_place.main(
            [
                "--robot",
                "xarm6",
                "--gripper",
                "bio_gripper_g2",
                "--mode",
                "sim",
                "--executor",
                "servo_cartesian",
            ]
        )
        == 0
    )
    assert seen == ["servo_cartesian", "servo_cartesian"]


@pytest.mark.parametrize("executor", replay.EXECUTORS)
def test_preparation_and_stream_match_centered_joint_velocities(ik_sim, executor):
    calls = []
    events = []
    ik_sim.executor = executor
    ik_sim.transport_speed_mm_s = 250.0

    def solve(xyz, seed_q, grasp_quat):
        calls.append((np.asarray(xyz).copy(), seed_q.copy()))
        # A nonlinear, deterministic IK surrogate exposes incorrect velocity differences.
        return np.r_[np.asarray(xyz) ** 2, np.sin(xyz)]

    ik_sim.solve_arm_ik = solve

    def reset(q, initial_gap_mm):
        assert initial_gap_mm == 150.0
        events.append("reset")
        ik_sim._joint_stream = ik_sim._new_joint_stream(q)

    ik_sim.reset = reset
    ik_sim.start_viewer = lambda: events.append("viewer")
    ticks = ik_sim.prepare(replay.default_phases())
    prepared_calls = len(calls)
    moving_count = sum(not tick["stationary"] for tick in ticks)
    assert prepared_calls == (1 if executor == "servo_cartesian" else moving_count + 1)
    assert events == ["reset", "viewer"]
    assert all("target_arm_q" not in tick for tick in ticks)
    actual = []
    for idx, tick in enumerate(ticks):
        if executor == "servo_cartesian":
            actual.append(ik_sim._joint_stream.targets(tick, ticks[idx + 1] if idx + 1 < len(ticks) else None))
        else:
            actual.append(ik_sim.joint_targets[idx])
    assert len(calls) == moving_count + 1
    for (_, seed), (previous_xyz, _) in zip(calls[1:], calls, strict=False):
        np.testing.assert_array_equal(seed, np.r_[previous_xyz**2, np.sin(previous_xyz)])
    previous = ik_sim.home_arm_q
    for block in sorted({tick["motion_block"] for tick in ticks}):
        indices = [idx for idx, tick in enumerate(ticks) if tick["motion_block"] == block]
        q = np.array([actual[idx][0] for idx in indices])
        expected = np.gradient(np.vstack((previous, q)), replay.DT, axis=0)[1:]
        expected[[0, -1]] = 0
        np.testing.assert_allclose([actual[idx][1] for idx in indices], expected, atol=1e-14)
        previous = q[-1]


def test_runtime_ik_precedes_physics_and_prefetches_only_one_sample(ik_sim, monkeypatch):
    calls = []
    ik_sim.executor, ik_sim.headless, ik_sim.time_s = "servo_cartesian", True, 0.0
    home_q = np.zeros(6)
    ticks = replay.sample_cartesian_trajectory(replay.default_phases())
    for idx, tick in enumerate(ticks):
        tick["target_index"] = idx

    def solve(xyz, seed_q, grasp_quat):
        calls.append(("ik", np.asarray(xyz).copy(), seed_q.copy()))
        ik_sim.ik_total_ms += 1.0
        ik_sim.ik_calls += 1
        return np.r_[np.asarray(xyz) - replay.HOME_GRASP_POS, [0, 0, 0]]

    ik_sim.solve_arm_ik = solve
    ik_sim._joint_stream = ik_sim._new_joint_stream(home_q)
    ik_sim.control_arm = lambda q, dq: calls.append(("arm", q.copy(), dq.copy()))
    ik_sim.scene = SimpleNamespace(step=lambda **kwargs: calls.append(("physics",)))
    ik_sim.controller = SimpleNamespace(
        position_mm=150.0,
        command=lambda **kwargs: None,
        apply=lambda dt: None,
        telemetry=lambda: {},
    )
    ik_sim.adapter = SimpleNamespace(
        drive_force=lambda: (0.0, 0.0), position_resets=1, positions=lambda: np.zeros(8), indices=[6, 7]
    )
    ik_sim.gripper_poses = lambda: (np.zeros((3, 3)), np.tile(replay.DOWN_QUAT_WXYZ, (3, 1)))
    ik_sim.contact_telemetry = lambda quat: (0, 0, 0)
    ik_sim.reagent_kit = SimpleNamespace(get_pos=lambda: np.zeros(3), get_quat=lambda: np.array([1, 0, 0, 0]))
    ik_sim.gripping_planes = []
    monkeypatch.setattr(replay, "signed_plate_gaps_mm", lambda *args: (32, 32))

    first = ik_sim.step(ticks[0], 200, 50, next_tick=ticks[1])
    assert [call[0] for call in calls] == ["ik", "ik", "arm", "physics"]
    assert first["executor"] == "servo_cartesian"
    assert first["ik_solve_count"] == 2
    assert first["ik_ms"] == 2.0
    np.testing.assert_array_equal(calls[2][2], 0.0)
    second = ik_sim.step(ticks[1], 200, 50, next_tick=ticks[2])
    assert second["ik_solve_count"] == 1
    assert np.linalg.norm(calls[-2][2]) > 0
    assert ik_sim._joint_stream.pending_tick is ticks[2]

    ik_sim.executor = "servo_j"
    ik_sim.joint_targets = [(np.zeros(6), np.zeros(6))] * len(ticks)
    third = ik_sim.step(ticks[2], 200, 50)
    assert third["ik_solve_count"] == 0
    assert third["ik_ms"] == 0.0


def test_ik_converts_world_tcp_to_flange_with_explicit_seed(ik_sim):
    target = np.array([0.38, -0.12, 0.44])
    seed = np.linspace(0, 0.05, 6)
    solution = np.r_[seed, 0.02, -0.02]

    def inverse(**kwargs):
        expected = ik_sim.frames.tcp_to_flange(replay.pose_matrix(target, replay.DOWN_QUAT_WXYZ))
        xyz, quat = replay.pose_components(expected)
        np.testing.assert_array_equal(kwargs["pos"], xyz)
        np.testing.assert_array_equal(kwargs["quat"], quat)
        assert kwargs["link"] is ik_sim.flange_link
        np.testing.assert_array_equal(kwargs["init_qpos"], solution)
        assert kwargs["respect_joint_limit"] is True
        assert kwargs["pos_tol"] == 1e-5
        assert kwargs["rot_tol"] == 1e-4
        return solution, np.zeros(6)

    ik_sim.robot = SimpleNamespace(n_dofs=8, inverse_kinematics=inverse)
    np.testing.assert_array_equal(ik_sim.solve_arm_ik(target, seed), seed)
    np.testing.assert_array_equal(ik_sim.last_arm_q, seed)
    assert ik_sim.ik_calls == 1


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("field", ["target", "seed", "solution", "residual", "gripper"])
def test_ik_rejects_nonfinite_inputs_and_results(ik_sim, bad, field):
    target, seed, solution, residual = np.zeros(3), np.zeros(6), np.zeros(8), np.zeros(6)
    values = {"target": target, "seed": seed, "solution": solution, "residual": residual}
    if field == "gripper":
        ik_sim.controller.reference_q_m = bad
    else:
        values[field][0] = bad
    ik_sim.robot = SimpleNamespace(n_dofs=8, inverse_kinematics=lambda **kwargs: (solution, residual))
    with pytest.raises((RuntimeError, ValueError), match="IK failed"):
        ik_sim.solve_arm_ik(target, seed)
    assert ik_sim.ik_calls == 1
    np.testing.assert_array_equal(ik_sim.last_arm_q, replay.XARM6_DEFAULT_QPOS)


@pytest.mark.parametrize("joint", range(6))
@pytest.mark.parametrize("bound,offset", [(0, -1e-6), (1, 1e-6)])
def test_ik_rejects_urdf_joint_limit_violations(ik_sim, joint, bound, offset):
    solution = np.zeros(8)
    solution[joint] = ik_sim.arm_limits[joint, bound] + offset
    ik_sim.robot = SimpleNamespace(n_dofs=8, inverse_kinematics=lambda **kwargs: (solution, np.zeros(6)))
    with pytest.raises(ValueError, match=f"{replay.ARM_JOINT_NAMES[joint]} position"):
        ik_sim.solve_arm_ik(replay.HOME_GRASP_POS)


def test_joint_velocity_failure_reports_lookahead_target_and_prevents_motion():
    ticks = replay.sample_cartesian_trajectory(replay.default_phases())
    seeds = []

    def solve(xyz, seed_q, grasp_quat):
        seeds.append(seed_q.copy())
        return seed_q + (0.001 if len(seeds) == 1 else 0.1)

    stream = replay._JointTargetStream(solve, np.zeros(6), replay.arm_joint_limits()[:, 2])
    with pytest.raises(replay.IKExecutionError, match="target velocity") as exc:
        stream.targets(ticks[0], ticks[1])
    assert exc.value.report["lookahead"] is True
    assert exc.value.report["phase_step"] == 1
    assert exc.value.report["target_grasp_xyz_m"] == ticks[1]["target_grasp_xyz"].tolist()
    np.testing.assert_array_equal(stream.previous_q, 0.0)


@pytest.mark.parametrize("stage", ["preparation", "execution"])
def test_ik_failure_preserves_csv_and_structured_json(monkeypatch, tmp_path, stage):
    tick = {"phase": "transit", "phase_step": 4, "target_grasp_xyz": [0.38, 0.12, float("nan")]}
    failure = replay.IKExecutionError(tick, "unreachable target")
    sim = SimpleNamespace(
        executor="servo_cartesian",
        ik_total_ms=0.0,
        ik_calls=0,
        max_ik_position_error_m=0.0,
        max_ik_rotation_error_rad=0.0,
        parameters=replay.ServoParameters(),
        initial_pose=None,
        frames=replay.BioG2TaskFrames.load(),
        cartesian_targets=[],
        joint_targets=[],
        joint_rows=[],
    )
    sim.runtime, sim.arm_joint_names = sim.frames.runtime, sim.frames.runtime.arm.joint_names

    def prepare(phases):
        sim.ik_total_ms += 2
        sim.ik_calls += 1
        if stage == "preparation":
            raise failure
        return []

    def execute(*args):
        yield {
            "phase": "pregrasp",
            "time_s": 0.02,
            "gap_mm": 150,
            "kit_x_mm": 380,
            "kit_y_mm": -120,
            "kit_z_mm": 437,
            "left_normal_n": 0,
            "right_normal_n": 0,
            "compute_ms": 21,
            "ee_error_mm": 0.2,
            "ee_rotation_error_rad": 0.001,
            "ik_ms": 1.0,
            "executor": "servo_cartesian",
        }
        sim.ik_total_ms += 3
        sim.ik_calls += 1
        raise failure

    sim.prepare = prepare
    monkeypatch.setattr(replay, "BioG2PickPlaceSimulation", lambda **kwargs: sim)
    monkeypatch.setattr(replay, "execute_trajectory", execute)
    monkeypatch.setattr(replay, "build_microplate", lambda: {})
    csv_path, report_path = tmp_path / "samples.csv", tmp_path / "report.json"
    report = replay.run_bio_g2_pick_place(executor="servo_cartesian", csv_path=csv_path, summary_path=report_path)
    saved = json.loads(report_path.read_text(), parse_constant=lambda value: pytest.fail(f"Invalid JSON {value}"))
    assert saved == report
    assert report["passed"] is False
    assert report["checks"] == {"ik_solution_valid": False}
    assert report["failure_details"]["stage"] == stage
    assert report["failure_details"]["phase"] == "transit"
    assert report["failure_details"]["target_grasp_xyz_m"][-1] is None
    assert report["preparation_ik_calls"] == 1
    assert report["runtime_ik_calls"] == (1 if stage == "execution" else 0)
    with csv_path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (1 if stage == "execution" else 0)
    assert report["metrics"]["sample_count"] == len(rows)
    assert report["steps_over_20ms"] == len(rows)


@pytest.mark.parametrize("executor", replay.EXECUTORS)
def test_substep_comparison_requires_same_executor_and_accepts_legacy_servo_j(executor):
    first = {"substeps": 2, "executor": executor}
    second = {"substeps": 8, "executor": "servo_cartesian" if executor == "servo_j" else "servo_j"}
    with pytest.raises(ValueError, match="executor"):
        replay.compare_substeps(first, second)
    first.pop("executor")
    second["executor"] = "servo_cartesian"
    with pytest.raises(ValueError, match="executor"):
        replay.compare_substeps(first, second)


def test_bio_g2_replay_consumes_approved_program_with_identical_metadata(monkeypatch, tmp_path):
    pytest.importorskip("mujoco")
    from dataclasses import replace

    from ufactory.config import load_runtime_config
    from ufactory.manipulation.commands import build_arm_controller
    from ufactory.simulation.bio_g2_collision import BioG2WorkstationCollisionBackend
    from ufactory.simulation.bio_g2_controller import BioGripperG2Controller
    from ufactory.simulation.bio_g2_model import gap_to_q, q_to_gap
    from ufactory.simulation.bio_g2_workstation import BioG2TaskFrames
    from ufactory.trajectory.execution import execute_sim
    from ufactory.trajectory.segments import Program
    from ufactory.trajectory.sim_executor import replay_sim
    from ufactory.trajectory.trajectory_check import create_safety_gate

    frames = BioG2TaskFrames.load("xarm6")
    safety_config = replay.bio_g2_safety_config(load_runtime_config("xarm6", gripper="bio_gripper_g2"))
    kinematics = build_arm_controller(safety_config, frames.urdf_path)
    collision = BioG2WorkstationCollisionBackend(frames)
    gate = create_safety_gate(
        safety_config,
        kinematics=kinematics,
        collision=collision,
        calibration_sha256="",
        scene_sha256="bio-test-scene",
        urdf_path=frames.urdf_path,
    )
    base_program = replay.build_bio_g2_program(frames, replay.default_phases(), kinematics=kinematics)

    def _with_gripper_gaps(prog: Program, grip_mm: float, release_mm: float) -> Program:
        segments = []
        current_m = 0.150
        for seg in prog.segments:
            if seg.kind == "gripper" and seg.label == "grip":
                target_m = grip_mm / 1000.0
                segments.append(
                    replace(
                        seg,
                        gap_start=current_m,
                        gap_end=target_m,
                        gap_samples=np.full((seg.samples_count, 1), target_m, dtype=np.float64),
                    )
                )
                current_m = target_m
            elif seg.kind == "gripper" and seg.label == "release":
                target_m = release_mm / 1000.0
                segments.append(
                    replace(
                        seg,
                        gap_start=current_m,
                        gap_end=target_m,
                        gap_samples=np.full((seg.samples_count, 1), target_m, dtype=np.float64),
                    )
                )
                current_m = target_m
            else:
                segments.append(seg)
        return Program(segments=segments, rate=prog.rate, robot_key=prog.robot_key, metadata=dict(prog.metadata))

    prog_a = _with_gripper_gaps(base_program, grip_mm=75.0, release_mm=145.0)
    prog_b = _with_gripper_gaps(base_program, grip_mm=92.0, release_mm=138.0)
    assert prog_a.metadata == prog_b.metadata

    class _FakeFingerAdapter:
        def __init__(self) -> None:
            self.q_m = gap_to_q(150.0)
            self.indices = [6, 7]
            self.position_resets = 0

        def state(self) -> tuple[float, float, float, float]:
            return (self.q_m, 0.0, -self.q_m, 0.0)

        def set_force_limit(self, _limit_n: float) -> None:
            return None

        def servo(self, position_m: float, _velocity_m_s: float) -> None:
            self.q_m = float(position_m)

        def initialize(self, q_m: float) -> None:
            self.q_m = float(q_m)

        def drive_force(self) -> tuple[float, float]:
            return (0.0, 0.0)

        def positions(self) -> np.ndarray:
            out = np.zeros(8, dtype=np.float64)
            out[self.indices] = [self.q_m, -self.q_m]
            return out

    real_sim_cls = replay.BioG2PickPlaceSimulation

    class _FastSimDouble:
        def __init__(self, **_kwargs) -> None:
            self.frames = frames
            self.runtime = frames.runtime
            self.arm_joint_names = self.runtime.arm.joint_names
            self.arm_dof_idx = list(range(6))
            self.last_environment_contacts = {"robot_table_contacts": 0, "robot_nest_contacts": 0}
            self.executor = "servo_cartesian"
            self.substeps = 8
            self.transport_speed_mm_s = replay.DEFAULT_TRANSPORT_SPEED_MM_S
            self.arm_controller = kinematics
            self.arm_limits = replay.arm_joint_limits("xarm6")
            self.ik_total_ms = 0.0
            self.ik_calls = 0
            self.max_ik_position_error_m = 0.0
            self.max_ik_rotation_error_rad = 0.0
            self.parameters = replay.ServoParameters()
            self.adapter = _FakeFingerAdapter()
            self.controller = BioGripperG2Controller(self.adapter, self.parameters)
            self.initial_pose = {"flange_position_error_mm": 0.0, "flange_rotation_error_rad": 0.0}
            self.cartesian_targets = []
            self.joint_targets = []
            self.joint_rows = []
            self.time_s = 0.0
            self.headless = True
            self.scene = SimpleNamespace(step=lambda **_kw: None)
            self.flange_link = SimpleNamespace(get_pos=lambda: np.zeros(3), get_quat=lambda: replay.DOWN_QUAT_WXYZ)
            self.reagent_kit = SimpleNamespace(
                get_pos=lambda: np.array([replay.PLACE_XY[0], replay.PLACE_XY[1], replay.reagent_kit_rest_z()]),
                get_quat=lambda: np.array([1.0, 0.0, 0.0, 0.0]),
            )
            self.gripping_planes = []
            self.home_arm_q = np.asarray(self.runtime.arm.default_qpos, dtype=np.float64)
            self._grip_steps = 0

        def _solve_home(self) -> None:
            self.ik_calls += 1

        def reset(self, home_arm_q: np.ndarray, initial_gap_mm: float = 150.0) -> None:
            self.home_arm_q = np.asarray(home_arm_q, dtype=np.float64).copy()
            self._joint_stream = self._new_joint_stream(self.home_arm_q)
            self.controller.reset(initial_gap_mm)
            self._grip_steps = 0

        def prepare(self, phases=None, *, program=None):
            return real_sim_cls.prepare(self, phases, program=program)

        def measured_pose(self) -> dict:
            return {"flange_position_error_mm": 0.0, "flange_rotation_error_rad": 0.0}

        def require_home_pose(self, _pose: dict, _stage: str) -> None:
            return None

        def start_viewer(self) -> None:
            return None

        def _new_joint_stream(self, home_q: np.ndarray):
            return SimpleNamespace(targets=lambda _t, _nt=None: (home_q.copy(), np.zeros_like(home_q)))

        def control_arm(self, _q, _dq) -> None:
            return None

        def gripper_poses(self):
            return np.zeros((3, 3), dtype=np.float64), np.tile(replay.DOWN_QUAT_WXYZ, (3, 1))

        def contact_telemetry(self, _quat):
            if self._grip_steps >= 3:
                return (18.0, 18.0, 0)
            return (0.0, 0.0, 0)

        def step(self, tick: dict, speed_mm_s: float, force_percent: float, *, next_tick=None) -> dict:
            if tick["phase"] == "grip":
                self._grip_steps += 1
            monkeypatch_gap = q_to_gap(self.adapter.q_m)
            tick_with_target = dict(tick)
            row = real_sim_cls.step(
                self, tick_with_target, speed_mm_s=speed_mm_s, force_percent=force_percent, next_tick=next_tick
            )
            row["gap_mm"] = monkeypatch_gap
            row["measured_gap_mm"] = monkeypatch_gap
            row["kit_x_mm"] = replay.PLACE_XY[0] * 1000.0
            row["kit_y_mm"] = replay.PLACE_XY[1] * 1000.0
            row["kit_z_mm"] = replay.reagent_kit_rest_z() * 1000.0
            row["ee_error_mm"] = 0.0
            row["left_gap_mm"] = 10.0
            row["right_gap_mm"] = 10.0
            row["gap_difference_mm"] = 0.0
            return row

        def close(self) -> None:
            return None

    monkeypatch.setattr(replay, "BioG2PickPlaceSimulation", _FastSimDouble)
    monkeypatch.setattr(replay, "build_combo_model", lambda _r: {})
    monkeypatch.setattr(replay, "build_microplate", lambda: {"sha256": "plate"})
    monkeypatch.setattr(replay, "signed_plate_gaps_mm", lambda *_a: (10.0, 10.0))
    monkeypatch.setattr(
        replay,
        "evaluate_run",
        lambda rows, **_kw: {"passed": True, "checks": {"ok": True}, "metrics": {"sample_count": len(rows)}},
    )
    monkeypatch.setattr(replay, "save_trajectory_artifacts", lambda *_a: {})
    monkeypatch.setattr(
        replay,
        "default_phases",
        lambda *_a, **_kw: pytest.fail("replay_bio_g2 must not regenerate default_phases when given approved Program"),
    )

    seen: dict[str, tuple[float, float]] = {}
    for label, prog, expected_grip, expected_release in (
        ("a", prog_a, 75.0, 145.0),
        ("b", prog_b, 92.0, 138.0),
    ):
        check_report = gate.check_trajectory(prog, executor="servo_cartesian")
        assert check_report.passed
        approved = gate.approve_simulation(prog, check_report)
        csv_path = tmp_path / f"{label}.csv"
        sim_report_path = tmp_path / f"{label}.json"
        ctx = replay.BioG2SimContext(
            backend="cpu",
            headless=True,
            checked_program_sha256=check_report.program_sha256,
        )
        rep = execute_sim(
            approved,
            lambda p, _ctx=ctx, _csv=csv_path, _rep=sim_report_path: replay_sim(
                p, _ctx, csv_path=_csv, sim_report_path=_rep
            ),
        )
        assert rep.acceptance["checked_program_sha256"] == check_report.program_sha256
        assert rep.acceptance["executed_program_sha256"] == check_report.program_sha256
        grip_info = rep.acceptance["gripper_phases"]["grip"]
        rel_info = rep.acceptance["gripper_phases"]["release"]
        assert grip_info["planned_first_mm"] == pytest.approx(expected_grip)
        assert grip_info["commanded_targets_mm"] == [pytest.approx(expected_grip)]
        assert grip_info["ended_early_by_feedback"] is True
        assert grip_info["executed_ticks"] < grip_info["planned_ticks"]
        assert rel_info["planned_first_mm"] == pytest.approx(expected_release)
        assert rel_info["commanded_targets_mm"] == [pytest.approx(expected_release)]
        rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        grip_rows = [r for r in rows if r["phase"] == "grip"]
        assert float(grip_rows[0]["planned_gap_mm"]) == pytest.approx(expected_grip)
        assert float(grip_rows[0]["commanded_gap_mm"]) == pytest.approx(expected_grip)
        assert grip_rows[0]["gripper_command_issued"] == "True"
        assert grip_rows[-1]["gripper_command_issued"] == "False"
        assert "measured_gap_mm" in grip_rows[0]
        seen[label] = (grip_info["commanded_targets_mm"][0], rel_info["commanded_targets_mm"][0])

    assert seen["a"] == (75.0, 145.0)
    assert seen["b"] == (92.0, 138.0)


def test_bio_g2_ft_sensor_assembly_frames_trajectory_check_and_cli_passthrough(monkeypatch, tmp_path):
    pytest.importorskip("mujoco")
    from ufactory.cli import pick_place
    from ufactory.config import ConfigError, load_runtime_config
    from ufactory.manipulation.commands import build_arm_controller
    from ufactory.simulation.bio_g2_collision import BioG2WorkstationCollisionBackend
    from ufactory.simulation.bio_g2_workstation import BioG2TaskFrames
    from ufactory.trajectory.trajectory_check import create_safety_gate

    base_frames = BioG2TaskFrames.load("xarm6")
    ft_frames = BioG2TaskFrames.load("xarm6", ft_sensor="ft_sensor_ai1500")
    assert ft_frames.ft_sensor == "ft_sensor_ai1500"
    assert ft_frames.flange_to_gripper[2, 3] == pytest.approx(base_frames.flange_to_gripper[2, 3] + 0.0586)
    assert ft_frames.flange_to_tcp[2, 3] == pytest.approx(base_frames.flange_to_tcp[2, 3] + 0.0586)

    model_info = replay.build_combo_model("xarm6", ft_sensor="ft_sensor_ai1500")
    assert model_info["ft_sensor"] == "ft_sensor_ai1500"
    assert model_info["ft_sensor_mass_kg"] == pytest.approx(0.6)
    assert model_info["total_mass_kg"] == pytest.approx(model_info["arm_mass_kg"] + model_info["gripper_mass_kg"] + 0.6)

    bad_override = tmp_path / "bad_ft.yaml"
    bad_override.write_text("format_version: 1\nrobot:\n  ft_sensor: ft_sensor_ai1500\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="conflicts with assembly urdf"):
        load_runtime_config("xarm6", gripper="bio_gripper_g2", config_path=bad_override)

    ft_override = tmp_path / "ft_urdf.yaml"
    ft_override.write_text(
        "format_version: 1\nrobot:\n  urdf: assembly:bio_gripper_g2+ft_sensor_ai1500\n",
        encoding="utf-8",
    )
    cfg = load_runtime_config("xarm6", gripper="bio_gripper_g2", config_path=ft_override)
    scfg = replay.bio_g2_safety_config(cfg)
    kin = build_arm_controller(scfg, ft_frames.urdf_path)
    col = BioG2WorkstationCollisionBackend(ft_frames)
    prog = replay.build_bio_g2_program(ft_frames, replay.default_phases(), executor="servo_cartesian", kinematics=kin)
    assert prog.metadata["ft_sensor"] == "ft_sensor_ai1500"
    gate = create_safety_gate(
        scfg,
        kinematics=kin,
        collision=col,
        calibration_sha256="",
        scene_sha256="bio_ft_test",
        urdf_path=ft_frames.urdf_path,
    )
    check_report = gate.check_trajectory(prog, executor="servo_cartesian")
    assert check_report.passed, [v.message for v in check_report.violations[:10]]
    assert check_report.violations == ()

    calls: list[dict] = []
    report_path = tmp_path / "ft_trajectory_check.json"
    monkeypatch.setattr(
        replay,
        "run_bio_g2_pick_place",
        lambda **kwargs: calls.append(kwargs) or {"passed": True, "metrics": {}},
    )
    rc = pick_place.main(
        [
            "--robot",
            "xarm6",
            "--gripper",
            "bio_gripper_g2",
            "--mode",
            "sim",
            "--config",
            str(ft_override),
            "--report",
            str(report_path),
        ]
    )
    assert rc == 0
    assert calls[0]["ft_sensor"] == "ft_sensor_ai1500"
    assert calls[0]["has_ft_sensor"] is True
    assert json.loads(report_path.read_text(encoding="utf-8"))["passed"] is True

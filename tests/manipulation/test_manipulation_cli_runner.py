"""End-to-end CLI task runner orchestration tests for pick_place and packaging."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from ufactory.cli import packaging, pick_place
from ufactory.config import load_runtime_config
from ufactory.kinematics.orientation import GRIPPER_DOWN_QUAT_XYZW
from ufactory.manipulation import task_runner
from ufactory.manipulation.commands import build_arm_controller
from ufactory.manipulation.task_runner import (
    CompiledManipulationProgram,
    TaskCallbacks,
    TaskOptions,
    run_manipulation_task,
)
from ufactory.robots.assembly import resolve_robot_urdf
from ufactory.safety import SafetyFailure, SafetyFailureKind
from ufactory.safety.interfaces import CollisionResult

from ._runner_fakes import _FakeControllerArm, _FastStepClock, _MirrorProbe, _StubCollision


@pytest.fixture(autouse=True)
def _fast_hardware_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.manipulation.task_runner.time.sleep", lambda _s: None)


def _build_mini_program(
    config: Any,
    kinematics: Any | None = None,
    *,
    q_home: np.ndarray | None = None,
) -> Any:
    """Short 4-segment program at the real home pose for fast CLI wiring tests."""
    from ufactory.trajectory.planner import (
        CartesianWaypoint,
        JointWaypoint,
        TrajectoryPlannerConfig,
        plan_mixed_waypoints,
    )

    home_xyz = np.asarray((0.30, 0.00, 0.30), dtype=np.float64)
    planner = TrajectoryPlannerConfig(
        robot_key=config.robot.key,
        rate=config.motion.rate_hz,
        speed_rad_s=config.motion.joint_speed_rad_s,
        mvacc_rad_s2=config.motion.joint_acceleration_rad_s2,
        linear_speed_m_s=config.motion.cartesian_speed_m_s,
        linear_acc_m_s2=config.motion.cartesian_acceleration_m_s2,
        z_min_m=config.safety.z_min_m,
        runtime_config=config,
    )
    waypoints: list[Any] = [
        CartesianWaypoint(home_xyz + np.array([0.0, 0.0, -0.004]), label="home->pregrasp"),
        {
            "type": "gripper",
            "gap_start": float(config.gripper.open_gap_m),
            "gap_end": float(config.gripper.open_gap_m) - 0.004,
            "duration": 0.04,
            "label": "grip",
        },
        CartesianWaypoint(home_xyz, label="return-home"),
    ]
    start_q: np.ndarray | None = None
    if q_home is not None:
        start_q = np.asarray(q_home, dtype=np.float64).reshape(-1)
    elif kinematics is not None:
        seed = np.asarray(config.arm.default_qpos_rad, dtype=np.float64).reshape(-1)
        home_pose = np.concatenate((home_xyz, np.asarray(GRIPPER_DOWN_QUAT_XYZW, dtype=np.float64)))
        start_q = np.asarray(kinematics.inverse(home_pose, seed), dtype=np.float64)
    if start_q is not None:
        waypoints.insert(0, JointWaypoint(start_q, label="start"))
    return plan_mixed_waypoints(planner, waypoints, start_q=start_q, start_xyz=home_xyz)


def _prepare_cli_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cli_name: str,
    robot: str,
    events: list[str],
    tcp_offset: np.ndarray | None = None,
    device_type: int = 6,
    serial: str = "XI130606XXXXXX",
    trajectory_check_override: bool | None = None,
    fail_on_servo_angle_j: bool = False,
    drift_after_sdk_sim: bool = False,
    fail_on_execute_sample: int | None = None,
    use_real_program: bool = False,
) -> tuple[Any, _FakeControllerArm, _MirrorProbe, Any]:
    module = pick_place if cli_name == "pick_place" else packaging
    if not use_real_program:
        prog_attr = "_build_program" if cli_name == "pick_place" else "build_packaging_program"
        monkeypatch.setattr(module, prog_attr, _build_mini_program)
    config = (
        load_runtime_config(robot)
        if cli_name == "pick_place"
        else load_runtime_config(robot, task="packaging_showcase")
    )
    urdf = Path(resolve_robot_urdf(config.robot.key, config.robot.urdf, assets_dir=config.robot.assets_dir))
    arm_ctrl = build_arm_controller(config, urdf)

    # Start at home pose (near solved joint home for xarm6) so tests can verify preposition / real motion.
    q_start = np.asarray(config.arm.default_qpos_rad, dtype=np.float64).copy()
    if tcp_offset is None:
        tcp_mm_deg = np.asarray(config.gripper.tcp_offset, dtype=np.float64)
        tcp_offset = tcp_mm_deg.copy()
        tcp_offset[3:] = np.deg2rad(tcp_offset[3:])

    fake_arm = _FakeControllerArm(
        kinematics=arm_ctrl,
        q_start=q_start,
        tcp_offset_mm_rad=tcp_offset,
        device_type=device_type,
        serial=serial,
        events=events,
    )
    fake_arm.fail_on_servo_angle_j = fail_on_servo_angle_j
    fake_arm.drift_after_sdk_sim = drift_after_sdk_sim
    fake_arm.fail_on_execute_sample = fail_on_execute_sample

    monkeypatch.setattr(task_runner, "connect", lambda _ip: events.append("cli.connect") or fake_arm)
    monkeypatch.setattr(task_runner, "get_robot_sn", lambda arm: arm.get_robot_sn()[1])
    monkeypatch.setattr(
        task_runner, "read_tcp_offset", lambda arm: np.asarray(arm.get_tcp_offset()[1], dtype=np.float64)
    )
    monkeypatch.setattr(
        task_runner,
        "resolve_model_urdf",
        lambda _cfg, _cal, _sn: events.append("cli.resolve_model_urdf") or urdf,
    )
    monkeypatch.setattr(
        module,
        "_backends",
        lambda cfg, path, **_kw: events.append("cli.backends") or (build_arm_controller(cfg, path), _StubCollision()),
    )

    real_validate_id = task_runner.validate_robot_identity
    monkeypatch.setattr(
        task_runner,
        "validate_robot_identity",
        lambda a, c, s: (events.append("cli.validate_robot_identity"), real_validate_id(a, c, s))[1],
    )

    real_create_checker = task_runner.create_safety_checker

    def _wrapped_gate(*args: Any, **kwargs: Any) -> Any:
        events.append("cli.create_safety_checker")
        gate = real_create_checker(*args, **kwargs)
        if trajectory_check_override is not None:
            orig_check = gate.check_trajectory

            def _check_trajectory(program: Any, *, executor: str) -> Any:
                rep = orig_check(program, executor=executor)
                if trajectory_check_override:
                    return replace(rep, passed=True, failures=())
                return replace(
                    rep,
                    passed=False,
                    failures=(
                        SafetyFailure(SafetyFailureKind.CLEARANCE, "descend", "injected trajectory check failure"),
                    ),
                )

            monkeypatch.setattr(gate, "check_trajectory", _check_trajectory)
        orig_prepare = gate.prepare_real

        def _prepare_real(*a: Any, **kw: Any) -> Any:
            events.append("cli.gate.prepare_real")
            return orig_prepare(*a, **kw)

        monkeypatch.setattr(gate, "prepare_real", _prepare_real)
        return gate

    monkeypatch.setattr(task_runner, "create_safety_checker", _wrapped_gate)

    real_sdk_sim = task_runner.sdk_sim_feedback
    monkeypatch.setattr(
        task_runner,
        "sdk_sim_feedback",
        lambda *a, **kw: events.append("cli.sdk_sim_feedback") or real_sdk_sim(*a, **kw),
    )

    real_prime = task_runner.prime_first_movej_sample
    monkeypatch.setattr(
        task_runner,
        "prime_first_movej_sample",
        lambda *a, **kw: events.append("cli.prime_first_movej_sample") or real_prime(*a, **kw),
    )

    real_prepare_gripper = task_runner.prepare_real_gripper_sender
    monkeypatch.setattr(
        task_runner,
        "prepare_real_gripper_sender",
        lambda *a, **kw: events.append("cli.prepare_real_gripper_sender") or real_prepare_gripper(*a, **kw),
    )

    real_shutdown_gripper = task_runner.shutdown_real_gripper
    monkeypatch.setattr(
        task_runner,
        "shutdown_real_gripper",
        lambda *a, **kw: events.append("cli.shutdown_real_gripper") or real_shutdown_gripper(*a, **kw),
    )

    clock = _FastStepClock()
    monkeypatch.setattr("ufactory.hardware.arm_driver.time.monotonic_ns", clock.monotonic_ns)
    real_execute = task_runner.execute_real

    def _fast_execute(checked: Any, **kwargs: Any) -> Any:
        events.append("cli.execute_real")
        kwargs.setdefault("clock", clock)
        return real_execute(checked, **kwargs)

    monkeypatch.setattr(task_runner, "execute_real", _fast_execute)

    mirror_probe = _MirrorProbe(events=events)
    monkeypatch.setattr(module, "require_genesis_capabilities", lambda **_kw: None)
    monkeypatch.setattr(module, "_start_real_mirror", lambda *_a, **_kw: mirror_probe.make_viewer())

    return module, fake_arm, mirror_probe, events


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
@pytest.mark.parametrize("executor", ["servo_j", "servo_cartesian"])
def test_cli_dry_run_never_connects_and_writes_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
    executor: str,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name=cli_name,
        robot="xarm6",
        events=events,
        use_real_program=(executor == "servo_j"),
    )
    report = tmp_path / f"{cli_name}_{executor}_dry.json"

    rc = module.main(["--robot", "xarm6", "--mode", "dry-run", "--executor", executor, "--report", str(report)])

    assert rc == 0
    assert report.is_file()
    assert "cli.connect" not in events
    assert "cli.gate.prepare_real" not in events
    assert fake_arm.connected is True


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
@pytest.mark.parametrize("executor", ["servo_j", "servo_cartesian"])
def test_cli_sdk_sim_call_order_and_side_by_side_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
    executor: str,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(monkeypatch, cli_name=cli_name, robot="xarm6", events=events)
    report = tmp_path / f"{cli_name}_{executor}.json"
    evidence_path = report.with_name(f"{report.stem}_sdk_sim{report.suffix}")

    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--mode",
            "sdk-sim",
            "--executor",
            executor,
            "--ip",
            "192.0.2.10",
            "--calibration",
            "calib.yaml",
            "--report",
            str(report),
        ]
    )

    assert rc == 0
    assert report.is_file()
    assert evidence_path.is_file()
    assert not fake_arm.is_simulation_robot
    assert not fake_arm.connected

    expected_order = [
        "cli.connect",
        "arm.get_robot_sn",
        "cli.validate_robot_identity",
        "cli.create_safety_checker",
        "arm.get_tcp_offset",
        "cli.sdk_sim_feedback",
        "arm.set_simulation_robot(True)",
        "arm.set_simulation_robot(False)",
        "arm.disconnect",
    ]
    indices = [events.index(step) for step in expected_order]
    assert indices == sorted(indices)
    assert "cli.gate.prepare_real" not in events
    assert "cli.execute_real" not in events


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
@pytest.mark.parametrize("executor", ["servo_j", "servo_cartesian"])
@pytest.mark.parametrize("visual", [False, True])
def test_cli_real_mode_call_order_with_and_without_visual(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
    executor: str,
    visual: bool,
) -> None:
    events: list[str] = []
    module, fake_arm, mirror_probe, _ = _prepare_cli_env(monkeypatch, cli_name=cli_name, robot="xarm6", events=events)
    report = tmp_path / f"{cli_name}_{executor}_{visual}.json"
    argv = [
        "--robot",
        "xarm6",
        "--mode",
        "real",
        "--executor",
        executor,
        "--ip",
        "192.0.2.10",
        "--calibration",
        "calib.yaml",
        "--report",
        str(report),
        "--confirm-real",
    ]
    if visual:
        argv.append("--visual")

    rc = module.main(argv)

    assert rc == 0
    assert not fake_arm.connected
    assert not fake_arm.is_simulation_robot

    expected_order = [
        "cli.connect",
        "cli.validate_robot_identity",
        "cli.create_safety_checker",
        "arm.get_tcp_offset",
        *(["cli.sdk_sim_feedback"] if executor == "servo_cartesian" else []),
        "cli.gate.prepare_real",
        *(["mirror.start"] if visual else []),
        "cli.prime_first_movej_sample",
        *(["mirror.after_prime"] if visual else []),
        "cli.prepare_real_gripper_sender",
        "cli.execute_real",
        "cli.shutdown_real_gripper",
        *(["mirror.hold_after_execution", "mirror.close"] if visual else []),
        "arm.disconnect",
    ]
    cursor = -1
    for step in expected_order:
        cursor = events.index(step, cursor + 1)
    if executor == "servo_j":
        assert "cli.sdk_sim_feedback" not in events
    if visual:
        assert mirror_probe.started == 1
        assert mirror_probe.primed == 1
        assert mirror_probe.ticks > 0
        assert mirror_probe.held == 1
        assert mirror_probe.closed == 1


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
def test_cli_trajectory_check_fail_stops_before_tcp_and_disconnects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name=cli_name,
        robot="xarm6",
        events=events,
        trajectory_check_override=False,
    )
    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--mode",
            "sdk-sim",
            "--executor",
            "servo_j",
            "--ip",
            "192.0.2.10",
            "--calibration",
            "calib.yaml",
            "--report",
            str(tmp_path / "fail.json"),
        ]
    )

    assert rc == 1
    assert not fake_arm.connected
    assert "arm.get_tcp_offset" not in events
    assert "cli.sdk_sim_feedback" not in events
    assert events[-1] == "arm.disconnect"


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
def test_cli_tcp_mismatch_in_real_disconnects_without_motion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name=cli_name,
        robot="xarm6",
        events=events,
        tcp_offset=np.asarray([0.0, 0.0, 50.0, 0.0, 0.0, 0.0]),
    )

    with pytest.raises(RuntimeError, match="tcp_offset"):
        module.main(
            [
                "--robot",
                "xarm6",
                "--mode",
                "real",
                "--executor",
                "servo_j",
                "--ip",
                "192.0.2.10",
                "--calibration",
                "calib.yaml",
                "--report",
                str(tmp_path / "tcp_fail.json"),
                "--confirm-real",
            ]
        )

    assert not fake_arm.connected
    assert "cli.gate.prepare_real" not in events
    assert "cli.execute_real" not in events
    assert events[-1] == "arm.disconnect"


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
def test_cli_sdk_sim_failure_cleans_up_simulation_mode_and_disconnects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name=cli_name,
        robot="xarm6",
        events=events,
        fail_on_servo_angle_j=True,
    )

    with pytest.raises(RuntimeError, match="SDK simulation command failed"):
        module.main(
            [
                "--robot",
                "xarm6",
                "--mode",
                "sdk-sim",
                "--executor",
                "servo_j",
                "--ip",
                "192.0.2.10",
                "--calibration",
                "calib.yaml",
                "--report",
                str(tmp_path / "sdk_fail.json"),
            ]
        )

    assert not fake_arm.is_simulation_robot
    assert not fake_arm.connected
    assert "arm.set_simulation_robot(False)" in events
    assert events[-1] == "arm.disconnect"


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
def test_cli_physical_start_drift_aborts_before_approve_and_disconnects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name=cli_name,
        robot="xarm6",
        events=events,
        drift_after_sdk_sim=True,
    )

    with pytest.raises(RuntimeError, match="same physical start"):
        module.main(
            [
                "--robot",
                "xarm6",
                "--mode",
                "real",
                "--executor",
                "servo_cartesian",
                "--ip",
                "192.0.2.10",
                "--calibration",
                "calib.yaml",
                "--report",
                str(tmp_path / "drift.json"),
                "--confirm-real",
            ]
        )

    assert not fake_arm.connected
    assert "cli.gate.prepare_real" not in events
    assert "cli.execute_real" not in events
    assert events[-1] == "arm.disconnect"


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
def test_cli_execute_real_exception_shuts_down_gripper_closes_mirror_and_disconnects(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
) -> None:
    events: list[str] = []
    module, fake_arm, mirror_probe, _ = _prepare_cli_env(monkeypatch, cli_name=cli_name, robot="xarm6", events=events)

    def _boom(*_a: Any, **_kw: Any) -> Any:
        events.append("cli.execute_real")
        raise RuntimeError("injected real execution fault")

    monkeypatch.setattr(task_runner, "execute_real", _boom)

    with pytest.raises(RuntimeError, match="injected real execution fault"):
        module.main(
            [
                "--robot",
                "xarm6",
                "--mode",
                "real",
                "--executor",
                "servo_j",
                "--ip",
                "192.0.2.10",
                "--calibration",
                "calib.yaml",
                "--report",
                str(tmp_path / "exec_boom.json"),
                "--confirm-real",
                "--visual",
            ]
        )

    assert not fake_arm.connected
    assert mirror_probe.started == 1
    assert mirror_probe.closed == 1
    assert "arm.set_state(4)" in events
    assert events.index("cli.execute_real") < events.index("arm.set_state(4)")
    assert events.index("cli.execute_real") < events.index("cli.shutdown_real_gripper")
    assert events.index("cli.shutdown_real_gripper") < events.index("mirror.close")
    assert events.index("mirror.close") < events.index("arm.disconnect")


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
@pytest.mark.parametrize("executor", ["servo_j", "servo_cartesian"])
def test_cli_preposition_trajectory_check_failure_records_zero_displacements(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
    executor: str,
) -> None:
    import json

    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name=cli_name,
        robot="xarm6",
        events=events,
    )
    physical_moves: list[str] = []
    for method in ("set_servo_angle", "set_position", "set_servo_angle_j", "set_servo_cartesian"):
        orig = getattr(fake_arm, method)

        def _track(fn: Any = orig, name: str = method) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                if not fake_arm.is_simulation_robot:
                    physical_moves.append(name)
                return fn(*args, **kwargs)

            return _wrapped

        monkeypatch.setattr(fake_arm, method, _track())

    class _PrepositionCollision(_StubCollision):
        def check(self, q_rad: np.ndarray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
            if stage == "preposition":
                return CollisionResult(
                    colliding=True,
                    min_distance_m=-0.01,
                    link_a="link4",
                    link_b="table",
                    environment=True,
                )
            return super().check(q_rad, stage=stage, gripper_drive=gripper_drive)

        def check_all(
            self, q_rad: np.ndarray, *, stage: str, gripper_drive: float | None = None
        ) -> tuple[CollisionResult, ...]:
            return (self.check(q_rad, stage=stage, gripper_drive=gripper_drive),)

    monkeypatch.setattr(
        module,
        "_backends",
        lambda cfg, path, **_kw: (build_arm_controller(cfg, path), _PrepositionCollision()),
    )

    report_path = tmp_path / f"{cli_name}_{executor}_preposition_fail.json"
    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--mode",
            "real",
            "--executor",
            executor,
            "--ip",
            "192.0.2.10",
            "--calibration",
            "calib.yaml",
            "--report",
            str(report_path),
            "--confirm-real",
        ]
    )

    assert rc == 1
    assert physical_moves == []
    assert "cli.sdk_sim_feedback" not in events
    assert "cli.gate.prepare_real" not in events
    assert "cli.execute_real" not in events
    assert not fake_arm.connected
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["preposition"]["required"] is True
    assert report["preposition"]["passed"] is False


@pytest.mark.parametrize("cli_name", ["pick_place", "packaging"])
def test_cli_servo_cartesian_sdk_sim_failure_leaves_zero_physical_displacements(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cli_name: str,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name=cli_name,
        robot="xarm6",
        events=events,
    )
    physical_moves: list[str] = []
    for method in ("set_servo_angle", "set_position", "set_servo_angle_j", "set_servo_cartesian"):
        orig = getattr(fake_arm, method)

        def _track(fn: Any = orig, name: str = method) -> Any:
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                if not fake_arm.is_simulation_robot:
                    physical_moves.append(name)
                return fn(*args, **kwargs)

            return _wrapped

        monkeypatch.setattr(fake_arm, method, _track())

    orig_validate = task_runner.validate_sdk_simulation
    monkeypatch.setattr(
        task_runner,
        "validate_sdk_simulation",
        lambda **kw: replace(orig_validate(**kw), passed=False, failures=("injected sdk-sim failure",)),
    )

    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--mode",
            "real",
            "--executor",
            "servo_cartesian",
            "--ip",
            "192.0.2.10",
            "--calibration",
            "calib.yaml",
            "--report",
            str(tmp_path / f"{cli_name}_sdk_sim_fail.json"),
            "--confirm-real",
        ]
    )

    assert rc == 1
    assert physical_moves == []
    assert "cli.sdk_sim_feedback" in events
    assert "cli.gate.prepare_real" not in events
    assert "cli.execute_real" not in events
    assert not fake_arm.connected


@pytest.mark.parametrize(
    ("drift_stage", "start_offset"),
    [
        ("before_approve", 0.0),
        ("before_ensure_start", 0.0),
        ("before_ensure_start", 0.05),
    ],
)
def test_workflow_servo_j_preposition_drift_blocks_preposition_and_updates_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    drift_stage: str,
    start_offset: float,
) -> None:
    import json

    from ufactory.manipulation.commands import (
        ensure_cartesian_program_start,
        ensure_program_start,
        plan_preposition_program,
        prime_first_movej_sample,
        read_q,
    )
    from ufactory.trajectory.execution import execute_real
    from ufactory.trajectory.segments import Program, Segment
    from ufactory.trajectory.trajectory_check import create_safety_checker

    monkeypatch.setattr("ufactory.hardware.arm_driver.time.monotonic_ns", _FastStepClock().monotonic_ns)
    config = load_runtime_config("xarm6")
    urdf = Path(resolve_robot_urdf(config.robot.key, config.robot.urdf, assets_dir=config.robot.assets_dir))
    q_home = np.zeros(6, dtype=np.float64)
    q_samples = np.stack([q_home + (idx + 1) * 0.0005 for idx in range(3)])
    program = Program(
        [
            Segment(
                kind="movej",
                duration=3.0 / 50.0,
                v_max=1.0,
                a_max=12.0,
                label="approach",
                q_start=q_home,
                q_end=q_samples[-1],
                q_samples=q_samples,
                samples_count=3,
            )
        ],
        rate=50.0,
        robot_key=config.robot.key,
    )

    class _UnitKinematics:
        def forward(self, _q: np.ndarray) -> np.ndarray:
            return np.asarray([0.30, 0.00, 0.30, *GRIPPER_DOWN_QUAT_XYZW], dtype=np.float64)

        def inverse(self, _pose: np.ndarray, seed: np.ndarray) -> np.ndarray:
            return np.asarray(seed, dtype=np.float64)

    events: list[str] = []
    q_initial = q_home.copy()
    q_initial[0] += start_offset
    fake_arm = _FakeControllerArm(
        kinematics=_UnitKinematics(),
        q_start=q_initial,
        tcp_offset_mm_rad=np.zeros(6, dtype=np.float64),
        events=events,
    )
    servo_angle_reads = 0
    drift_read_index = 2 if drift_stage == "before_approve" else 3

    def _drifting_get_servo_angle(is_radian: bool = True) -> tuple[int, list[float]]:
        nonlocal servo_angle_reads
        del is_radian
        servo_angle_reads += 1
        q = q_initial.copy()
        if servo_angle_reads >= drift_read_index:
            q[0] += 0.25
        return 0, q.tolist()

    monkeypatch.setattr(fake_arm, "get_servo_angle", _drifting_get_servo_angle)

    report_path = tmp_path / f"drift_{drift_stage}_{start_offset}.json"
    monkeypatch.setattr(task_runner, "connect", lambda _ip: fake_arm)
    monkeypatch.setattr(task_runner, "get_robot_sn", lambda arm: arm.get_robot_sn()[1])
    monkeypatch.setattr(task_runner, "validate_robot_identity", lambda _a, _c, _sn: None)
    monkeypatch.setattr(task_runner, "resolve_model_urdf", lambda _c, _cal, _sn: urdf)
    monkeypatch.setattr(task_runner, "create_safety_checker", create_safety_checker)
    monkeypatch.setattr(task_runner, "read_tcp_offset", lambda _arm: np.zeros(6, dtype=np.float64))
    monkeypatch.setattr(task_runner, "check_controller_tcp_offset", lambda *_a, **_kw: None)
    monkeypatch.setattr(task_runner, "plan_preposition_program", plan_preposition_program)
    monkeypatch.setattr(task_runner, "ensure_program_start", ensure_program_start)
    monkeypatch.setattr(task_runner, "ensure_cartesian_program_start", ensure_cartesian_program_start)
    monkeypatch.setattr(task_runner, "read_q", read_q)
    monkeypatch.setattr(task_runner, "prime_first_movej_sample", prime_first_movej_sample)
    monkeypatch.setattr(task_runner, "prepare_real_gripper_sender", lambda *_a, **_kw: ([0.0], None))
    monkeypatch.setattr(task_runner, "execute_real", execute_real)
    monkeypatch.setattr(task_runner, "shutdown_real_gripper", lambda *_a, **_kw: 0)

    options = TaskOptions(
        config=config,
        task_label="pick-place",
        mode="real",
        executor="servo_j",
        ip="192.0.2.10",
        calibration=tmp_path / "calib.yaml",
        report=report_path,
        default_sdk_report_path=tmp_path / "sdk_sim.json",
        confirm_real=True,
        sdk_sim_post_sleep_s=0.0,
    )
    callbacks = TaskCallbacks(
        build_backends=lambda _cfg, _u: (_UnitKinematics(), _StubCollision()),
        compile_program=lambda _cfg, _kin, _u, _sn: CompiledManipulationProgram(program=program, q_home=q_home),
        home_xyz_m=lambda _cfg: np.asarray([0.30, 0.00, 0.30], dtype=np.float64),
    )

    expected_match = "moved after preposition" if drift_stage == "before_approve" else "drifted"
    with pytest.raises(RuntimeError, match=expected_match):
        run_manipulation_task(options, callbacks)

    assert not fake_arm.connected
    assert fake_arm._servo_sample_counter == 0
    assert "arm.set_servo_angle" not in events
    assert "arm.disconnect" in events
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["preposition"]["passed"] is False
    assert report["preposition"]["required"] is (start_offset > 0.0)


@pytest.mark.parametrize("stop_confirmed", [True, False])
def test_cli_servo_prime_get_state_timeout_requests_stop_and_reports_fault(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    stop_confirmed: bool,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name="pick_place",
        robot="xarm6",
        events=events,
    )

    def _timeout_get_state() -> tuple[int, int]:
        if fake_arm._servo_sample_counter >= 1:
            raise TimeoutError("get_state timed out after prime")
        return 0, fake_arm.state

    monkeypatch.setattr(fake_arm, "get_state", _timeout_get_state)
    if not stop_confirmed:
        orig_set_state = fake_arm.set_state

        def _fail_stop_set_state(state: int) -> int:
            if int(state) == 4:
                events.append("arm.set_state(4)")
                raise OSError("controller stop failed")
            return orig_set_state(state)

        monkeypatch.setattr(fake_arm, "set_state", _fail_stop_set_state)

    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--mode",
            "real",
            "--executor",
            "servo_j",
            "--ip",
            "192.0.2.10",
            "--calibration",
            "calib.yaml",
            "--report",
            str(tmp_path / f"prime_timeout_{stop_confirmed}.json"),
            "--confirm-real",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 1
    assert fake_arm._servo_sample_counter == 1
    assert events.count("arm.set_state(4)") == 1
    assert events.count("arm.disconnect") == 1
    assert not fake_arm.connected
    assert "real_execution=FAIL" in out
    assert f"state_confirmed={stop_confirmed}" in out
    assert "TimeoutError" in out
    if not stop_confirmed:
        assert "unconfirmed" in out.lower()


@pytest.mark.parametrize("confirm_stop_read", [True, False])
def test_cli_execute_real_initial_read_timeout_requests_stop_and_reports_fault(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    confirm_stop_read: bool,
) -> None:
    events: list[str] = []
    module, fake_arm, _probe, _ = _prepare_cli_env(
        monkeypatch,
        cli_name="pick_place",
        robot="xarm6",
        events=events,
    )
    orig_get_servo_angle = fake_arm.get_servo_angle
    post_prime_reads = 0

    def _timeout_initial_read(is_radian: bool = True) -> tuple[int, list[float]]:
        nonlocal post_prime_reads
        if fake_arm._servo_sample_counter >= 1:
            post_prime_reads += 1
            if not confirm_stop_read or post_prime_reads == 1:
                raise TimeoutError("initial read_state timed out before main loop")
        return orig_get_servo_angle(is_radian=is_radian)

    monkeypatch.setattr(fake_arm, "get_servo_angle", _timeout_initial_read)

    rc = module.main(
        [
            "--robot",
            "xarm6",
            "--mode",
            "real",
            "--executor",
            "servo_j",
            "--ip",
            "192.0.2.10",
            "--calibration",
            "calib.yaml",
            "--report",
            str(tmp_path / f"init_read_timeout_{confirm_stop_read}.json"),
            "--confirm-real",
        ]
    )
    out = capsys.readouterr().out

    assert rc == 1
    assert fake_arm._servo_sample_counter == 1
    assert events.count("arm.set_state(4)") == 1
    assert events.count("arm.disconnect") == 1
    assert not fake_arm.connected
    assert "real_execution=FAIL sent_samples=0" in out
    assert f"state_confirmed={confirm_stop_read}" in out
    assert "TimeoutError" in out
    if not confirm_stop_read:
        assert "unconfirmed" in out.lower()

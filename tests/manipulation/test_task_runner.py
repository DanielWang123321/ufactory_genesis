"""Unit tests for the shared manipulation hardware task runner across pick_place and packaging."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ufactory.cli import pick_place
from ufactory.manipulation import task_runner
from ufactory.manipulation.task_runner import (
    CompiledManipulationProgram,
    TaskCallbacks,
    TaskOptions,
    run_manipulation_task,
)


@pytest.fixture(autouse=True)
def _fast_hardware_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.manipulation.task_runner.time.sleep", lambda _s: None)


def _base_options(
    *,
    mode: str = "dry-run",
    executor: str = "servo_j",
    ip: str | None = "192.0.2.10",
    calibration: Path | None = Path("calib.yaml"),
    report: Path | None = None,
    confirm_real: bool = False,
    visual: bool = False,
    real_command: bool = True,
    with_gripper: bool = True,
) -> TaskOptions:
    gripper = (
        SimpleNamespace(
            adapter="g2",
            open_drive=0.0,
            real_command=real_command,
            tcp_offset=(0.0, 0.0, 173.5, 0.0, 0.0, 0.0),
        )
        if with_gripper
        else None
    )
    config = SimpleNamespace(
        robot=SimpleNamespace(key="xarm6_1305", dof=6),
        gripper=gripper,
        motion=SimpleNamespace(allow_approx_motion=False),
        safety=SimpleNamespace(),
    )
    return TaskOptions(
        config=config,
        task_label="pick-place",
        mode=mode,
        executor=executor,
        ip=ip,
        calibration=calibration,
        report=report,
        default_sdk_report_path=Path("reports/sdk_sim_xarm6_1305.json"),
        confirm_real=confirm_real,
        visual=visual,
        sdk_sim_post_sleep_s=0.0,
    )


def _stub_callbacks(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    *,
    trajectory_check_passed: bool = True,
    sdk_sim_passed: bool = True,
    execution_completed: bool = True,
    with_sync_switches: bool = False,
    with_start_mirror: bool = True,
    arm: Any | None = None,
) -> tuple[TaskCallbacks, dict[Path, Any]]:
    written: dict[Path, Any] = {}
    q0 = np.zeros(6, dtype=np.float64)
    fake_arm = arm or SimpleNamespace(connected=True, disconnect=lambda: events.append("arm.disconnect"))

    @dataclass
    class _Evidence:
        passed: bool = sdk_sim_passed

    class _Driver:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            events.append("driver.init")

        def read_state(self) -> Any:
            return SimpleNamespace(q_rad=q0.copy())

        def authorize_motion(self, *, mode: int = 1) -> None:
            events.append(f"driver.authorize_motion({mode})")

        def stop(self) -> None:
            events.append("driver.stop")

    class _Kinematics:
        if with_sync_switches:

            @contextmanager
            def sync_hardware_switches(self, _arm: Any):
                events.append("kinematics.sync_hardware_switches.enter")
                try:
                    yield
                finally:
                    events.append("kinematics.sync_hardware_switches.exit")

    if with_sync_switches and not callable(getattr(fake_arm, "set_allow_approx_motion", None)):
        fake_arm.set_allow_approx_motion = lambda _v: 0

    class _Gate:
        collision_allowed = frozenset()
        joint_lower_rad = (-1.0,) * 6
        joint_upper_rad = (1.0,) * 6

        def check_trajectory(self, program: Any, *, executor: str) -> Any:
            events.append(f"gate.check_trajectory({executor})")
            return SimpleNamespace(
                passed=trajectory_check_passed,
                to_dict=lambda: {"passed": trajectory_check_passed},
            )

        def planned_trajectory(self, program: Any) -> Any:
            from ufactory.safety.checker import PlannedTrajectory

            del program
            events.append("gate.planned_trajectory")
            return PlannedTrajectory(
                q_rad=np.zeros((2, 6), dtype=np.float64),
                stages=("start", "move"),
                gripper_drive=np.zeros(2, dtype=np.float64),
                has_actuated_gripper=False,
            )

        def prepare_real(
            self,
            program: Any,
            check_report: Any,
            *,
            expected_serial_number: str,
            sdk_report: Any = None,
        ) -> Any:
            del check_report, expected_serial_number
            events.append(f"gate.prepare_real(sdk_report={sdk_report is not None})")
            return SimpleNamespace(program=program)

        def check_tracking_step(self, *_a: Any, **_kw: Any) -> None:
            return None

    def _start_mirror(_checked: Any, _kinematics: Any, _urdf: Path) -> Any:
        events.append("mirror.start")

        class _Viewer:
            @property
            def on_tick(self) -> Callable[..., None]:
                return lambda *_a: None

            def after_prime(self, _program: Any) -> None:
                events.append("mirror.after_prime")

            def hold_after_execution(self) -> None:
                events.append("mirror.hold_after_execution")

            def close(self) -> None:
                events.append("mirror.close")

        return _Viewer()

    monkeypatch.setattr(task_runner, "print_summary", lambda _cfg: events.append("print_summary"))
    monkeypatch.setattr(task_runner, "connect", lambda _ip: events.append("connect") or fake_arm)
    monkeypatch.setattr(task_runner, "get_robot_sn", lambda _arm: events.append("get_robot_sn") or "XI130606XXXXXX")
    monkeypatch.setattr(
        task_runner, "validate_robot_identity", lambda _arm, _cfg, _sn: events.append("validate_robot_identity")
    )
    monkeypatch.setattr(
        task_runner, "resolve_model_urdf", lambda _cfg, _cal, _sn: events.append("resolve_model_urdf") or Path("r.urdf")
    )
    monkeypatch.setattr(
        task_runner, "create_safety_checker", lambda *_a, **_kw: events.append("create_safety_checker") or _Gate()
    )
    monkeypatch.setattr(
        task_runner, "print_trajectory_check_start", lambda *_a: events.append("print_trajectory_check_start")
    )
    monkeypatch.setattr(
        task_runner, "print_trajectory_check_complete", lambda *_a: events.append("print_trajectory_check_complete")
    )
    monkeypatch.setattr(task_runner, "print_failure_summary", lambda *_a: events.append("print_failure_summary"))
    monkeypatch.setattr(
        task_runner,
        "write_json",
        lambda path, val: (
            (events.append(f"write_json:{path}") or written.setdefault(path, val)) if path is not None else None
        ),
    )
    monkeypatch.setattr(
        task_runner, "read_tcp_offset", lambda _arm: events.append("read_tcp_offset") or np.zeros(6, dtype=np.float64)
    )
    monkeypatch.setattr(
        task_runner, "check_controller_tcp_offset", lambda *_a, **_kw: events.append("check_controller_tcp_offset")
    )
    monkeypatch.setattr(
        task_runner, "resolve_tool_tcp_spec", lambda _cfg: SimpleNamespace(tcp_offset_mm_deg=(0.0,) * 6)
    )
    monkeypatch.setattr(task_runner, "XArmDriver", _Driver)
    monkeypatch.setattr(
        task_runner, "ensure_program_start", lambda *_a, **_kw: events.append("ensure_program_start") or q0.copy()
    )
    monkeypatch.setattr(
        task_runner,
        "ensure_cartesian_program_start",
        lambda *_a, **_kw: events.append("ensure_cartesian_program_start"),
    )
    monkeypatch.setattr(
        task_runner,
        "sdk_sim_feedback",
        lambda *_a, **_kw: events.append("sdk_sim_feedback") or np.zeros((2, 6), dtype=np.float64),
    )
    monkeypatch.setattr(
        task_runner, "validate_sdk_simulation", lambda **_kw: events.append("validate_sdk_simulation") or _Evidence()
    )
    monkeypatch.setattr(task_runner, "print_sdk_sim_failures", lambda *_a: events.append("print_sdk_sim_failures"))
    monkeypatch.setattr(task_runner, "read_q", lambda _arm, _dof: events.append("read_q") or q0.copy())
    monkeypatch.setattr(
        task_runner, "prime_first_movej_sample", lambda *_a, **_kw: events.append("prime_first_movej_sample")
    )
    monkeypatch.setattr(
        task_runner,
        "prepare_real_gripper_sender",
        lambda *_a, **_kw: events.append("prepare_real_gripper_sender") or ([0.0], lambda _g: 0),
    )
    monkeypatch.setattr(
        task_runner,
        "execute_real",
        lambda *_a, **_kw: (
            events.append("execute_real")
            or SimpleNamespace(
                completed=execution_completed,
                sent_samples=2,
                fault=None,
                minor_lateness_count=0,
                max_lateness_ns=0,
            )
        ),
    )
    monkeypatch.setattr(
        task_runner, "shutdown_real_gripper", lambda *_a, **_kw: events.append("shutdown_real_gripper") or 0
    )
    monkeypatch.setattr(
        task_runner, "print_real_execution_summary", lambda *_a: events.append("print_real_execution_summary")
    )
    monkeypatch.setattr(task_runner.time, "sleep", lambda _s: None)

    callbacks = TaskCallbacks(
        build_backends=lambda _cfg, _urdf: (_Kinematics(), object()),
        compile_program=lambda _cfg, _kin, _urdf, _sn: (
            events.append("compile_program") or CompiledManipulationProgram(program=object(), q_home=q0.copy())
        ),
        home_xyz_m=lambda _cfg: np.asarray([0.3, 0.0, 0.3], dtype=np.float64),
        start_mirror=_start_mirror if with_start_mirror else None,
    )
    return callbacks, written


def test_task_runner_pre_connect_validation_rejects_before_connecting(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    callbacks, _ = _stub_callbacks(monkeypatch, events)

    with pytest.raises(ValueError, match="unsupported task mode"):
        run_manipulation_task(_base_options(mode="sim"), callbacks)
    with pytest.raises(RuntimeError, match="requires --confirm-real"):
        run_manipulation_task(_base_options(mode="real", confirm_real=False), callbacks)
    with pytest.raises(RuntimeError, match="no enabled real gripper"):
        run_manipulation_task(_base_options(mode="real", confirm_real=True, real_command=False), callbacks)
    with pytest.raises(RuntimeError, match="no enabled real gripper"):
        run_manipulation_task(_base_options(mode="real", confirm_real=True, with_gripper=False), callbacks)
    with pytest.raises(ValueError, match="--ip or XARM_IP"):
        run_manipulation_task(_base_options(mode="sdk-sim", ip=None), callbacks)
    with pytest.raises(ValueError, match="--calibration"):
        run_manipulation_task(_base_options(mode="sdk-sim", calibration=None), callbacks)

    assert events == []


def test_task_runner_second_confirm_real_guard_before_prepare_real(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    callbacks, _ = _stub_callbacks(monkeypatch, events)
    monkeypatch.setattr(task_runner, "_validate_options", lambda _opts: None)

    with pytest.raises(RuntimeError, match="real motion requires --confirm-real"):
        run_manipulation_task(_base_options(mode="real", confirm_real=False), callbacks)

    assert not any(ev.startswith("gate.prepare_real") for ev in events)
    assert "execute_real" not in events
    assert events[-1] == "arm.disconnect"


def test_task_runner_servo_j_real_missing_q_home_fails_and_disconnects(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    callbacks, _ = _stub_callbacks(monkeypatch, events)
    callbacks = TaskCallbacks(
        build_backends=callbacks.build_backends,
        compile_program=lambda *_a: CompiledManipulationProgram(program=object(), q_home=None),
        home_xyz_m=callbacks.home_xyz_m,
        start_mirror=callbacks.start_mirror,
    )

    with pytest.raises(RuntimeError, match="requires q_home"):
        run_manipulation_task(_base_options(mode="real", executor="servo_j", confirm_real=True), callbacks)

    assert "gate.prepare_real(sdk_report=False)" not in events
    assert events[-1] == "arm.disconnect"


def test_task_runner_visual_without_start_mirror_fails_and_disconnects(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    callbacks, _ = _stub_callbacks(monkeypatch, events, with_start_mirror=False)

    with pytest.raises(RuntimeError, match="without start_mirror factory"):
        run_manipulation_task(
            _base_options(mode="real", executor="servo_j", confirm_real=True, visual=True),
            callbacks,
        )

    assert events[-1] == "arm.disconnect"


def test_task_runner_sync_switches_unsuccessful_execution_and_disconnected_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    arm = SimpleNamespace(connected=True, set_allow_approx_motion=lambda _v: 0, disconnect=lambda: None)
    # Mark disconnected before finally runs to cover the connected=False branch cleanly.
    callbacks, _ = _stub_callbacks(monkeypatch, events, execution_completed=False, with_sync_switches=True, arm=arm)

    def _exec_and_drop(*_a: Any, **_kw: Any) -> Any:
        events.append("execute_real")
        arm.connected = False
        return SimpleNamespace(
            completed=False,
            sent_samples=1,
            fault=None,
            minor_lateness_count=0,
            max_lateness_ns=0,
        )

    monkeypatch.setattr(task_runner, "execute_real", _exec_and_drop)

    rc = run_manipulation_task(
        _base_options(mode="real", executor="servo_cartesian", confirm_real=True, visual=True),
        callbacks,
    )

    assert rc == 1
    assert "sdk_sim_feedback" in events
    assert "kinematics.sync_hardware_switches.enter" in events
    assert "kinematics.sync_hardware_switches.exit" in events
    assert "shutdown_real_gripper" in events
    assert "mirror.hold_after_execution" in events
    assert "mirror.close" in events
    assert "arm.disconnect" not in events


def test_task_runner_prepare_gripper_error_still_closes_mirror_and_disconnects(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    callbacks, _ = _stub_callbacks(monkeypatch, events)

    def _boom(*_a: Any, **_kw: Any) -> Any:
        events.append("prepare_real_gripper_sender")
        raise RuntimeError("gripper offline")

    monkeypatch.setattr(task_runner, "prepare_real_gripper_sender", _boom)

    with pytest.raises(RuntimeError, match="gripper offline"):
        run_manipulation_task(
            _base_options(mode="real", executor="servo_j", confirm_real=True, visual=True),
            callbacks,
        )

    assert "execute_real" not in events
    assert "driver.stop" in events
    assert events[-2:] == ["mirror.close", "arm.disconnect"]


def test_task_runner_trajectory_check_fail_and_sdk_sim_fail_return_1_without_motion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events_pre: list[str] = []
    callbacks_pre, _ = _stub_callbacks(monkeypatch, events_pre, trajectory_check_passed=False)
    assert run_manipulation_task(_base_options(mode="dry-run"), callbacks_pre) == 1
    assert "print_failure_summary" in events_pre
    assert "connect" not in events_pre

    events_sdk: list[str] = []
    callbacks_sdk, written_sdk = _stub_callbacks(monkeypatch, events_sdk, sdk_sim_passed=False)
    assert (
        run_manipulation_task(
            _base_options(mode="real", executor="servo_cartesian", confirm_real=True, report=None),
            callbacks_sdk,
        )
        == 1
    )
    assert Path("reports/sdk_sim_xarm6_1305.json") in written_sdk
    assert "print_sdk_sim_failures" in events_sdk
    assert not any(ev.startswith("gate.prepare_real") for ev in events_sdk)
    assert "execute_real" not in events_sdk
    assert events_sdk[-1] == "arm.disconnect"


@pytest.mark.parametrize("robot", ["xarm5", "xarm7", "uf850"])
def test_pick_place_real_rejects_unconfigured_real_gripper_before_connect(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    robot: str,
) -> None:
    connected = False

    def _forbid_connect(_ip: str) -> Any:
        nonlocal connected
        connected = True
        raise AssertionError("must not connect without an enabled real gripper")

    monkeypatch.setattr(task_runner, "connect", _forbid_connect)

    with pytest.raises(SystemExit) as exc:
        pick_place.main(["--robot", robot, "--mode", "real", "--confirm-real"])
    assert exc.value.code == 2
    assert "has no enabled real gripper" in capsys.readouterr().err
    assert connected is False


@pytest.mark.parametrize("exc_cls", [KeyboardInterrupt, RuntimeError])
def test_task_runner_abort_stops_before_gripper_shutdown_and_disconnect(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[BaseException],
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: list[str] = []
    callbacks, _ = _stub_callbacks(monkeypatch, events)

    def _abort(*_a: Any, **_kw: Any) -> Any:
        events.append("execute_real.active")
        raise exc_cls("injected abort")

    monkeypatch.setattr(task_runner, "execute_real", _abort)
    with pytest.raises(exc_cls):
        run_manipulation_task(
            _base_options(mode="real", executor="servo_j", confirm_real=True, visual=True),
            callbacks,
        )

    assert "driver.stop" in events
    assert "shutdown_real_gripper" in events
    assert events.index("execute_real.active") < events.index("driver.stop")
    assert events.index("driver.stop") < events.index("shutdown_real_gripper")
    assert events.index("shutdown_real_gripper") < events.index("mirror.close")
    assert events.index("mirror.close") < events.index("arm.disconnect")
    assert "print_real_execution_summary" in events
    _ = capsys.readouterr()


def test_task_runner_nonzero_or_failing_gripper_shutdown_returns_1(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: list[str] = []
    callbacks, _ = _stub_callbacks(monkeypatch, events)
    monkeypatch.setattr(
        task_runner,
        "shutdown_real_gripper",
        lambda *_a, **_kw: events.append("shutdown_real_gripper") or 7,
    )
    rc = run_manipulation_task(_base_options(mode="real", executor="servo_j", confirm_real=True), callbacks)
    out = capsys.readouterr().out
    assert rc == 1
    assert "shutdown failed with code 7" in out
    assert "unconfirmed" in out.lower()

    events_exc: list[str] = []
    callbacks_exc, _ = _stub_callbacks(monkeypatch, events_exc)

    def _boom_shutdown(*_a: Any, **_kw: Any) -> int:
        events_exc.append("shutdown_real_gripper")
        raise OSError("tgpio timeout")

    monkeypatch.setattr(task_runner, "shutdown_real_gripper", _boom_shutdown)
    rc_exc = run_manipulation_task(_base_options(mode="real", executor="servo_j", confirm_real=True), callbacks_exc)
    out_exc = capsys.readouterr().out
    assert rc_exc == 1
    assert "tgpio timeout" in out_exc
    assert "unconfirmed" in out_exc.lower()


def test_task_runner_forwards_preposition_limits_and_planned_gripper_drives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from ufactory.manipulation.commands import PrepositionPlan
    from ufactory.safety.checker import PlannedTrajectory

    events: list[str] = []
    captured_start_kwargs: dict[str, Any] = {}
    captured_sdk_kwargs: dict[str, Any] = {}
    callbacks, written = _stub_callbacks(monkeypatch, events)
    q0 = np.zeros(6, dtype=np.float64)
    q1 = np.full(6, 0.08, dtype=np.float64)

    class _TrajectoryChecker:
        collision_allowed = frozenset()
        joint_lower_rad = (-1.0,) * 6
        joint_upper_rad = (1.0,) * 6

        def check_trajectory(self, program: Any, *, executor: str) -> Any:
            del program
            return SimpleNamespace(passed=True, to_dict=lambda: {"passed": True})

        def planned_trajectory(self, program: Any) -> PlannedTrajectory:
            del program
            return PlannedTrajectory(
                q_rad=np.zeros((2, 6), dtype=np.float64),
                stages=("start", "grip"),
                gripper_drive=np.asarray([0.05, 0.66], dtype=np.float64),
                has_actuated_gripper=True,
            )

        def prepare_real(self, program: Any, *_a: Any, **_kw: Any) -> Any:
            return SimpleNamespace(program=program)

        def check_tracking_step(self, *_a: Any, **_kw: Any) -> None:
            return None

    def _plan_preposition(*_a: Any, **_kw: Any) -> PrepositionPlan:
        return PrepositionPlan(
            required=True,
            measured_q=q0.copy(),
            expected_start_q=q1.copy(),
            program=None,
            target_q=q1.copy(),
            executor="servo_j",
            joint_speed_rad_s=0.10,
            joint_mvacc_rad_s2=0.40,
            joint_tolerance_rad=0.015,
        )

    def _capture_ensure_start(
        _driver: Any,
        _target: Any,
        *,
        allow_preposition: bool,
        speed_rad_s: float | None = None,
        mvacc_rad_s2: float | None = None,
        tolerance_rad: float | None = None,
        expected_current_q: Any = None,
        max_drift_rad: float = 0.01,
        preposition_plan: Any = None,
    ) -> np.ndarray:
        captured_start_kwargs.update(
            allow_preposition=allow_preposition,
            speed_rad_s=speed_rad_s,
            mvacc_rad_s2=mvacc_rad_s2,
            tolerance_rad=tolerance_rad,
            expected_current_q=expected_current_q,
            max_drift_rad=max_drift_rad,
            preposition_plan=preposition_plan,
        )
        return q1.copy()

    report_path = tmp_path / "trajectory_check.json"
    monkeypatch.setattr(task_runner, "create_safety_checker", lambda *_a, **_kw: _TrajectoryChecker())
    monkeypatch.setattr(task_runner, "plan_preposition_program", _plan_preposition)
    monkeypatch.setattr(task_runner, "ensure_program_start", _capture_ensure_start)
    rc_j = run_manipulation_task(
        _base_options(mode="real", executor="servo_j", confirm_real=True, report=report_path),
        callbacks,
    )
    assert rc_j == 0
    assert captured_start_kwargs["speed_rad_s"] == pytest.approx(0.10)
    assert captured_start_kwargs["mvacc_rad_s2"] == pytest.approx(0.40)
    assert captured_start_kwargs["tolerance_rad"] == pytest.approx(0.015)
    assert written[report_path]["preposition"]["joint_speed_rad_s"] == pytest.approx(0.10)
    assert written[report_path]["preposition"]["joint_mvacc_rad_s2"] == pytest.approx(0.40)

    @dataclass
    class _PassEvidence:
        passed: bool = True

    def _capture_validate_sdk(**kw: Any) -> Any:
        captured_sdk_kwargs.update(kw)
        return _PassEvidence()

    monkeypatch.setattr(task_runner, "validate_sdk_simulation", _capture_validate_sdk)
    rc_c = run_manipulation_task(_base_options(mode="sdk-sim", executor="servo_cartesian"), callbacks)
    assert rc_c == 0
    np.testing.assert_allclose(captured_sdk_kwargs["gripper_drives"], [0.05, 0.66])

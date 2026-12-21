"""Unit tests for the shared manipulation hardware workflow across pick_place and packaging."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ufactory.cli import packaging, pick_place
from ufactory.config import load_runtime_config
from ufactory.kinematics.orientation import GRIPPER_DOWN_QUAT_XYZW
from ufactory.kinematics.tcp_offset import pose_flange_to_tcp, pose_tcp_to_flange
from ufactory.manipulation.commands import build_arm_controller
from ufactory.manipulation.workflow import (
    CompiledManipulationProgram,
    ManipulationWorkflowHooks,
    ManipulationWorkflowRequest,
    run_manipulation_workflow,
)
from ufactory.robots.assembly import resolve_robot_urdf
from ufactory.safety import SafetyViolation, ViolationType
from ufactory.safety.gate import sha256_file
from ufactory.safety.interfaces import CollisionResult


@pytest.fixture(autouse=True)
def _fast_hardware_sleeps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ufactory.hardware.xarm.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.manipulation.commands.time.sleep", lambda _s: None)
    monkeypatch.setattr("ufactory.manipulation.workflow.time.sleep", lambda _s: None)


class _StubCollision:
    """Pure-CPU MuJoCo-free CollisionBackend stub returning safe clearances."""

    def check(self, q_rad: np.ndarray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
        del q_rad, stage, gripper_drive
        return CollisionResult(colliding=False, min_distance_m=0.08)

    def check_all(
        self, q_rad: np.ndarray, *, stage: str, gripper_drive: float | None = None
    ) -> tuple[CollisionResult, ...]:
        del q_rad, stage, gripper_drive
        return (CollisionResult(colliding=False, min_distance_m=0.08),)


class _FastStepClock:
    """Deterministic clock advancing by each wait deadline so real loops finish immediately."""

    def __init__(self) -> None:
        self._now_ns = 1_000_000_000

    def monotonic_ns(self) -> int:
        return self._now_ns

    def wait_until_ns(self, deadline_ns: int) -> None:
        if deadline_ns > self._now_ns:
            self._now_ns = deadline_ns


class _FakeControllerArm:
    """Fake XArmAPI tracking controller calls, mode transitions, TCP offset, and virtual simulation."""

    def __init__(
        self,
        *,
        kinematics: Any,
        q_start: np.ndarray,
        tcp_offset_mm_rad: np.ndarray,
        device_type: int = 6,
        serial: str = "XI130606XXXXXX",
        events: list[str] | None = None,
    ) -> None:
        self.kinematics = kinematics
        self.physical_q = np.asarray(q_start, dtype=np.float64).copy()
        self.virtual_q = self.physical_q.copy()
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = 2
        self.mode = 0
        self.axis = int(self.physical_q.size)
        self.device_type = device_type
        self.serial = serial
        self.tcp_offset = np.asarray(tcp_offset_mm_rad, dtype=np.float64).tolist()
        self.is_simulation_robot = False
        self.allow_approx_motion = False
        self.events = events if events is not None else []
        self.fail_on_servo_angle_j = False
        self.drift_after_sdk_sim = False
        self.fail_on_execute_sample: int | None = None
        self._servo_sample_counter = 0

    def _active_q(self) -> np.ndarray:
        return self.virtual_q if self.is_simulation_robot else self.physical_q

    def _set_active_q(self, value: np.ndarray) -> None:
        arr = np.asarray(value, dtype=np.float64).copy()
        if self.is_simulation_robot:
            self.virtual_q = arr
        else:
            self.physical_q = arr

    def get_robot_sn(self) -> tuple[int, str]:
        self.events.append("arm.get_robot_sn")
        return 0, self.serial

    def get_tcp_offset(self) -> tuple[int, list[float]]:
        self.events.append("arm.get_tcp_offset")
        return 0, list(self.tcp_offset)

    def get_err_warn_code(self) -> tuple[int, list[int]]:
        return 0, [self.error_code, self.warn_code]

    def get_state(self) -> tuple[int, int]:
        return 0, self.state

    def get_servo_angle(self, is_radian: bool = True) -> tuple[int, list[float]]:
        del is_radian
        return 0, self._active_q().tolist()

    def get_position(self, is_radian: bool = True) -> tuple[int, list[float]]:
        del is_radian
        q = self._active_q()
        flange_m = np.asarray(self.kinematics.forward(q), dtype=np.float64).reshape(7)[:3]
        tcp_pose = pose_flange_to_tcp([*(flange_m * 1000.0).tolist(), np.pi, 0.0, 0.0], self.tcp_offset)
        return 0, tcp_pose.tolist()

    def get_allow_approx_motion(self) -> tuple[int, bool]:
        self.events.append("arm.get_allow_approx_motion")
        return 0, self.allow_approx_motion

    def set_allow_approx_motion(self, enabled: bool) -> int:
        self.allow_approx_motion = bool(enabled)
        self.events.append(f"arm.set_allow_approx_motion({self.allow_approx_motion})")
        return 0

    def motion_enable(self, enable: bool = True) -> int:
        self.events.append(f"arm.motion_enable({bool(enable)})")
        return 0

    def set_mode(self, mode: int) -> int:
        self.mode = int(mode)
        self.events.append(f"arm.set_mode({self.mode})")
        return 0

    def set_state(self, state: int) -> int:
        requested = int(state)
        self.state = 2 if requested == 0 else requested
        self.events.append(f"arm.set_state({requested})")
        return 0

    def set_simulation_robot(self, enabled: bool) -> int:
        self.is_simulation_robot = bool(enabled)
        self.events.append(f"arm.set_simulation_robot({self.is_simulation_robot})")
        if not self.is_simulation_robot and self.drift_after_sdk_sim:
            self.physical_q = self.physical_q + 0.05
        return 0

    def set_servo_angle(self, angle: Any, speed: float, mvacc: float, wait: bool = True, is_radian: bool = True) -> int:
        del speed, mvacc, wait, is_radian
        self.events.append("arm.set_servo_angle")
        self._set_active_q(np.asarray(angle, dtype=np.float64))
        return 0

    def set_position(
        self,
        *pose: float,
        speed: float = 100.0,
        mvacc: float = 500.0,
        wait: bool = True,
        is_radian: bool = True,
    ) -> int:
        del speed, mvacc, wait, is_radian
        self.events.append("arm.set_position")
        flange_pose = pose_tcp_to_flange(pose[:6], self.tcp_offset)
        target = np.concatenate((np.asarray(flange_pose[:3]) / 1000.0, np.asarray(GRIPPER_DOWN_QUAT_XYZW)))
        q_sol = np.asarray(self.kinematics.inverse(target, self._active_q()), dtype=np.float64)
        self._set_active_q(q_sol)
        return 0

    def set_servo_angle_j(
        self,
        angles: Any,
        speed: float = 0,
        mvacc: float = 0,
        mvtime: float = 0,
        is_radian: bool = True,
    ) -> int:
        del speed, mvacc, mvtime, is_radian
        if not self.is_simulation_robot:
            self._servo_sample_counter += 1
            if self.fail_on_execute_sample is not None and self._servo_sample_counter >= self.fail_on_execute_sample:
                return 9
        else:
            if self.fail_on_servo_angle_j:
                return 9
        self._set_active_q(np.asarray(angles, dtype=np.float64))
        return 0

    def set_servo_cartesian(
        self,
        mvpose: Any,
        speed: float = 0,
        mvacc: float = 0,
        mvtime: float = 0,
        is_radian: bool = True,
    ) -> int:
        del speed, mvacc, mvtime, is_radian
        if not self.is_simulation_robot:
            self._servo_sample_counter += 1
            if self.fail_on_execute_sample is not None and self._servo_sample_counter >= self.fail_on_execute_sample:
                return 9
        else:
            if self.fail_on_servo_angle_j:
                return 9
        flange_pose = pose_tcp_to_flange(mvpose, self.tcp_offset)
        target = np.concatenate((np.asarray(flange_pose[:3]) / 1000.0, np.asarray(GRIPPER_DOWN_QUAT_XYZW)))
        q_sol = np.asarray(self.kinematics.inverse(target, self._active_q()), dtype=np.float64)
        self._set_active_q(q_sol)
        return 0

    def get_gripper_err_code(self) -> tuple[int, int]:
        return 0, 0

    def set_gripper_enable(self, enable: bool) -> int:
        del enable
        self.events.append("arm.set_gripper_enable")
        return 0

    def set_gripper_mode(self, mode: int) -> int:
        del mode
        return 0

    def set_gripper_g2_position(self, pos: float, wait: bool = False) -> int:
        del pos, wait
        return 0

    def disconnect(self) -> None:
        self.events.append("arm.disconnect")
        self.connected = False


@dataclass
class _MirrorProbe:
    started: int = 0
    primed: int = 0
    ticks: int = 0
    held: int = 0
    closed: int = 0
    events: list[str] | None = None

    def make_session(self) -> Any:
        probe = self
        events = self.events if self.events is not None else []
        probe.started += 1
        events.append("mirror.start")

        class _Session:
            @property
            def on_tick(self) -> Callable[..., Any]:
                def _tick(_segment: Any, _idx: int) -> None:
                    probe.ticks += 1

                return _tick

            def after_prime(self, program: Any) -> None:
                del program
                probe.primed += 1
                events.append("mirror.after_prime")

            def hold_after_execution(self) -> None:
                probe.held += 1
                events.append("mirror.hold_after_execution")

            def close(self) -> None:
                probe.closed += 1
                events.append("mirror.close")

        return _Session()


def _base_request(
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
) -> ManipulationWorkflowRequest:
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
        sha256="cfg-sha",
    )
    return ManipulationWorkflowRequest(
        config=config,
        task_label="pick-place",
        mode=mode,
        executor=executor,
        ip=ip,
        calibration=calibration,
        report=report,
        default_sdk_evidence_path=Path("reports/sdk_sim_xarm6_1305.json"),
        confirm_real=confirm_real,
        visual=visual,
        sdk_sim_post_sleep_s=0.0,
    )


def _stub_hooks(
    events: list[str],
    *,
    preflight_passed: bool = True,
    sdk_sim_passed: bool = True,
    execution_completed: bool = True,
    with_sync_switches: bool = False,
    with_start_mirror: bool = True,
    arm: Any | None = None,
) -> tuple[ManipulationWorkflowHooks, dict[Path, Any]]:
    written: dict[Path, Any] = {}
    q0 = np.zeros(6, dtype=np.float64)
    fake_arm = arm or SimpleNamespace(connected=True, disconnect=lambda: events.append("arm.disconnect"))

    @dataclass
    class _Evidence:
        passed: bool = sdk_sim_passed

    class _Transport:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            events.append("transport.init")

        def read_state(self) -> Any:
            return SimpleNamespace(q_rad=q0.copy())

        def authorize_motion(self, *, mode: int = 1) -> None:
            events.append(f"transport.authorize_motion({mode})")

        def stop(self) -> None:
            events.append("transport.stop")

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

        def preflight(self, program: Any, *, executor: str) -> Any:
            events.append(f"gate.preflight({executor})")
            return SimpleNamespace(
                passed=preflight_passed,
                program_sha256="prog-sha",
                to_dict=lambda: {"passed": preflight_passed},
            )

        def shadow_joint_stream(self, program: Any) -> tuple[np.ndarray, tuple[str, ...]]:
            del program
            events.append("gate.shadow_joint_stream")
            return np.zeros((2, 6), dtype=np.float64), ("start", "move")

        def approve(
            self,
            program: Any,
            preflight: Any,
            *,
            expected_serial_number: str,
            sdk_evidence: Any = None,
        ) -> Any:
            del preflight, expected_serial_number
            events.append(f"gate.approve(evidence={sdk_evidence is not None})")
            return SimpleNamespace(program=program)

        def runtime_monitor(self, *_a: Any, **_kw: Any) -> None:
            return None

    def _start_mirror(_approved: Any, _kinematics: Any, _urdf: Path) -> Any:
        events.append("mirror.start")

        class _Session:
            @property
            def on_tick(self) -> Callable[..., None]:
                return lambda *_a: None

            def after_prime(self, _program: Any) -> None:
                events.append("mirror.after_prime")

            def hold_after_execution(self) -> None:
                events.append("mirror.hold_after_execution")

            def close(self) -> None:
                events.append("mirror.close")

        return _Session()

    hooks = ManipulationWorkflowHooks(
        build_backends=lambda _cfg, _urdf: (_Kinematics(), object()),
        compile_program=lambda _cfg, _kin, _urdf, _sn: (
            events.append("compile_program") or CompiledManipulationProgram(program=object(), q_home=q0.copy())
        ),
        scene_sha256=lambda _cfg: "scene-sha",
        home_xyz_m=lambda _cfg: np.asarray([0.3, 0.0, 0.3], dtype=np.float64),
        start_mirror=_start_mirror if with_start_mirror else None,
        print_summary=lambda _cfg: events.append("print_summary"),
        connect=lambda _ip: events.append("connect") or fake_arm,
        get_robot_sn=lambda _arm: events.append("get_robot_sn") or "XI130606XXXXXX",
        validate_robot_identity=lambda _arm, _cfg, _sn: events.append("validate_robot_identity"),
        model_and_hashes=lambda _cfg, _cal, _sn: (
            events.append("model_and_hashes") or (Path("robot.urdf"), "urdf-sha", "cal-sha")
        ),
        create_safety_gate=lambda *_a, **_kw: events.append("create_safety_gate") or _Gate(),
        print_preflight_start=lambda *_a: events.append("print_preflight_start"),
        print_preflight_complete=lambda *_a: events.append("print_preflight_complete"),
        print_preflight_violation_summary=lambda *_a: events.append("print_preflight_violation_summary"),
        write_json=lambda path, val: (
            (events.append(f"write_json:{path}") or written.setdefault(path, val)) if path is not None else None
        ),
        read_tcp_offset=lambda _arm: events.append("read_tcp_offset") or np.zeros(6, dtype=np.float64),
        check_controller_tcp_offset=lambda *_a, **_kw: events.append("check_controller_tcp_offset"),
        resolve_tool_tcp_spec=lambda _cfg: SimpleNamespace(tcp_offset_mm_deg=(0.0,) * 6),
        transport_factory=_Transport,
        ensure_program_start=lambda *_a, **_kw: events.append("ensure_program_start") or q0.copy(),
        ensure_cartesian_program_start=lambda *_a, **_kw: events.append("ensure_cartesian_program_start"),
        sdk_sim_feedback=lambda *_a, **_kw: events.append("sdk_sim_feedback") or np.zeros((2, 6), dtype=np.float64),
        validate_sdk_simulation=lambda **_kw: events.append("validate_sdk_simulation") or _Evidence(),
        program_sha256=lambda _prog: "prog-sha",
        print_sdk_sim_failures=lambda *_a: events.append("print_sdk_sim_failures"),
        read_q=lambda _arm, _dof: events.append("read_q") or q0.copy(),
        prime_first_movej_sample=lambda *_a, **_kw: events.append("prime_first_movej_sample"),
        prepare_real_gripper_sender=lambda *_a, **_kw: (
            events.append("prepare_real_gripper_sender") or ([0.0], lambda _g: 0)
        ),
        execute_real=lambda *_a, **_kw: (
            events.append("execute_real")
            or SimpleNamespace(
                completed=execution_completed,
                sent_samples=2,
                fault=None,
                minor_lateness_count=0,
                max_lateness_ns=0,
            )
        ),
        shutdown_real_gripper=lambda *_a, **_kw: events.append("shutdown_real_gripper") or 0,
        print_real_execution_summary=lambda *_a: events.append("print_real_execution_summary"),
        sleep=lambda _s: None,
    )
    return hooks, written


def test_workflow_pre_connect_validation_rejects_before_connecting() -> None:
    events: list[str] = []
    hooks, _ = _stub_hooks(events)

    with pytest.raises(ValueError, match="unsupported workflow mode"):
        run_manipulation_workflow(_base_request(mode="sim"), hooks)
    with pytest.raises(RuntimeError, match="requires --confirm-real"):
        run_manipulation_workflow(_base_request(mode="real", confirm_real=False), hooks)
    with pytest.raises(RuntimeError, match="no enabled real gripper"):
        run_manipulation_workflow(_base_request(mode="real", confirm_real=True, real_command=False), hooks)
    with pytest.raises(RuntimeError, match="no enabled real gripper"):
        run_manipulation_workflow(_base_request(mode="real", confirm_real=True, with_gripper=False), hooks)
    with pytest.raises(ValueError, match="--ip or XARM_IP"):
        run_manipulation_workflow(_base_request(mode="sdk-sim", ip=None), hooks)
    with pytest.raises(ValueError, match="--calibration"):
        run_manipulation_workflow(_base_request(mode="sdk-sim", calibration=None), hooks)

    assert events == []


def test_workflow_second_confirm_real_guard_before_gate_approve(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    hooks, _ = _stub_hooks(events)
    monkeypatch.setattr("ufactory.manipulation.workflow._validate_request", lambda _req: None)

    with pytest.raises(RuntimeError, match="real motion requires --confirm-real"):
        run_manipulation_workflow(_base_request(mode="real", confirm_real=False), hooks)

    assert not any(ev.startswith("gate.approve") for ev in events)
    assert "execute_real" not in events
    assert events[-1] == "arm.disconnect"


def test_workflow_servo_j_real_missing_q_home_fails_and_disconnects() -> None:
    events: list[str] = []
    hooks, _ = _stub_hooks(events)
    hooks = replace(
        hooks,
        compile_program=lambda *_a: CompiledManipulationProgram(program=object(), q_home=None),
    )

    with pytest.raises(RuntimeError, match="requires q_home"):
        run_manipulation_workflow(_base_request(mode="real", executor="servo_j", confirm_real=True), hooks)

    assert "gate.approve(evidence=False)" not in events
    assert events[-1] == "arm.disconnect"


def test_workflow_visual_without_start_mirror_fails_and_disconnects() -> None:
    events: list[str] = []
    hooks, _ = _stub_hooks(events, with_start_mirror=False)

    with pytest.raises(RuntimeError, match="without start_mirror factory"):
        run_manipulation_workflow(
            _base_request(mode="real", executor="servo_j", confirm_real=True, visual=True),
            hooks,
        )

    assert events[-1] == "arm.disconnect"


def test_workflow_sync_switches_unsuccessful_execution_and_disconnected_arm() -> None:
    events: list[str] = []
    arm = SimpleNamespace(connected=True, set_allow_approx_motion=lambda _v: 0, disconnect=lambda: None)
    # Mark disconnected before finally runs to cover the connected=False branch cleanly.
    hooks, _ = _stub_hooks(events, execution_completed=False, with_sync_switches=True, arm=arm)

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

    hooks = replace(hooks, execute_real=_exec_and_drop)

    rc = run_manipulation_workflow(
        _base_request(mode="real", executor="servo_cartesian", confirm_real=True, visual=True),
        hooks,
    )

    assert rc == 1
    assert "sdk_sim_feedback" in events
    assert "kinematics.sync_hardware_switches.enter" in events
    assert "kinematics.sync_hardware_switches.exit" in events
    assert "shutdown_real_gripper" in events
    assert "mirror.hold_after_execution" in events
    assert "mirror.close" in events
    assert "arm.disconnect" not in events


def test_workflow_prepare_gripper_error_still_closes_mirror_and_disconnects() -> None:
    events: list[str] = []
    hooks, _ = _stub_hooks(events)

    def _boom(*_a: Any, **_kw: Any) -> Any:
        events.append("prepare_real_gripper_sender")
        raise RuntimeError("gripper offline")

    hooks = replace(hooks, prepare_real_gripper_sender=_boom)

    with pytest.raises(RuntimeError, match="gripper offline"):
        run_manipulation_workflow(
            _base_request(mode="real", executor="servo_j", confirm_real=True, visual=True),
            hooks,
        )

    assert "execute_real" not in events
    assert "transport.stop" in events
    assert events[-2:] == ["mirror.close", "arm.disconnect"]


def test_workflow_preflight_fail_and_sdk_sim_fail_return_1_without_motion() -> None:
    events_pre: list[str] = []
    hooks_pre, _ = _stub_hooks(events_pre, preflight_passed=False)
    assert run_manipulation_workflow(_base_request(mode="dry-run"), hooks_pre) == 1
    assert "print_preflight_violation_summary" in events_pre
    assert "connect" not in events_pre

    events_sdk: list[str] = []
    hooks_sdk, written_sdk = _stub_hooks(events_sdk, sdk_sim_passed=False)
    assert (
        run_manipulation_workflow(
            _base_request(mode="real", executor="servo_cartesian", confirm_real=True, report=None),
            hooks_sdk,
        )
        == 1
    )
    assert Path("reports/sdk_sim_xarm6_1305.json") in written_sdk
    assert "print_sdk_sim_failures" in events_sdk
    assert not any(ev.startswith("gate.approve") for ev in events_sdk)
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

    monkeypatch.setattr(pick_place, "_connect", _forbid_connect)

    with pytest.raises(SystemExit) as exc:
        pick_place.main(["--robot", robot, "--mode", "real", "--confirm-real"])
    assert exc.value.code == 2
    assert "has no enabled real gripper" in capsys.readouterr().err
    assert connected is False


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
    preflight_override: bool | None = None,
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

    monkeypatch.setattr(module, "_connect", lambda _ip: events.append("cli.connect") or fake_arm)
    monkeypatch.setattr(module, "get_robot_sn", lambda arm: arm.get_robot_sn()[1])
    monkeypatch.setattr(module, "read_tcp_offset", lambda arm: np.asarray(arm.get_tcp_offset()[1], dtype=np.float64))
    monkeypatch.setattr(
        module,
        "_model_and_hashes",
        lambda _cfg, _cal, _sn: events.append("cli.model_and_hashes") or (urdf, sha256_file(urdf), "fake-cal-sha"),
    )
    monkeypatch.setattr(
        module,
        "_backends",
        lambda cfg, path, **_kw: events.append("cli.backends") or (build_arm_controller(cfg, path), _StubCollision()),
    )

    real_validate_id = module._validate_robot_identity
    monkeypatch.setattr(
        module,
        "_validate_robot_identity",
        lambda a, c, s: (events.append("cli.validate_robot_identity"), real_validate_id(a, c, s))[1],
    )

    real_create_gate = module.create_safety_gate

    def _wrapped_gate(*args: Any, **kwargs: Any) -> Any:
        events.append("cli.create_safety_gate")
        gate = real_create_gate(*args, **kwargs)
        if preflight_override is not None:
            orig_preflight = gate.preflight

            def _preflight(program: Any, *, executor: str) -> Any:
                rep = orig_preflight(program, executor=executor)
                if preflight_override:
                    return replace(rep, passed=True, violations=())
                return replace(
                    rep,
                    passed=False,
                    violations=(SafetyViolation(ViolationType.CLEARANCE, "descend", "injected preflight failure"),),
                )

            monkeypatch.setattr(gate, "preflight", _preflight)
        orig_approve = gate.approve

        def _approve(*a: Any, **kw: Any) -> Any:
            events.append("cli.gate.approve")
            return orig_approve(*a, **kw)

        monkeypatch.setattr(gate, "approve", _approve)
        return gate

    monkeypatch.setattr(module, "create_safety_gate", _wrapped_gate)

    real_sdk_sim = module._sdk_sim_feedback
    monkeypatch.setattr(
        module,
        "_sdk_sim_feedback",
        lambda *a, **kw: events.append("cli.sdk_sim_feedback") or real_sdk_sim(*a, **kw),
    )

    real_prime = module.prime_first_movej_sample
    monkeypatch.setattr(
        module,
        "prime_first_movej_sample",
        lambda *a, **kw: events.append("cli.prime_first_movej_sample") or real_prime(*a, **kw),
    )

    real_prepare_gripper = module.prepare_real_gripper_sender
    monkeypatch.setattr(
        module,
        "prepare_real_gripper_sender",
        lambda *a, **kw: events.append("cli.prepare_real_gripper_sender") or real_prepare_gripper(*a, **kw),
    )

    real_shutdown_gripper = module.shutdown_real_gripper
    monkeypatch.setattr(
        module,
        "shutdown_real_gripper",
        lambda *a, **kw: events.append("cli.shutdown_real_gripper") or real_shutdown_gripper(*a, **kw),
    )

    clock = _FastStepClock()
    monkeypatch.setattr("ufactory.hardware.transport.time.monotonic_ns", clock.monotonic_ns)
    real_execute = module.execute_real

    def _fast_execute(approved: Any, **kwargs: Any) -> Any:
        events.append("cli.execute_real")
        kwargs.setdefault("clock", clock)
        return real_execute(approved, **kwargs)

    monkeypatch.setattr(module, "execute_real", _fast_execute)

    mirror_probe = _MirrorProbe(events=events)
    monkeypatch.setattr(module, "require_genesis_capabilities", lambda **_kw: None)
    monkeypatch.setattr(module, "_start_real_mirror", lambda *_a, **_kw: mirror_probe.make_session())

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
    assert "cli.gate.approve" not in events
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
        "cli.create_safety_gate",
        "arm.get_tcp_offset",
        "cli.sdk_sim_feedback",
        "arm.set_simulation_robot(True)",
        "arm.set_simulation_robot(False)",
        "arm.disconnect",
    ]
    indices = [events.index(step) for step in expected_order]
    assert indices == sorted(indices)
    assert "cli.gate.approve" not in events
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
        "cli.create_safety_gate",
        "arm.get_tcp_offset",
        *(["cli.sdk_sim_feedback"] if executor == "servo_cartesian" else []),
        "cli.gate.approve",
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
def test_cli_preflight_fail_stops_before_tcp_and_disconnects(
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
        preflight_override=False,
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
    assert "cli.gate.approve" not in events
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
    assert "cli.gate.approve" not in events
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

    monkeypatch.setattr(module, "execute_real", _boom)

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
def test_cli_ingress_preflight_failure_records_zero_displacements(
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

    class _IngressCollision(_StubCollision):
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
        lambda cfg, path, **_kw: (build_arm_controller(cfg, path), _IngressCollision()),
    )

    report_path = tmp_path / f"{cli_name}_{executor}_ingress_fail.json"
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
    assert "cli.gate.approve" not in events
    assert "cli.execute_real" not in events
    assert not fake_arm.connected
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["ingress"]["required"] is True
    assert report["ingress"]["passed"] is False
    assert report["ingress"]["program_sha256"]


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

    orig_validate = module.validate_sdk_simulation
    monkeypatch.setattr(
        module,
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
    assert "cli.gate.approve" not in events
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
def test_workflow_servo_j_ingress_drift_blocks_preposition_and_updates_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    drift_stage: str,
    start_offset: float,
) -> None:
    import json

    from ufactory.manipulation.commands import (
        ensure_cartesian_program_start,
        ensure_program_start,
        plan_ingress_program,
        prime_first_movej_sample,
        read_q,
    )
    from ufactory.trajectory.execution import execute_real
    from ufactory.trajectory.preflight import create_safety_gate
    from ufactory.trajectory.segments import Program, Segment

    monkeypatch.setattr("ufactory.hardware.transport.time.monotonic_ns", _FastStepClock().monotonic_ns)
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
    request = ManipulationWorkflowRequest(
        config=config,
        task_label="pick-place",
        mode="real",
        executor="servo_j",
        ip="192.0.2.10",
        calibration=tmp_path / "calib.yaml",
        report=report_path,
        default_sdk_evidence_path=tmp_path / "sdk_sim.json",
        confirm_real=True,
        sdk_sim_post_sleep_s=0.0,
    )
    hooks = ManipulationWorkflowHooks(
        build_backends=lambda _cfg, _u: (_UnitKinematics(), _StubCollision()),
        compile_program=lambda _cfg, _kin, _u, _sn: CompiledManipulationProgram(program=program, q_home=q_home),
        scene_sha256=lambda _cfg: "scene-sha",
        home_xyz_m=lambda _cfg: np.asarray([0.30, 0.00, 0.30], dtype=np.float64),
        connect=lambda _ip: fake_arm,
        get_robot_sn=lambda arm: arm.get_robot_sn()[1],
        validate_robot_identity=lambda _a, _c, _sn: None,
        model_and_hashes=lambda _c, _cal, _sn: (urdf, sha256_file(urdf), "cal-sha"),
        create_safety_gate=create_safety_gate,
        read_tcp_offset=lambda _arm: np.zeros(6, dtype=np.float64),
        check_controller_tcp_offset=lambda *_a, **_kw: None,
        plan_ingress_program=plan_ingress_program,
        ensure_program_start=ensure_program_start,
        ensure_cartesian_program_start=ensure_cartesian_program_start,
        read_q=read_q,
        prime_first_movej_sample=prime_first_movej_sample,
        prepare_real_gripper_sender=lambda *_a, **_kw: ([0.0], None),
        execute_real=execute_real,
        shutdown_real_gripper=lambda *_a, **_kw: 0,
    )

    expected_match = "moved after ingress" if drift_stage == "before_approve" else "drifted"
    with pytest.raises(RuntimeError, match=expected_match):
        run_manipulation_workflow(request, hooks)

    assert not fake_arm.connected
    assert fake_arm._servo_sample_counter == 0
    assert "arm.set_servo_angle" not in events
    assert "arm.disconnect" in events
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["ingress"]["passed"] is False
    assert report["ingress"]["required"] is (start_offset > 0.0)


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

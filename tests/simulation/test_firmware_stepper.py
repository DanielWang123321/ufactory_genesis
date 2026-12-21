"""Unit tests for the shared firmware-rate decoupled subtick stepper."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ufactory.simulation.firmware_stepper import (
    step_batched_arm_firmware_subticks,
    step_single_arm_firmware_subticks,
)


def test_single_arm_firmware_subticks_linear_interpolation_and_decoupled_hooks() -> None:
    events: list[tuple[str, Any]] = []
    arm_targets: list[np.ndarray] = []
    arm_qds: list[np.ndarray | None] = []
    arm_dts: list[float] = []
    actuator_dts: list[float] = []
    post_dts: list[float] = []
    monitor_calls: list[dict[str, Any]] = []

    class _Monitor:
        def observe_and_raise(self, scene: Any, **kwargs: Any) -> None:
            events.append(("monitor", kwargs["dt_s"]))
            monitor_calls.append({"scene": scene, **kwargs})

    scene = SimpleNamespace(step=lambda: events.append(("scene", None)))
    robot = object()
    q_prev = np.array([0.0, 1.0], dtype=np.float64)
    q_target = np.array([1.0, 3.0], dtype=np.float64)
    target_qd = np.array([5.0, 10.0], dtype=np.float64)

    def _arm_step(q_sub: np.ndarray, qd_sub: np.ndarray | None, dt_s: float) -> None:
        events.append(("arm", q_sub.copy()))
        arm_targets.append(q_sub.copy())
        arm_qds.append(None if qd_sub is None else qd_sub.copy())
        arm_dts.append(dt_s)

    def _actuator_step(dt_s: float) -> str:
        events.append(("actuator", dt_s))
        actuator_dts.append(dt_s)
        return f"act-{len(actuator_dts)}"

    def _post_step(dt_s: float) -> None:
        events.append(("post", dt_s))
        post_dts.append(dt_s)

    out = step_single_arm_firmware_subticks(
        scene,
        robot,
        [0, 1],
        q_prev=q_prev,
        q_target=q_target,
        target_qd=target_qd,
        n_phys=5,
        sim_dt=0.004,
        arm_step=_arm_step,
        actuator_step=_actuator_step,
        post_step=_post_step,
        arm_collision_monitor=_Monitor(),
        phase="descend",
        tick=7,
    )

    assert out == "act-5"
    assert len(arm_targets) == 5
    for idx, q_sub in enumerate(arm_targets, start=1):
        np.testing.assert_allclose(q_sub, q_prev + (idx / 5.0) * (q_target - q_prev), atol=1e-12)
    assert len(arm_qds) == 5
    for qd_sub in arm_qds:
        assert qd_sub is not None
        np.testing.assert_allclose(qd_sub, target_qd)
    assert arm_dts == [pytest.approx(0.004)] * 5
    assert actuator_dts == [pytest.approx(0.004)] * 5
    assert post_dts == [pytest.approx(0.004)] * 5
    assert len(monitor_calls) == 5
    assert all(call["phase"] == "descend" and call["tick"] == 7 for call in monitor_calls)
    assert [tag for tag, _ in events[:5]] == ["arm", "actuator", "scene", "post", "monitor"]

    arm_targets.clear()
    arm_qds.clear()
    step_single_arm_firmware_subticks(
        scene,
        robot,
        [0, 1],
        q_prev=None,
        q_target=q_target,
        n_phys=1,
        sim_dt=0.005,
        arm_step=_arm_step,
    )
    assert len(arm_targets) == 1
    assert arm_qds == [None]
    np.testing.assert_allclose(arm_targets[0], q_target)

    for bad_dt in (0.0, -0.004, math.nan, math.inf):
        with pytest.raises(ValueError, match="sim_dt"):
            step_single_arm_firmware_subticks(
                scene,
                robot,
                [0, 1],
                q_prev=q_prev,
                q_target=q_target,
                sim_dt=bad_dt,
            )


def test_batched_arm_firmware_subticks_lerp_and_visualizer_scheduling() -> None:
    torch = pytest.importorskip("torch")
    pd_targets: list[torch.Tensor] = []
    step_calls: list[bool] = []
    actuator_dts: list[float] = []

    robot = SimpleNamespace(
        control_dofs_position=lambda q, _idx: pd_targets.append(q.clone()),
        get_dofs_position=lambda _idx: torch.zeros((2, 3), dtype=torch.float32),
        get_dofs_velocity=lambda _idx: torch.zeros((2, 3), dtype=torch.float32),
    )
    scene = SimpleNamespace(step=lambda update_visualizer=True: step_calls.append(bool(update_visualizer)))
    q_prev = torch.zeros((2, 3), dtype=torch.float32)
    q_target = torch.tensor([[1.0, 2.0, -1.0], [0.5, -0.5, 1.5]], dtype=torch.float32)

    last = step_batched_arm_firmware_subticks(
        scene,
        robot,
        [0, 1, 2],
        q_prev=q_prev,
        q_target=q_target,
        n_phys=5,
        sim_dt=0.004,
        actuator_step=lambda dt_s: actuator_dts.append(dt_s) or f"step-{len(actuator_dts)}",
        update_visualizer=True,
    )
    assert last == "step-5"
    assert len(pd_targets) == 5
    for idx, q_sub in enumerate(pd_targets, start=1):
        torch.testing.assert_close(q_sub, torch.lerp(q_prev, q_target, idx / 5.0))
    assert step_calls == [False, False, False, False, True]
    assert actuator_dts == [pytest.approx(0.004)] * 5

    servo_calls: list[tuple[torch.Tensor, float]] = []
    applied: list[str] = []

    class _FakeServo:
        def step(self, q_sub: torch.Tensor, q_meas: torch.Tensor, qd_meas: torch.Tensor, **kwargs: Any) -> str:
            del q_meas, qd_meas
            servo_calls.append((q_sub.clone(), float(kwargs["dt_s"])))
            return "out"

        def apply(self, _robot: Any, _idx: Any, out: str) -> None:
            applied.append(out)

    step_calls.clear()
    step_batched_arm_firmware_subticks(
        scene,
        robot,
        [0, 1, 2],
        q_prev=q_prev,
        q_target=q_target,
        target_qd=torch.ones((2, 3), dtype=torch.float32),
        n_phys=4,
        sim_dt=0.005,
        arm_servo=_FakeServo(),  # type: ignore[arg-type]
        update_visualizer=False,
    )
    assert len(servo_calls) == 4
    assert applied == ["out"] * 4
    assert all(dt == pytest.approx(0.005) for _, dt in servo_calls)
    assert step_calls == [False, False, False, False]

    with pytest.raises(ValueError, match="sim_dt"):
        step_batched_arm_firmware_subticks(
            scene,
            robot,
            [0, 1, 2],
            q_prev=q_prev,
            q_target=q_target,
            sim_dt=0.0,
        )


def test_single_arm_firmware_subticks_pre_step_stop_gate_and_substep_metadata() -> None:
    torch = pytest.importorskip("torch")
    from ufactory.control import ERROR_COLLISION, STATE_READY, STATE_STOP, ArmController
    from ufactory.simulation import ArmCollisionMonitor, ArmCollisionMonitorConfig, CollisionMonitorError

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl.dynamics is not None
    q_now = torch.zeros((1, 6), dtype=torch.float32)
    held_cmds: list[np.ndarray] = []

    class _FakeRobot:
        def __init__(self) -> None:
            self.n_envs = 1

        def get_dofs_position(self, _idx: list[int]) -> torch.Tensor:
            return q_now

        def get_dofs_velocity(self, _idx: list[int]) -> torch.Tensor:
            return torch.full((1, 6), 0.5, dtype=torch.float32)

        def get_dofs_control_force(self, _idx: list[int]) -> torch.Tensor:
            tau_nom = ctrl.dynamics.inverse_dynamics(np.zeros(6), np.full(6, 0.5), np.zeros(6), include_friction=True)  # type: ignore[union-attr]
            tau_bad = tau_nom.copy()
            tau_bad[0] += 25.0
            return torch.as_tensor(tau_bad, dtype=torch.float32).unsqueeze(0)

        def get_dofs_frictionloss(self, _idx: list[int]) -> torch.Tensor:
            return torch.as_tensor(ctrl.dynamics.frictionloss, dtype=torch.float32)  # type: ignore[union-attr]

        def control_dofs_position(self, target: torch.Tensor, _idx: list[int]) -> None:
            held_cmds.append(target.detach().cpu().numpy().reshape(-1).copy())

    scene_steps = 0
    arm_calls = 0
    act_calls = 0

    def _scene_step() -> None:
        nonlocal scene_steps
        scene_steps += 1

    scene = SimpleNamespace(step=_scene_step)

    def _arm_step(_q_sub: np.ndarray, _qd_sub: np.ndarray | None, _dt: float) -> None:
        nonlocal arm_calls
        arm_calls += 1

    def _actuator_step(_dt: float) -> str:
        nonlocal act_calls
        act_calls += 1
        return f"act-{act_calls}"

    robot = _FakeRobot()
    mon = ArmCollisionMonitor(robot, list(range(6)), ctrl, ArmCollisionMonitorConfig(sensitivity=3))
    # Build credits cleanly over 37 substeps (148 ms), then collide on substep 3 of a 5-substep tick
    for k in range(7):
        step_single_arm_firmware_subticks(
            scene,
            robot,
            list(range(6)),
            q_prev=np.zeros(6),
            q_target=np.full(6, 0.1),
            n_phys=5,
            sim_dt=0.004,
            arm_step=_arm_step,
            actuator_step=_actuator_step,
            arm_controller=ctrl,
            arm_collision_monitor=mon,
            phase="move",
            tick=k,
        )
    # 2 more substeps (36, 37) still ok, 3rd substep (38) triggers C31
    assert ctrl.error_code == 0
    with pytest.raises(CollisionMonitorError) as exc_info:
        step_single_arm_firmware_subticks(
            scene,
            robot,
            list(range(6)),
            q_prev=np.zeros(6),
            q_target=np.full(6, 0.2),
            n_phys=5,
            sim_dt=0.004,
            arm_step=_arm_step,
            actuator_step=_actuator_step,
            arm_controller=ctrl,
            arm_collision_monitor=mon,
            phase="move",
            tick=7,
        )
    assert exc_info.value.substep == 3
    assert exc_info.value.substeps_per_tick == 5
    assert exc_info.value.substep_dt_s == pytest.approx(0.004)
    assert exc_info.value.last_actuator_output == f"act-{act_calls}"
    assert exc_info.value.error_code == ERROR_COLLISION == 31

    # Entering another tick while faulted must trip BEFORE any arm_step, actuator_step, or scene.step
    arm_before, act_before, steps_before, cmds_before = arm_calls, act_calls, scene_steps, len(held_cmds)
    with pytest.raises(CollisionMonitorError) as exc_pre:
        step_single_arm_firmware_subticks(
            scene,
            robot,
            list(range(6)),
            q_prev=np.zeros(6),
            q_target=np.full(6, 0.9),
            n_phys=5,
            sim_dt=0.004,
            arm_step=_arm_step,
            actuator_step=_actuator_step,
            arm_controller=ctrl,
            arm_collision_monitor=None,
            phase="next",
            tick=0,
        )
    assert exc_pre.value.substep == 0
    assert exc_pre.value.error_code == ERROR_COLLISION == 31
    assert arm_calls == arm_before
    assert act_calls == act_before
    assert scene_steps == steps_before
    assert len(held_cmds) == cmds_before + 1
    assert ctrl.state == STATE_STOP
    assert ctrl.clean_error() == 0
    assert ctrl.state == STATE_READY


def test_single_arm_firmware_subticks_on_collision_trigger_fires_before_rebound() -> None:
    torch = pytest.importorskip("torch")
    from ufactory.control import ArmController
    from ufactory.simulation import ArmCollisionMonitor, ArmCollisionMonitorConfig, CollisionMonitorError

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl.dynamics is not None

    q0 = np.array([0.04, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    ctrl.reset_state(q0)
    tau_bad = ctrl.dynamics.inverse_dynamics(q0, np.full(6, 0.5), np.zeros(6), include_friction=True)
    tau_bad[0] += 25.0

    class _ReboundRobot:
        def __init__(self) -> None:
            self.n_envs = 1
            self.q = torch.as_tensor(q0, dtype=torch.float32).unsqueeze(0)
            self.qd = torch.full((1, 6), 0.5, dtype=torch.float32)

        def get_dofs_position(self, _idx: list[int]) -> torch.Tensor:
            return self.q

        def get_dofs_velocity(self, _idx: list[int]) -> torch.Tensor:
            return self.qd

        def get_dofs_control_force(self, _idx: list[int]) -> torch.Tensor:
            return torch.as_tensor(tau_bad, dtype=torch.float32).unsqueeze(0)

        def get_dofs_frictionloss(self, _idx: list[int]) -> torch.Tensor:
            return torch.as_tensor(ctrl.dynamics.frictionloss, dtype=torch.float32)  # type: ignore[union-attr]

        def control_dofs_position(self, target: torch.Tensor, _idx: list[int]) -> None:
            self.q = target.clone()

    robot = _ReboundRobot()
    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.10),
    )
    scene = SimpleNamespace(step=lambda: None)
    captured: list[tuple[float, int, int, Any]] = []

    def _on_trigger(_res: Any, sub_idx: int, steps: int, last_out: Any) -> None:
        q_now = float(robot.get_dofs_position(list(range(6)))[0, 0].item())
        captured.append((q_now, sub_idx, steps, last_out))

    for k in range(7):
        step_single_arm_firmware_subticks(
            scene,
            robot,
            list(range(6)),
            q_prev=q0,
            q_target=q0,
            n_phys=5,
            sim_dt=0.004,
            arm_step=lambda *_a: None,
            actuator_step=lambda _dt, _k=k: f"out-{_k}",
            arm_controller=ctrl,
            arm_collision_monitor=mon,
            phase="move",
            tick=k,
            on_collision_trigger=_on_trigger,
        )

    assert captured == []
    with pytest.raises(CollisionMonitorError):
        step_single_arm_firmware_subticks(
            scene,
            robot,
            list(range(6)),
            q_prev=q0,
            q_target=q0,
            n_phys=5,
            sim_dt=0.004,
            arm_step=lambda *_a: None,
            actuator_step=lambda _dt: "out-trigger",
            arm_controller=ctrl,
            arm_collision_monitor=mon,
            phase="move",
            tick=7,
            on_collision_trigger=_on_trigger,
        )

    assert len(captured) == 1
    q_at_trigger, sub_idx, steps, last_out = captured[0]
    assert q_at_trigger == pytest.approx(0.04, abs=1e-6)
    assert sub_idx == 3
    assert steps == 5
    assert last_out == "out-trigger"
    # After rebound finished, robot moved -0.05 rad
    assert float(robot.q[0, 0].item()) == pytest.approx(-0.01, abs=1e-5)


def test_single_arm_firmware_subticks_none_q_target_runs_actuator_only() -> None:
    events: list[tuple[str, float]] = []
    scene = SimpleNamespace(step=lambda: events.append(("scene", 0.0)))
    out = step_single_arm_firmware_subticks(
        scene,
        object(),
        [0, 1],
        q_prev=None,
        q_target=None,
        n_phys=3,
        sim_dt=0.004,
        actuator_step=lambda dt_s: events.append(("act", dt_s)) or f"a-{len(events)}",
        post_step=lambda dt_s: events.append(("post", dt_s)),
    )
    assert [tag for tag, _ in events] == ["act", "scene", "post"] * 3
    assert out == "a-7"


def test_single_arm_firmware_subticks_default_arm_step_and_mid_subtick_stop() -> None:
    torch = pytest.importorskip("torch")
    from ufactory.control import ERROR_COLLISION, STATE_STOP, ArmController
    from ufactory.simulation import CollisionMonitorError

    # 1. arm_step=None, arm_servo=None routes to robot.control_dofs_position with linear interpolation
    pd_targets: list[np.ndarray] = []
    robot_pd = SimpleNamespace(control_dofs_position=lambda q, _idx: pd_targets.append(np.asarray(q, dtype=np.float64)))
    scene = SimpleNamespace(step=lambda: None)
    q_prev = np.array([0.0, 1.0], dtype=np.float64)
    q_target = np.array([0.3, 1.6], dtype=np.float64)
    step_single_arm_firmware_subticks(
        scene,
        robot_pd,
        [0, 1],
        q_prev=q_prev,
        q_target=q_target,
        n_phys=3,
        sim_dt=0.004,
    )
    assert len(pd_targets) == 3
    for idx, q_sub in enumerate(pd_targets, start=1):
        np.testing.assert_allclose(q_sub, q_prev + (idx / 3.0) * (q_target - q_prev), atol=1e-12)

    # 2. arm_step=None with fake arm_servo routes to step_arm_servo
    servo_steps: list[tuple[np.ndarray, float]] = []
    applied: list[str] = []

    class _FakeServo:
        num_envs = 1
        dof = 2

        def step(self, q_sub, _q_meas, _qd_meas, *, dt_s, **_kw):
            servo_steps.append((np.asarray(q_sub, dtype=np.float64), float(dt_s)))
            return "srv-out"

        def apply(self, _robot, _idx, out):
            applied.append(out)

    robot_srv = SimpleNamespace(
        get_dofs_position=lambda _idx: torch.zeros((1, 2)),
        get_dofs_velocity=lambda _idx: torch.zeros((1, 2)),
    )
    step_single_arm_firmware_subticks(
        scene,
        robot_srv,
        [0, 1],
        q_prev=q_prev,
        q_target=q_target,
        n_phys=2,
        sim_dt=0.005,
        arm_servo=_FakeServo(),  # type: ignore[arg-type]
    )
    assert len(servo_steps) == 2
    assert applied == ["srv-out", "srv-out"]

    # 3. Mid-subtick stop in post_step halts before substep 3 executes
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    held: list[np.ndarray] = []
    robot_halt = SimpleNamespace(
        n_envs=1,
        get_dofs_position=lambda _idx: torch.zeros((1, 6)),
        control_dofs_position=lambda tgt, _idx: held.append(np.asarray(tgt, dtype=np.float64)),
    )
    counts = {"arm": 0, "act": 0, "scene": 0}

    def _arm_step(*_a):
        counts["arm"] += 1

    def _act_step(_dt):
        counts["act"] += 1
        return f"act-{counts['act']}"

    def _scene_step():
        counts["scene"] += 1

    def _post_step(_dt):
        if counts["scene"] == 2:
            ctrl._error_code = ERROR_COLLISION
            ctrl._state = STATE_STOP

    with pytest.raises(CollisionMonitorError) as exc_info:
        step_single_arm_firmware_subticks(
            SimpleNamespace(step=_scene_step),
            robot_halt,
            list(range(6)),
            q_prev=np.zeros(6),
            q_target=np.full(6, 0.1),
            n_phys=3,
            sim_dt=0.004,
            arm_step=_arm_step,
            actuator_step=_act_step,
            post_step=_post_step,
            arm_controller=ctrl,
            phase="mid",
            tick=4,
        )
    assert exc_info.value.substep == 2
    assert exc_info.value.last_actuator_output == "act-2"
    assert counts == {"arm": 2, "act": 2, "scene": 2}
    assert len(held) == 1

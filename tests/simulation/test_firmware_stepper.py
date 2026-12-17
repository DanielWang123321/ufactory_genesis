"""Unit tests for the shared firmware-rate decoupled subtick stepper."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ufactory.simulation.firmware_stepper import (  # noqa: E402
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

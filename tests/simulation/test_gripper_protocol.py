"""Tests for the thin simulation gripper protocol and capability boundaries."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from ufactory.robots.capabilities import END_EFFECTOR_CAPABILITIES, GripperActuationKind
from ufactory.simulation import (
    BinaryGripperCommand,
    ContinuousGripperCommand,
    GripperSetpointCommand,
    GripperSimCapabilities,
    SimGripperProtocol,
    SuctionCommand,
    sim_capabilities_for,
)


def test_all_registered_end_effectors_map_to_explicit_actuation_families() -> None:
    expected = {
        "gripper_g2": (GripperActuationKind.LINKAGE_SERVO, True, False, False, True, (0.0, 84.0)),
        "robotiq_2f_85": (GripperActuationKind.LINKAGE_SERVO, True, False, False, True, (0.0, 85.0)),
        "robotiq_2f_140": (GripperActuationKind.LINKAGE_SERVO, True, False, False, True, (0.0, 140.0)),
        "bio_gripper_g2": (GripperActuationKind.LEAD_SCREW_PARALLEL, True, False, False, True, (71.0, 150.0)),
        "lite6_gripper": (GripperActuationKind.PNEUMATIC_BINARY, False, True, False, False, (20.0, 38.0)),
        "vacuum_gripper": (GripperActuationKind.PNEUMATIC_SUCTION, False, True, True, False, None),
        "lite6_vacuum_gripper": (GripperActuationKind.PNEUMATIC_SUCTION, False, True, True, False, None),
    }
    assert set(END_EFFECTOR_CAPABILITIES) == set(expected)
    for name, (kind, cont, binary, zero_dof, force_conf, gap_range) in expected.items():
        caps = sim_capabilities_for(name)
        assert caps.actuation_kind is kind
        assert caps.controls_gap is cont
        assert caps.controls_speed is cont
        assert caps.controls_force is cont
        assert caps.binary_only is binary
        assert caps.zero_dof is zero_dof
        assert caps.has_contact_force_confirmation is force_conf
        if gap_range is None:
            assert caps.gap_range_mm is None
        else:
            assert caps.gap_range_mm == pytest.approx(gap_range)


def test_capability_and_command_validation_rejects_inconsistent_contracts() -> None:
    with pytest.raises(ValueError, match="zero_dof"):
        GripperSimCapabilities(
            actuation_kind=GripperActuationKind.PNEUMATIC_SUCTION,
            controls_gap=True,
            controls_speed=False,
            controls_force=False,
            binary_only=True,
            zero_dof=True,
            has_contact_force_confirmation=False,
            gap_range_mm=None,
        )
    with pytest.raises(ValueError, match="binary_only"):
        GripperSimCapabilities(
            actuation_kind=GripperActuationKind.PNEUMATIC_BINARY,
            controls_gap=False,
            controls_speed=True,
            controls_force=False,
            binary_only=True,
            zero_dof=False,
            has_contact_force_confirmation=False,
            gap_range_mm=(20.0, 38.0),
        )
    assert GripperSetpointCommand is ContinuousGripperCommand
    with pytest.raises(ValueError, match="at most one"):
        GripperSetpointCommand(gap_mm=30.0, speed_percent=50.0, speed_mm_s=100.0)
    with pytest.raises(ValueError, match="finite"):
        GripperSetpointCommand(gap_mm=math.nan)
    with pytest.raises(TypeError, match="bool"):
        BinaryGripperCommand(open=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        SuctionCommand(suction_on=0)  # type: ignore[arg-type]


def test_linkage_adapters_implement_sim_gripper_protocol_and_preserve_command_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from ufactory.simulation.g2_adapter import G2GenesisController
    from ufactory.simulation.robotiq_adapter import RobotiqGenesisController

    class _FakeJoint:
        def __init__(self, idx: int) -> None:
            self.dofs_idx_local = [idx]

    class _FakeRobot:
        def __init__(self, drive_name: str) -> None:
            self._joints = {drive_name: _FakeJoint(0)}
            self._q = torch.tensor([[0.2]], dtype=torch.float64)
            self._v = torch.tensor([[0.0]], dtype=torch.float64)
            self.force_ranges: list[tuple[float, float]] = []

        def get_joint(self, name: str) -> _FakeJoint:
            return self._joints[name]

        def get_dofs_position(self, idx: list[int]) -> torch.Tensor:
            return self._q

        def get_dofs_velocity(self, idx: list[int]) -> torch.Tensor:
            return self._v

        def set_dofs_force_range(self, lo: torch.Tensor, hi: torch.Tensor, idx: list[int]) -> None:
            self.force_ranges.append((float(lo[0]), float(hi[0])))

        def control_dofs_position_velocity(self, pos: torch.Tensor, vel: torch.Tensor, idx: list[int]) -> None:
            self._last_ctrl = (pos, vel, idx)

    left = SimpleNamespace()
    right = SimpleNamespace()

    for cls, kwargs, expected_gap_mm in (
        (G2GenesisController, {}, 40.0),
        (RobotiqGenesisController, {"variant": "robotiq_2f_85"}, 45.0),
    ):
        robot = _FakeRobot("robotiq_2f_85_drive_joint" if "variant" in kwargs else "drive_joint")
        adapter = cls(robot, left, right, **kwargs)
        assert isinstance(adapter, SimGripperProtocol)
        assert adapter.capabilities.actuation_kind is GripperActuationKind.LINKAGE_SERVO
        monkeypatch.setattr(adapter, "gap_mm", lambda g=expected_gap_mm: float(g))

        seen_commands: list[tuple[float, float, float]] = []
        orig_command = adapter.command

        def spy_command(
            pos: float,
            speed: float = 50.0,
            force: float = 50.0,
            *,
            _orig=orig_command,
            _seen=seen_commands,
        ) -> None:
            _seen.append((pos, speed, force))
            _orig(pos, speed, force)

        monkeypatch.setattr(adapter, "command", spy_command)
        adapter.send_command(GripperSetpointCommand(gap_mm=24.0, speed_percent=30.0, force_percent=70.0))
        assert seen_commands == [(24.0, 30.0, 70.0)]
        adapter.send_command(ContinuousGripperCommand(gap_mm=30.0, speed_mm_s=90.0, force_percent=40.0))
        assert len(seen_commands) == 2 and 0.0 < seen_commands[-1][1] <= 100.0
        with pytest.raises(TypeError, match="GripperSetpointCommand"):
            adapter.send_command(BinaryGripperCommand(open=True))
        with pytest.raises(TypeError, match="ContinuousGripperCommand"):
            adapter.send_command(SuctionCommand(suction_on=False))

        adapter.apply(0.02)
        sample = adapter.sample_state()
        assert sample.actuation_kind is GripperActuationKind.LINKAGE_SERVO
        assert sample.gap_mm == pytest.approx(expected_gap_mm)
        assert "torque_limit_nm" in sample.extra

        adapter.reset(GripperSetpointCommand(gap_mm=20.0))
        assert float(adapter.controller.reference_gap_mm[0]) == pytest.approx(20.0)


def test_lite6_pneumatic_adapter_binary_protocol_and_contact_latch() -> None:
    import numpy as np

    from ufactory.simulation.pneumatic_gripper import Lite6PneumaticSimGripper

    class _FakeLink:
        def __init__(self, idx: int) -> None:
            self.idx = idx

    class _FakeSensor:
        def __init__(self, force: tuple[float, float, float]) -> None:
            self.force = np.asarray(force, dtype=np.float64)

        def read(self) -> np.ndarray:
            return self.force

    class _FakeRobot:
        def __init__(self) -> None:
            self.q = 0.0045
            self.ctrl_calls: list[tuple[np.ndarray, list[int]]] = []
            self.force_calls: list[tuple[np.ndarray, list[int]]] = []

        def get_dofs_position(self, idx: list[int]) -> np.ndarray:
            return np.full((1, len(idx)), self.q, dtype=np.float64)

        def control_dofs_position(self, target, idx: list[int]) -> None:
            self.ctrl_calls.append((np.asarray(target, dtype=np.float64), list(idx)))

        def control_dofs_force(self, target, idx: list[int]) -> None:
            self.force_calls.append((np.asarray(target, dtype=np.float64), list(idx)))

    robot = _FakeRobot()
    left_sensor = _FakeSensor((0.0, 0.0, 0.0))
    right_sensor = _FakeSensor((0.0, 1.0, 0.0))
    sim_grip = Lite6PneumaticSimGripper(
        robot,
        drive_dof_idx=[6],
        all_dof_idx=[6, 7],
        left_finger=_FakeLink(10),
        right_finger=_FakeLink(11),
        left_contact_sensor=left_sensor,
        right_contact_sensor=right_sensor,
        open_dof_idx=[6, 7],
    )
    assert isinstance(sim_grip, SimGripperProtocol)
    assert sim_grip.capabilities.actuation_kind is GripperActuationKind.PNEUMATIC_BINARY
    assert sim_grip.capabilities.binary_only is True
    assert not sim_grip.capabilities.controls_speed
    assert not sim_grip.capabilities.controls_force
    assert not sim_grip.capabilities.controls_gap

    with pytest.raises(TypeError, match="BinaryGripperCommand"):
        sim_grip.send_command(ContinuousGripperCommand(gap_mm=25.0, speed_percent=50.0))
    with pytest.raises(TypeError, match="BinaryGripperCommand"):
        sim_grip.send_command(SuctionCommand(suction_on=True))

    sim_grip.send_command(BinaryGripperCommand(open=False))
    sim_grip.apply()
    assert robot.ctrl_calls[-1][1] == [6]
    assert float(robot.ctrl_calls[-1][0].reshape(-1)[0]) == pytest.approx(0.0)
    # Single-finger contact or non-finite force readings must not latch.
    assert sim_grip.observe_and_latch_contact() is None
    assert sim_grip.contact_latched is False

    for invalid_force in (
        (math.nan, 0.0, 0.0),
        (0.0, math.inf, 0.0),
        (0.0, 0.0, -math.inf),
        (1.5e308, 1.5e308, 0.0),
    ):
        left_sensor.force = np.array(invalid_force, dtype=np.float64)
        assert sim_grip.observe_and_latch_contact() is None
        assert sim_grip.contact_latched is False

    left_sensor.force = np.array((0.0, -1.0, 0.0), dtype=np.float64)
    latched = sim_grip.observe_and_latch_contact()
    assert latched is not None
    assert sim_grip.contact_latched is True
    sim_grip.apply()
    assert float(robot.ctrl_calls[-1][0].reshape(-1)[0]) == pytest.approx(latched)

    sample = sim_grip.sample_state()
    assert sample.actuation_kind is GripperActuationKind.PNEUMATIC_BINARY
    assert sample.is_open is False
    assert sample.contact_latched is True
    assert sample.gap_mm is not None and 20.0 <= sample.gap_mm <= 38.0

    sim_grip.send_command(BinaryGripperCommand(open=True))
    assert sim_grip.contact_latched is False
    sim_grip.apply()
    assert robot.ctrl_calls[-1][1] == [6, 7]
    sim_grip.release_passive_dofs()
    assert robot.force_calls[-1][1] == [7]

    with pytest.raises(TypeError, match="BinaryGripperCommand"):
        sim_grip.reset(SuctionCommand(suction_on=True))
    sim_grip.reset(BinaryGripperCommand(open=True))
    assert sim_grip.is_open is True


def test_vacuum_suction_adapter_protocol_and_sim_executor_zero_dof_path(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from ufactory.robots.capabilities import gripper_mode_error
    from ufactory.simulation.pneumatic_gripper import VacuumSuctionSimGripper

    # Preserved decision 1A: CLI --mode sim remains blocked for vacuum_gripper.
    assert gripper_mode_error("pick_place", "xarm6", "vacuum_gripper", "sim") is not None

    class _FakeSolver:
        def __init__(self) -> None:
            self.added: list[tuple[int, int]] = []
            self.deleted: list[tuple[int, int]] = []

        def add_weld_constraint(self, a: int, b: int) -> None:
            self.added.append((a, b))

        def delete_weld_constraint(self, a: int, b: int) -> None:
            self.deleted.append((a, b))

    class _MovingLink:
        def __init__(self, idx: int, pos: tuple[float, float, float]) -> None:
            self.idx = idx
            self.pos = np.array([pos], dtype=np.float64)
            self.links = [self]

        def get_pos(self) -> np.ndarray:
            return self.pos

        def get_vel(self) -> np.ndarray:
            return np.zeros((1, 3), dtype=np.float64)

    robot = SimpleNamespace(
        _solver=_FakeSolver(),
        get_dofs_position=lambda idx: np.zeros((1, len(idx)), dtype=np.float64),
        control_dofs_position=lambda *args: None,
    )
    tip = _MovingLink(15, (0.30, 0.0, 0.20))
    obj = _MovingLink(25, (0.30, 0.0, 0.015))

    suction = VacuumSuctionSimGripper(robot, tip, obj=obj, attach_dist_m=0.03, variant="vacuum_gripper")
    assert isinstance(suction, SimGripperProtocol)
    assert suction.capabilities.actuation_kind is GripperActuationKind.PNEUMATIC_SUCTION
    assert suction.capabilities.zero_dof is True
    assert suction.capabilities.gap_range_mm is None

    with pytest.raises(TypeError, match="SuctionCommand"):
        suction.send_command(ContinuousGripperCommand(gap_mm=10.0))
    with pytest.raises(TypeError, match="SuctionCommand"):
        suction.send_command(BinaryGripperCommand(open=False))

    # Too far initially: suction on must not attach.
    suction.send_command(SuctionCommand(suction_on=True))
    assert suction.apply() is False
    assert robot._solver.added == []

    # Descend to proximity threshold: weld attaches cleanly.
    tip.pos = np.array([[0.30, 0.0, 0.025]], dtype=np.float64)
    assert suction.apply() is True
    assert robot._solver.added == [(15, 25)]
    sample = suction.sample_state()
    assert sample.suction_on is True
    assert sample.attached is True
    assert sample.nozzle_distance_mm == pytest.approx(10.0)

    # Suction off detaches weld.
    suction.send_command(SuctionCommand(suction_on=False))
    assert suction.attached is False
    assert robot._solver.deleted == [(15, 25)]

    # Verify sim_executor drives a 0-DOF vacuum context cleanly when suction_on is engaged.
    torch = pytest.importorskip("torch")
    pytest.importorskip("genesis")
    from ufactory.robots.runtime import VACUUM_GRIPPER_PARAMS
    from ufactory.trajectory import sim_executor
    from ufactory.trajectory.segments import Program, Segment

    monkeypatch.setattr(sim_executor.gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(sim_executor.gs, "tc_float", torch.float32, raising=False)
    monkeypatch.setattr(sim_executor, "assert_finite_replay_state", lambda *a, **kw: None)

    class _MovingTensorLink:
        def __init__(self, idx: int, pos: tuple[float, float, float]) -> None:
            self.idx = idx
            self.pos = torch.tensor([pos], dtype=torch.float32)
            self.links = [self]

        def get_pos(self) -> Any:
            return self.pos

        def get_vel(self) -> Any:
            return torch.zeros((1, 3), dtype=torch.float32)

    robot2 = SimpleNamespace(
        _solver=_FakeSolver(),
        get_dofs_position=lambda idx: torch.zeros((1, len(idx)), dtype=torch.float32),
        control_dofs_position=lambda target, idx: (
            (_ for _ in ()).throw(AssertionError("unexpected gripper DOF cmd")) if not idx else None
        ),
    )
    tip2 = _MovingTensorLink(15, (0.30, 0.0, 0.02))
    obj2 = _MovingTensorLink(25, (0.30, 0.0, 0.015))
    ctx = SimpleNamespace(
        robot=robot2,
        scene=SimpleNamespace(step=lambda: None),
        obj=obj2,
        ik_link=tip2,
        arm_dof_idx=[0],
        gripper_dof_idx=[],
        all_gripper_dof_idx=[],
        home_qpos=np.zeros(1),
        gripper=VACUUM_GRIPPER_PARAMS,
        sim_gripper=VacuumSuctionSimGripper(robot2, tip2, obj=obj2, attach_dist_m=0.03),
        place_pos_base=(0.30, 0.0, 0.015),
        home_pos_base=(0.30, 0.0, 0.20),
        base_to_world=lambda p: list(p),
    )
    program = Program(
        rate=50.0,
        segments=[
            Segment("gripper", 0.02, 0.0, 0.0, gap_start=1.0, gap_end=0.0, label="grip"),
            Segment("gripper", 0.02, 0.0, 0.0, gap_start=0.0, gap_end=1.0, label="release"),
        ],
    )
    report = sim_executor.replay_sim(program, ctx, final_metric_settle_s=0.0)
    assert report.completed
    assert robot2._solver.added == [(15, 25)]
    assert robot2._solver.deleted == [(15, 25)]


def test_bio_g2_controller_implements_lead_screw_parallel_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    from ufactory.simulation.bio_g2_adapter import BioG2GenesisController
    from ufactory.simulation.bio_g2_model import LEFT_JOINT, RIGHT_JOINT

    class _FakeJoint:
        def __init__(self, idx: int) -> None:
            self.dofs_idx_local = [idx]

    class _FakeRobot:
        def __init__(self) -> None:
            self._joints = {RIGHT_JOINT: _FakeJoint(6), LEFT_JOINT: _FakeJoint(7)}
            self._q = np.array([0.0395, -0.0395], dtype=np.float64)
            self._v = np.zeros(2, dtype=np.float64)
            self.force_ranges: list[tuple[list[float], list[float]]] = []
            self.servos: list[tuple[list[float], list[float]]] = []

        def get_joint(self, name: str) -> _FakeJoint:
            return self._joints[name]

        def set_dofs_kp(self, *_args) -> None:
            pass

        def set_dofs_kv(self, *_args) -> None:
            pass

        def set_dofs_damping(self, *_args) -> None:
            pass

        def set_dofs_frictionloss(self, *_args) -> None:
            pass

        def get_dofs_position(self, _idx: list[int]) -> np.ndarray:
            return self._q

        def get_dofs_velocity(self, _idx: list[int]) -> np.ndarray:
            return self._v

        def set_dofs_position(self, values, _idx: list[int]) -> None:
            self._q = np.asarray(values, dtype=np.float64)

        def set_dofs_velocity(self, values, _idx: list[int]) -> None:
            self._v = np.asarray(values, dtype=np.float64)

        def set_dofs_force_range(self, lo, hi, _idx: list[int]) -> None:
            self.force_ranges.append((list(lo), list(hi)))

        def control_dofs_position_velocity(self, pos, vel, _idx: list[int]) -> None:
            self.servos.append((list(pos), list(vel)))

    ctrl = BioG2GenesisController(_FakeRobot(), initial_position_mm=150.0)
    assert isinstance(ctrl, SimGripperProtocol)
    assert ctrl.capabilities.actuation_kind is GripperActuationKind.LEAD_SCREW_PARALLEL
    assert ctrl.capabilities.controls_gap and ctrl.capabilities.controls_speed and ctrl.capabilities.controls_force
    assert ctrl.capabilities.gap_range_mm == pytest.approx((71.0, 150.0))

    seen: list[tuple[float, dict[str, Any]]] = []
    orig_cmd = ctrl.command

    def spy(pos: float, *args, **kwargs) -> None:
        seen.append((pos, kwargs))
        orig_cmd(pos, *args, **kwargs)

    monkeypatch.setattr(ctrl, "command", spy)
    ctrl.send_command(ContinuousGripperCommand(gap_mm=85.0, speed_mm_s=150.0, force_percent=60.0))
    assert seen[-1][0] == pytest.approx(85.0)
    assert seen[-1][1]["speed_mm_s"] == pytest.approx(150.0)
    assert seen[-1][1]["force_percent"] == pytest.approx(60.0)

    with pytest.raises(TypeError, match="ContinuousGripperCommand"):
        ctrl.send_command(BinaryGripperCommand(open=True))
    with pytest.raises(TypeError, match="ContinuousGripperCommand"):
        ctrl.send_command(SuctionCommand(suction_on=False))

    ctrl.apply(0.02)
    sample = ctrl.sample_state()
    assert sample.actuation_kind is GripperActuationKind.LEAD_SCREW_PARALLEL
    assert sample.gap_mm == pytest.approx(150.0)
    assert "reference_gap_mm" in sample.extra

    ctrl.reset(ContinuousGripperCommand(gap_mm=100.0))
    assert ctrl.gap_mm() == pytest.approx(100.0)
    ctrl.reset()
    assert ctrl.gap_mm() == pytest.approx(150.0)
    with pytest.raises(TypeError, match="BioG2GenesisController.reset"):
        ctrl.reset(BinaryGripperCommand(open=False))

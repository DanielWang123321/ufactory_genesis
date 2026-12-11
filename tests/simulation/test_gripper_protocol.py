"""Tests for the thin simulation gripper protocol and capability boundaries."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from ufactory.robots.capabilities import END_EFFECTOR_CAPABILITIES, GripperActuationKind
from ufactory.simulation import (
    BinaryGripperCommand,
    ContinuousGripperCommand,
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
    with pytest.raises(ValueError, match="at most one"):
        ContinuousGripperCommand(gap_mm=30.0, speed_percent=50.0, speed_mm_s=100.0)
    with pytest.raises(ValueError, match="finite"):
        ContinuousGripperCommand(gap_mm=math.nan)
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
        adapter.send_command(ContinuousGripperCommand(gap_mm=24.0, speed_percent=30.0, force_percent=70.0))
        assert seen_commands == [(24.0, 30.0, 70.0)]
        adapter.send_command(ContinuousGripperCommand(gap_mm=30.0, speed_mm_s=90.0, force_percent=40.0))
        assert len(seen_commands) == 2 and 0.0 < seen_commands[-1][1] <= 100.0
        with pytest.raises(TypeError, match="ContinuousGripperCommand"):
            adapter.send_command(BinaryGripperCommand(open=True))
        with pytest.raises(TypeError, match="ContinuousGripperCommand"):
            adapter.send_command(SuctionCommand(suction_on=False))

        adapter.apply(0.02)
        sample = adapter.sample_state()
        assert sample.actuation_kind is GripperActuationKind.LINKAGE_SERVO
        assert sample.gap_mm == pytest.approx(expected_gap_mm)
        assert "torque_limit_nm" in sample.extra

        adapter.reset(ContinuousGripperCommand(gap_mm=20.0))
        assert float(adapter.controller.reference_gap_mm[0]) == pytest.approx(20.0)

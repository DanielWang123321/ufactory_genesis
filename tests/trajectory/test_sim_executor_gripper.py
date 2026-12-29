"""Simulation executor gripper-control tests."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from ufactory.config import load_runtime_config, resolve_pick_place_object_spec
from ufactory.grippers.g2 import gripper_g2_gap_m_to_sim_drive
from ufactory.robots.runtime import get_gripper_control_params
from ufactory.trajectory import sim_executor
from ufactory.trajectory.mirror_executor import gap_m_from_drive
from ufactory.trajectory.scene import (
    build_scene,
    drive_for_gap_m,
    dry_heights,
)
from ufactory.trajectory.segments import Program, Segment
from ufactory.trajectory.sim_executor import DEFAULT_GRIPPER_HOLD_BIAS_GAP_M, replay_sim


@pytest.mark.parametrize(
    "gripper_name,closed_gap,open_gap",
    [
        ("gripper_g2", 0.0, 0.084),
        ("lite6_gripper", 0.020, 0.038),
    ],
)
def test_drive_gap_mapping_round_trips_physical_range(gripper_name, closed_gap, open_gap):
    gripper = get_gripper_control_params(gripper_name)
    close_drive = drive_for_gap_m(closed_gap, gripper)
    open_drive = drive_for_gap_m(open_gap, gripper)

    assert close_drive == pytest.approx(gripper.close_pos)
    assert open_drive == pytest.approx(gripper.open_pos)
    assert gap_m_from_drive(close_drive, gripper) == pytest.approx(closed_gap)
    assert gap_m_from_drive(open_drive, gripper) == pytest.approx(open_gap)


@pytest.mark.parametrize("gap_m", [0, 0.010, 0.02415587200800565, 0.030, 0.060, 0.084])
def test_g2_trajectory_and_mirror_use_the_actual_joint_angle(gap_m):
    g2_params = get_gripper_control_params("gripper_g2")
    q = drive_for_gap_m(gap_m, g2_params)
    assert q == pytest.approx(gripper_g2_gap_m_to_sim_drive(gap_m), abs=1e-14)
    assert gap_m_from_drive(q, g2_params) == pytest.approx(gap_m, abs=1e-12)


def test_scene_rejects_ambiguous_or_invalid_object_contract_before_genesis_init():
    with pytest.raises(ValueError, match="obj_pos_base and obj_xy are mutually exclusive"):
        build_scene(obj_xy=(0.3, 0.0), obj_pos_base=(0.3, 0.0, 0.015))
    with pytest.raises(ValueError, match="place_pos_base and place_xy are mutually exclusive"):
        build_scene(place_xy=(0.3, 0.3), place_pos_base=(0.3, 0.3, 0.015))
    with pytest.raises(ValueError, match="obj_mass_kg must be finite and positive"):
        build_scene(obj_mass_kg=0.0)


def test_g2_scene_rejects_unsafe_substep_size_before_genesis_init() -> None:
    with pytest.raises(ValueError, match=r"2\.5 ms.*substeps=1.*at least 2"):
        build_scene(robot_key="xarm6", rate=250.0, substeps=1)


def test_lite6_default_grasp_height_targets_flat_finger_pad():
    config = load_runtime_config("lite6")
    gripper = config.gripper
    assert gripper is not None
    heights = dry_heights("lite6")
    # link6 height = table clearance + grasp_height_extra_m + flange-to-TCP Z (0.0753 m).
    assert heights.finger_z_offset == pytest.approx(0.0753)
    assert heights.grasp_link6_z == pytest.approx(0.0963)

    # Finger-center (fc) height above the table (Lite6 URDF link6->fc offset is 0.0543 m).
    lite6_urdf_link6_to_fc_m = 0.0543
    fc_above_table = heights.grasp_link6_z - lite6_urdf_link6_to_fc_m
    assert fc_above_table == pytest.approx(0.042)

    # Positive clearance keeps the low boss/stop region above the cube top while
    # the large flat inner pad still spans the cube sides.
    cube_size = resolve_pick_place_object_spec(config).size_m
    cube_top_below_fc = fc_above_table - cube_size[2]
    assert cube_top_below_fc == pytest.approx(0.012)
    boss_reach_below_fc = 0.0065
    assert cube_top_below_fc > boss_reach_below_fc


def _torch():
    return pytest.importorskip("torch")


class _FakeRobot:
    def __init__(self, *, contact_limited_drive: float) -> None:
        self.contact_limited_drive = contact_limited_drive
        self.drive = 0.0
        self.grip_commands: list[float] = []
        self.dof_commands: list[tuple[int, ...]] = []
        self.force_commands: list[tuple[tuple[int, ...], tuple[float, ...]]] = []
        self._solver = _FakeSolver()

    def control_dofs_position(self, target, dofs_idx) -> None:
        command_idx = tuple(int(idx) for idx in dofs_idx)
        self.dof_commands.append(command_idx)
        if 1 in command_idx:
            cmd = float(target.reshape(-1)[0].item())
            self.grip_commands.append(cmd)
            self.drive = min(cmd, self.contact_limited_drive)

    def get_dofs_position(self, dofs_idx):
        return _torch().full((1, len(dofs_idx)), self.drive, dtype=_torch().float32)

    def control_dofs_force(self, target, dofs_idx) -> None:
        indices = tuple(int(idx) for idx in dofs_idx)
        values = tuple(float(value) for value in target.reshape(-1).tolist())
        self.force_commands.append((indices, values))


class _FakeScene:
    def __init__(self) -> None:
        self.steps = 0

    def step(self) -> None:
        self.steps += 1


class _FakeSolver:
    def __init__(self) -> None:
        self.added: list[tuple[int, int]] = []
        self.deleted: list[tuple[int, int]] = []

    def add_weld_constraint(self, link1_idx, link2_idx) -> None:
        self.added.append((int(link1_idx), int(link2_idx)))

    def delete_weld_constraint(self, link1_idx, link2_idx) -> None:
        self.deleted.append((int(link1_idx), int(link2_idx)))


class _FakeLink:
    def __init__(self, idx: int = 0, pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        self.idx = idx
        self._pos = _torch().tensor([pos], dtype=_torch().float32)

    def get_pos(self):
        return self._pos


class _FakeObj:
    def __init__(self, pos: tuple[float, float, float] = (0.30, 0.30, 0.02), link_idx: int = 2) -> None:
        self._pos = _torch().tensor([pos], dtype=_torch().float32)
        self.links = [_FakeLink(link_idx, pos)]

    def get_pos(self):
        return self._pos

    def get_quat(self):
        return _torch().tensor([[1.0, 0.0, 0.0, 0.0]], dtype=_torch().float32)

    def set_pos(self, pos, zero_velocity=True) -> None:
        self._pos = pos

    def set_quat(self, quat, zero_velocity=True) -> None:
        return None


class _FakeContactSensor:
    def __init__(self, force: tuple[float, float, float]) -> None:
        self._force = _torch().tensor(force, dtype=_torch().float32)

    def read(self):
        return self._force


@dataclass
class _FakeCtx:
    robot: _FakeRobot
    scene: _FakeScene
    obj: _FakeObj
    ik_link: _FakeLink
    arm_dof_idx: list[int]
    gripper_dof_idx: list[int]
    home_qpos: np.ndarray
    left_finger: _FakeLink | None = None
    right_finger: _FakeLink | None = None
    left_contact_sensor: _FakeContactSensor | None = None
    right_contact_sensor: _FakeContactSensor | None = None
    obj_size: tuple[float, float, float] = (0.030, 0.030, 0.030)
    place_xy: tuple[float, float] = (0.30, 0.30)
    place_pos_base: tuple[float, float, float] = (0.30, 0.30, 0.020)
    home_pos_base: tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Generic legacy PD executor fixture. Calibrated G2 replay is covered by
    # test_g2_replay.py and the physical manipulation matrix.
    gripper: object = None

    def __post_init__(self) -> None:
        if self.gripper is None:
            self.gripper = replace(get_gripper_control_params("gripper_g2"), family="test")

    def base_to_world(self, pos):
        return list(pos)


def test_replay_sim_holds_contact_limited_gripper_drive_after_close(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    robot = _FakeRobot(contact_limited_drive=0.45)
    ctx = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(),
        ik_link=_FakeLink(),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    program = Program(
        rate=50.0,
        segments=[
            Segment(kind="gripper", duration=0.02, v_max=0.0, a_max=0.0, gap_start=0.084, gap_end=0.024),
            Segment(kind="movej", duration=0.02, v_max=1.0, a_max=1.0, q_start=np.zeros(1), q_end=np.zeros(1)),
        ],
    )

    replay_sim(program, ctx)

    gripper = ctx.gripper  # The legacy PD fixture uses a generic linear gripper.
    overclosed_target = drive_for_gap_m(0.024, gripper)
    # Hold closedness = actual contact-limited closedness + bias, capped at
    # the originally-planned target closedness (see sim_executor.replay_sim).
    actual_closedness = (0.45 - gripper.open_pos) / (gripper.close_pos - gripper.open_pos)
    target_closedness = (overclosed_target - gripper.open_pos) / (gripper.close_pos - gripper.open_pos)
    bias_closedness = DEFAULT_GRIPPER_HOLD_BIAS_GAP_M / (gripper.open_gap_m - gripper.closed_gap_m)
    expected_closedness = min(target_closedness, actual_closedness + bias_closedness)
    expected_hold = gripper.open_pos + expected_closedness * (gripper.close_pos - gripper.open_pos)
    assert robot.grip_commands[0] == pytest.approx(overclosed_target)
    assert robot.grip_commands[-1] == pytest.approx(expected_hold)
    assert robot.grip_commands[-1] < overclosed_target


def test_replay_sim_metrics_use_full_place_position_after_physics_only_settle(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    scene = _FakeScene()
    ctx = _FakeCtx(
        robot=_FakeRobot(contact_limited_drive=0.45),
        scene=scene,
        obj=_FakeObj(pos=(0.30, 0.30, 0.020)),
        ik_link=_FakeLink(),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
        place_pos_base=(0.30, 0.30, 0.020),
    )
    program = Program(
        rate=50.0,
        segments=[
            Segment(kind="movej", duration=0.02, v_max=1.0, a_max=1.0, q_start=np.zeros(1), q_end=np.zeros(1)),
        ],
    )

    report = replay_sim(program, ctx)

    assert report.place_error_mm == pytest.approx(0.0, abs=1e-4)
    assert report.metric_settle_ticks == 2
    assert scene.steps == sum(phase.ticks for phase in report.phases) + report.metric_settle_ticks


def test_replay_sim_calls_on_tick_after_each_commanded_physics_step(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    scene = _FakeScene()
    ctx = _FakeCtx(
        robot=_FakeRobot(contact_limited_drive=get_gripper_control_params("gripper_g2").close_pos),
        scene=scene,
        obj=_FakeObj(),
        ik_link=_FakeLink(),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    program = Program(
        rate=50.0,
        segments=[
            Segment(
                kind="gripper",
                duration=0.04,
                v_max=0.0,
                a_max=0.0,
                gap_start=0.022,
                gap_end=0.084,
                label="release",
            ),
            Segment(
                kind="movej",
                duration=0.02,
                v_max=1.0,
                a_max=1.0,
                q_start=np.zeros(1),
                q_end=np.zeros(1),
                label="return",
            ),
        ],
    )
    observed: list[tuple[str, int, int]] = []

    replay_sim(
        program,
        ctx,
        on_tick=lambda segment, tick: observed.append((segment.label, tick, scene.steps)),
    )

    assert observed == [("release", 0, 1), ("release", 1, 2), ("return", 0, 3)]


def test_replay_sim_controls_mimic_dofs_only_while_opening(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    robot = _FakeRobot(contact_limited_drive=get_gripper_control_params("gripper_g2").close_pos)
    ctx = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(),
        ik_link=_FakeLink(),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    ctx.all_gripper_dof_idx = [1, 2, 3, 4]
    ctx.gripper_open_dof_idx = [1, 4]
    program = Program(
        rate=50.0,
        segments=[
            Segment(kind="gripper", duration=0.02, v_max=0.0, a_max=0.0, gap_start=0.084, gap_end=0.022),
            Segment(kind="movej", duration=0.02, v_max=1.0, a_max=1.0, q_start=np.zeros(1), q_end=np.zeros(1)),
            Segment(kind="gripper", duration=0.02, v_max=0.0, a_max=0.0, gap_start=0.022, gap_end=0.084),
        ],
    )

    replay_sim(program, ctx)

    gripper_commands = [indices for indices in robot.dof_commands if 1 in indices]
    assert gripper_commands == [(1,), (1,), (1, 4)]
    assert robot.force_commands == [((4,), (0.0,))]


def test_replay_sim_uses_all_release_dofs_until_initial_clearance(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    robot = _FakeRobot(contact_limited_drive=get_gripper_control_params("gripper_g2").close_pos)
    ctx = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(),
        ik_link=_FakeLink(),
        left_finger=_FakeLink(pos=(0.0, -0.02, 0.0)),
        right_finger=_FakeLink(pos=(0.0, 0.02, 0.0)),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    ctx.all_gripper_dof_idx = [1, 2, 3, 4]
    ctx.gripper_open_dof_idx = [1, 4]
    ctx.gripper_initial_open_dof_idx = [1, 2, 3, 4]
    ctx.gripper_initial_open_clearance_m = 0.003
    program = Program(
        rate=50.0,
        segments=[
            Segment(
                kind="gripper",
                duration=0.02,
                v_max=0.0,
                a_max=0.0,
                gap_start=0.022,
                gap_end=0.084,
                label="release",
            ),
            Segment(
                kind="gripper",
                duration=0.02,
                v_max=0.0,
                a_max=0.0,
                gap_start=0.084,
                gap_end=0.084,
                label="post-release-settle",
            ),
        ],
    )

    replay_sim(program, ctx)

    assert [indices for indices in robot.dof_commands if 1 in indices] == [(1, 2, 3, 4), (1, 2, 3, 4)]
    assert robot.force_commands == [((2, 3, 4), (0.0, 0.0, 0.0))]

    # Once finger span widens beyond opening_start_finger_span_m + initial_opening_clearance_m (3 mm),
    # release switches from initial_open_dof_idx [1, 2, 3, 4] to gripper_open_dof_idx [1, 4],
    # and all release-only DOFs [2, 3, 4] are returned to passive zero-force at cleanup.
    left_wide = _FakeLink(pos=(0.0, -0.020, 0.0))
    right_wide = _FakeLink(pos=(0.0, 0.020, 0.0))

    class _WideningScene(_FakeScene):
        def step(self) -> None:
            super().step()
            left_wide._pos = _torch().tensor([[0.0, -0.023, 0.0]], dtype=_torch().float32)
            right_wide._pos = _torch().tensor([[0.0, 0.023, 0.0]], dtype=_torch().float32)

    robot_wide = _FakeRobot(contact_limited_drive=get_gripper_control_params("gripper_g2").close_pos)
    ctx_wide = _FakeCtx(
        robot=robot_wide,
        scene=_WideningScene(),
        obj=_FakeObj(),
        ik_link=_FakeLink(),
        left_finger=left_wide,
        right_finger=right_wide,
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    ctx_wide.all_gripper_dof_idx = [1, 2, 3, 4]
    ctx_wide.gripper_open_dof_idx = [1, 4]
    ctx_wide.gripper_initial_open_dof_idx = [1, 2, 3, 4]
    ctx_wide.gripper_initial_open_clearance_m = 0.003
    program_wide = Program(
        rate=50.0,
        segments=[
            Segment(
                kind="gripper",
                duration=0.04,
                v_max=0.0,
                a_max=0.0,
                gap_start=0.022,
                gap_end=0.084,
                label="release",
            ),
            Segment(
                kind="gripper",
                duration=0.02,
                v_max=0.0,
                a_max=0.0,
                gap_start=0.084,
                gap_end=0.084,
                label="post-release-settle",
            ),
        ],
    )
    replay_sim(program_wide, ctx_wide)
    assert [indices for indices in robot_wide.dof_commands if 1 in indices] == [(1, 2, 3, 4), (1, 4), (1, 2, 3, 4)]
    assert robot_wide.force_commands == [((2, 3, 4), (0.0, 0.0, 0.0))]


def test_replay_sim_does_not_weld_by_default_even_with_bilateral_contact(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    robot = _FakeRobot(contact_limited_drive=0.45)
    ctx = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(link_idx=20),
        ik_link=_FakeLink(idx=10),
        left_finger=_FakeLink(idx=10, pos=(0.0, -0.02, 0.0)),
        right_finger=_FakeLink(idx=11, pos=(0.0, 0.02, 0.0)),
        left_contact_sensor=_FakeContactSensor((0.0, -1.0, 0.0)),
        right_contact_sensor=_FakeContactSensor((0.0, 1.0, 0.0)),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    program = Program(
        rate=50.0,
        segments=[
            Segment(kind="gripper", duration=0.02, v_max=0.0, a_max=0.0, gap_start=0.084, gap_end=0.024),
            Segment(kind="movej", duration=0.02, v_max=1.0, a_max=1.0, q_start=np.zeros(1), q_end=np.zeros(1)),
            Segment(kind="gripper", duration=0.02, v_max=0.0, a_max=0.0, gap_start=0.024, gap_end=0.084),
        ],
    )

    replay_sim(program, ctx)

    assert robot._solver.added == []
    assert robot._solver.deleted == []


def test_replay_sim_adds_and_deletes_debug_grasp_weld_after_bilateral_contact(monkeypatch):
    torch = _torch()
    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    robot = _FakeRobot(contact_limited_drive=0.45)
    ctx = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(link_idx=20),
        ik_link=_FakeLink(idx=30),
        left_finger=_FakeLink(idx=10, pos=(0.0, -0.02, 0.0)),
        right_finger=_FakeLink(idx=11, pos=(0.0, 0.02, 0.0)),
        left_contact_sensor=_FakeContactSensor((0.0, -1.0, 0.0)),
        right_contact_sensor=_FakeContactSensor((0.0, 1.0, 0.0)),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    program = Program(
        rate=50.0,
        segments=[
            Segment(kind="gripper", duration=0.02, v_max=0.0, a_max=0.0, gap_start=0.084, gap_end=0.024),
            Segment(kind="movej", duration=0.02, v_max=1.0, a_max=1.0, q_start=np.zeros(1), q_end=np.zeros(1)),
            Segment(kind="gripper", duration=0.02, v_max=0.0, a_max=0.0, gap_start=0.024, gap_end=0.084),
        ],
    )

    replay_sim(program, ctx, stabilize_grasp_weld=True)

    assert robot._solver.added == [(30, 20)]
    assert robot._solver.deleted == [(30, 20)]


def test_debug_grasp_weld_requires_bilateral_finger_contact():
    robot = _FakeRobot(contact_limited_drive=0.45)
    no_sensor = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(link_idx=20),
        ik_link=_FakeLink(idx=30),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
        gripper=get_gripper_control_params("lite6_gripper"),
    )
    no_contact = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(link_idx=20),
        ik_link=_FakeLink(idx=30),
        left_contact_sensor=_FakeContactSensor((0.0, 0.0, 0.0)),
        right_contact_sensor=_FakeContactSensor((0.0, 0.0, 0.0)),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
        gripper=get_gripper_control_params("lite6_gripper"),
    )
    near_left_only = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(link_idx=20),
        ik_link=_FakeLink(idx=30),
        left_contact_sensor=_FakeContactSensor((0.0, -1.0, 0.0)),
        right_contact_sensor=_FakeContactSensor((0.0, 0.0, 0.0)),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
        gripper=get_gripper_control_params("lite6_gripper"),
    )
    near_both = _FakeCtx(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(link_idx=20),
        ik_link=_FakeLink(idx=30),
        left_contact_sensor=_FakeContactSensor((0.0, -1.0, 0.0)),
        right_contact_sensor=_FakeContactSensor((0.0, 1.0, 0.0)),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
        gripper=get_gripper_control_params("lite6_gripper"),
    )

    assert sim_executor._should_weld_grasp(no_sensor, 0.08) is False
    assert sim_executor._should_weld_grasp(no_contact, 0.08) is False
    assert sim_executor._should_weld_grasp(near_left_only, 0.08) is False
    assert sim_executor._should_weld_grasp(near_both, 0.08) is True


def test_bilateral_finger_contact_respects_force_threshold() -> None:
    below_threshold = _FakeCtx(
        robot=_FakeRobot(contact_limited_drive=0.45),
        scene=_FakeScene(),
        obj=_FakeObj(link_idx=20),
        ik_link=_FakeLink(idx=30),
        left_contact_sensor=_FakeContactSensor((0.0, -0.05, 0.0)),
        right_contact_sensor=_FakeContactSensor((0.0, 1.0, 0.0)),
        arm_dof_idx=[0],
        gripper_dof_idx=[1],
        home_qpos=np.zeros(2),
    )
    assert sim_executor._has_bilateral_finger_object_contact(below_threshold, min_force_n=0.1) is False
    assert sim_executor._has_bilateral_finger_object_contact(below_threshold, min_force_n=0.05) is True


def test_bilateral_finger_contact_rejects_non_finite_forces_and_invalid_threshold() -> None:
    from ufactory.simulation.pneumatic_gripper import has_bilateral_contact_force

    valid = _FakeContactSensor((0.0, 1.0, 0.0))
    at_threshold_f64 = SimpleNamespace(read=lambda: np.array([[0.0, 1e-4, 0.0]], dtype=np.float64))
    above_threshold_f32 = _FakeContactSensor((0.0, 2e-4, 0.0))
    assert has_bilateral_contact_force(at_threshold_f64, valid) is True
    assert has_bilateral_contact_force(valid, at_threshold_f64) is True
    assert has_bilateral_contact_force(above_threshold_f32, valid) is True

    for bad_vec in (
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, float("-inf"), 0.0),
        (1.5e308, 1.5e308, 0.0),
    ):
        bad = SimpleNamespace(read=lambda vec=bad_vec: np.array([vec], dtype=np.float64))
        for left, right in ((bad, valid), (valid, bad)):
            ctx = _FakeCtx(
                robot=_FakeRobot(contact_limited_drive=0.45),
                scene=_FakeScene(),
                obj=_FakeObj(link_idx=20),
                ik_link=_FakeLink(idx=30),
                left_contact_sensor=left,
                right_contact_sensor=right,
                arm_dof_idx=[0],
                gripper_dof_idx=[1],
                home_qpos=np.zeros(2),
            )
            assert has_bilateral_contact_force(left, right) is False
            assert sim_executor._should_weld_grasp(ctx, 0.0) is False

    for bad_thresh in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="min_force_n"):
            has_bilateral_contact_force(valid, valid, min_force_n=bad_thresh)


def test_replay_sim_resets_and_steps_attached_arm_servo(monkeypatch) -> None:
    torch = _torch()
    from ufactory.control import ArmController
    from ufactory.robots.runtime import get_robot_runtime_profile
    from ufactory.simulation.joint_servo import JointServoDrive

    monkeypatch.setattr(
        sim_executor, "gs", SimpleNamespace(device=torch.device("cpu"), tc_float=torch.float32), raising=False
    )

    runtime = get_robot_runtime_profile("xarm6_1305")
    arm_ctrl = ArmController.from_robot("xarm6_1305", check_torque_limits=False)
    arm_servo = JointServoDrive.from_runtime_profile(
        runtime,
        enable_delay=False,
        enable_integral=True,
        num_envs=1,
        device="cpu",
        dtype=torch.float32,
    )

    # Seed with stale integral torque before replay_sim to verify automatic reset at home
    arm_servo.reset(initial_tau_i=np.full(6, 12.0))

    class _ServoRobot(_FakeRobot):
        n_envs = 1

        def __init__(self) -> None:
            super().__init__(contact_limited_drive=0.0)
            self.arm_servo_calls: list[tuple[np.ndarray, np.ndarray]] = []
            self.q_arm = np.zeros(6, dtype=np.float32)

        def get_dofs_position(self, dofs_idx):
            if tuple(dofs_idx) == tuple(range(6)):
                return torch.as_tensor(self.q_arm, dtype=torch.float32).unsqueeze(0)
            return super().get_dofs_position(dofs_idx)

        def get_dofs_velocity(self, dofs_idx):
            return torch.zeros((1, len(dofs_idx)), dtype=torch.float32)

        def control_dofs_position_velocity(self, pos, vel, dofs_idx) -> None:
            assert tuple(dofs_idx) == tuple(range(6))
            self.arm_servo_calls.append((pos.detach().cpu().numpy().copy(), vel.detach().cpu().numpy().copy()))

    robot = _ServoRobot()
    q_home_arm = np.array([0.0, -0.3, -0.4, 0.0, 0.7, 0.0], dtype=np.float64)
    robot.q_arm = q_home_arm.astype(np.float32)
    home_qpos = np.r_[q_home_arm, 0.0]

    ctx = SimpleNamespace(
        robot=robot,
        scene=_FakeScene(),
        obj=_FakeObj(),
        ik_link=_FakeLink(),
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[6],
        all_gripper_dof_idx=[6],
        home_qpos=home_qpos,
        left_finger=None,
        right_finger=None,
        obj_size=(0.030, 0.030, 0.030),
        place_xy=(0.30, 0.30),
        place_pos_base=(0.30, 0.30, 0.020),
        gripper=get_gripper_control_params("lite6_gripper"),
        arm_controller=arm_ctrl,
        arm_servo=arm_servo,
        arm_feedforward=True,
        home_pos_base=(0.30, 0.0, 0.30),
        base_to_world=lambda pos: pos,
    )
    q_end_arm = q_home_arm + np.array([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    program = Program(
        rate=50.0,
        segments=[Segment(kind="movej", duration=0.06, v_max=2.0, a_max=20.0, q_start=q_home_arm, q_end=q_end_arm)],
    )

    report = replay_sim(program, ctx, final_metric_settle_s=0.02)
    assert report.completed
    _, n_motion = program.segments[0].samples(50.0)
    assert len(robot.arm_servo_calls) == n_motion + 1
    expected_g = arm_ctrl.compute_gravity(q_home_arm)
    # Joints 1..5 are stationary at q_home_arm: their integrals remain seeded at G(q_home_arm)
    # rather than the pre-test stale 12.0 Nm; moving joint 0 integrates positive velocity error.
    assert arm_servo.integral_torque_nm[0, 1:].numpy() == pytest.approx(expected_g[1:], abs=1e-5)
    tau_i0 = arm_servo.integral_torque_nm[0, 0].item()
    # Stale seed 12.0 Nm is cleared to G(q_home)[0] ~= 0.0 before integrating to 18.0 Nm (no reset would give 30.0 Nm).
    assert tau_i0 == pytest.approx(18.0, abs=1e-4)


def test_dry_heights_and_build_scene_defaults_with_ft_sensor(monkeypatch) -> None:
    from ufactory.trajectory import scene as scene_mod

    plain_g2 = dry_heights("xarm6")
    ft_g2 = dry_heights("xarm6", ft_sensor="ft_sensor_ai1500")
    assert ft_g2.finger_z_offset == pytest.approx(plain_g2.finger_z_offset + 0.0586)
    assert ft_g2.grasp_link6_z == pytest.approx(plain_g2.grasp_link6_z + 0.0586)
    assert ft_g2.pre_grasp_link6_z == pytest.approx(ft_g2.grasp_link6_z + 0.10)
    assert ft_g2.home_pos_base[2] == pytest.approx(max(0.30, ft_g2.grasp_link6_z + 0.10))
    assert ft_g2.lift_link6_z == pytest.approx(ft_g2.home_pos_base[2])

    plain_bare = dry_heights("xarm6", gripper="bare")
    ft_bare = dry_heights("xarm6", gripper="bare", ft_sensor="ft_sensor_ai1500")
    assert ft_bare.finger_z_offset == pytest.approx(plain_bare.finger_z_offset + 0.0586)
    assert ft_bare.grasp_link6_z == pytest.approx(plain_bare.grasp_link6_z + 0.0586)

    with pytest.raises(ValueError, match="does not support F/T sensor"):
        dry_heights("lite6", ft_sensor="ft_sensor_ai1500")

    # Exercise build_scene default rate=None -> 200 Hz and ft_sensor-aware metadata without needing GPU.
    captured_dt: list[float] = []

    def _stop_after_substeps(runtime_profile, visual_model: str, *, ft_sensor: str | None = None):
        raise RuntimeError(f"stop:{runtime_profile.model.key}:{visual_model}:{ft_sensor}")

    def _fake_validate(*, dt: float, substeps: int) -> float:
        captured_dt.append(dt)
        return dt / substeps

    monkeypatch.setattr(scene_mod.GenesisRuntimeManager, "active", staticmethod(lambda: None))
    monkeypatch.setattr(scene_mod, "validate_g2_contact_substeps", _fake_validate)
    monkeypatch.setattr(scene_mod, "_robot_urdf_for_visual_model", _stop_after_substeps)

    with pytest.raises(RuntimeError, match="stop:xarm6_1305:glb:ft_sensor_ai1500"):
        build_scene(robot_key="xarm6", ft_sensor="ft_sensor_ai1500")
    assert captured_dt == [pytest.approx(1.0 / 200.0)]

    with pytest.raises(RuntimeError, match="stop:xarm6_1305:glb:None"):
        build_scene(robot_key="xarm6")
    assert captured_dt[-1] == pytest.approx(1.0 / 250.0)

    defaults_ft = scene_mod._robot_defaults("xarm6_1305", gripper="g2", ft_sensor="ft_sensor_ai1500")
    assert defaults_ft["tcp_offset_flange_m"][2] == pytest.approx(0.1786 + 0.0586)


def test_physics_steps_for_tick_rates() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("genesis")
    from ufactory.trajectory.sim_executor import physics_steps_for_tick

    assert physics_steps_for_tick(50.0, 50.0) == (1, 0.0)
    assert physics_steps_for_tick(100.0, 50.0) == (2, 0.0)
    assert physics_steps_for_tick(250.0, 50.0) == (5, 0.0)
    # Non-integer ratio (60 Hz physics / 50 Hz control -> 6 steps every 5 control ticks)
    acc = 0.0
    counts = []
    for _ in range(5):
        n, acc = physics_steps_for_tick(60.0, 50.0, acc)
        counts.append(n)
    assert sum(counts) == 6
    assert abs(acc) < 1e-12
    with pytest.raises(ValueError, match="sim_rate_hz"):
        physics_steps_for_tick(0.0, 50.0)


def test_resolve_gripper_control_params_applies_runtime_config_overrides() -> None:
    from ufactory.config import load_runtime_config
    from ufactory.trajectory.scene import resolve_gripper_control_params

    lite6_params = get_gripper_control_params("lite6_gripper")
    vac_params = get_gripper_control_params("vacuum_gripper")
    cfg = load_runtime_config(
        "lite6",
        overrides={
            "gripper.kp": 650.0,
            "gripper.kv": 15.0,
            "gripper.force_lower_n": -4.0,
            "gripper.force_upper_n": 4.0,
            "gripper.open_gap_m": 0.036,
        },
    )
    resolved = resolve_gripper_control_params(lite6_params, cfg)
    assert resolved is not None
    assert resolved.kp == pytest.approx(650.0)
    assert resolved.kv == pytest.approx(15.0)
    assert resolved.force_lower == pytest.approx(-4.0)
    assert resolved.force_upper == pytest.approx(4.0)
    assert resolved.open_gap_m == pytest.approx(0.036)
    # Mismatched gripper adapter is left unchanged.
    assert resolve_gripper_control_params(vac_params, cfg) is vac_params

    # 0-DOF grippers also receive TCP and gap overrides when adapters match.
    vac_cfg = load_runtime_config(
        "xarm6",
        gripper="vacuum_gripper",
        overrides={
            "gripper.tcp_offset": [5.0, -3.0, 145.0, 0.0, 0.0, 0.0],
            "gripper.open_gap_m": 0.8,
        },
    )
    resolved_vac = resolve_gripper_control_params(vac_params, vac_cfg)
    assert resolved_vac is not None
    assert resolved_vac.tcp_offset_mm_deg == pytest.approx((5.0, -3.0, 145.0, 0.0, 0.0, 0.0))
    assert resolved_vac.open_gap_m == pytest.approx(0.8)


def test_pick_place_build_ik_scene_forwards_runtime_config(monkeypatch) -> None:
    from ufactory.cli import pick_place
    from ufactory.config import load_runtime_config
    from ufactory.trajectory import scene as scene_mod

    captured: dict[str, object] = {}

    def _fake_build_scene(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(scene_mod, "build_scene", _fake_build_scene)
    config = load_runtime_config("lite6")
    pick_place._build_ik_scene(config, calibration=None)
    assert captured["runtime_config"] is config


def test_scene_defaults_and_dry_heights_consume_runtime_config_without_reloading(monkeypatch) -> None:
    from ufactory.cli import pick_place
    from ufactory.manipulation.packaging import build_packaging_program, packaging_layout
    from ufactory.trajectory import scene as scene_mod

    custom_cfg = load_runtime_config(
        "xarm6",
        overrides={
            "gripper.tcp_offset": [12.0, -5.0, 195.0, 0.0, 0.0, 0.0],
            "gripper.grasp_table_clearance_m": 0.018,
            "gripper.grasp_height_extra_m": 0.007,
            "gripper.excluded_geometry_pairs": [["left_finger_0", "right_finger_0"]],
            "gripper.open_gap_m": 0.080,
            "gripper.kp": 55.0,
            "task.parameters.fixed_object_position_m": [0.34, -0.04, 0.020],
            "task.parameters.fixed_target_position_m": [0.28, 0.26, 0.020],
            "task.parameters.object_size_m": [0.040, 0.040, 0.040],
            "task.parameters.object_mass_kg": 0.042,
            "task.parameters.default_ee_position_m": [0.34, -0.04, 0.35],
            "arm.default_qpos_rad": [0.1, -0.2, 0.3, 0.0, 0.4, -0.1],
        },
    )
    vac_default_cfg = load_runtime_config("xarm6", gripper="vacuum_gripper")
    vac_custom_cfg = load_runtime_config(
        "xarm6",
        gripper="vacuum_gripper",
        overrides={
            "gripper.tcp_offset": [0.0, 0.0, 140.0, 0.0, 0.0, 0.0],
            "gripper.grasp_table_clearance_m": 0.035,
            "gripper.excluded_geometry_pairs": [["link6_0", "xarm_vacuum_gripper_link_0"]],
        },
    )
    ft_cfg = load_runtime_config(
        "xarm6",
        overrides={"robot.urdf": "assembly:gripper_g2+ft_sensor_ai1500"},
    )
    pkg_custom_cfg = load_runtime_config(
        "xarm6",
        task="packaging_showcase",
        overrides={
            "gripper.tcp_offset": [12.0, -5.0, 195.0, 0.0, 0.0, 0.0],
            "gripper.grasp_table_clearance_m": 0.018,
            "gripper.grasp_height_extra_m": 0.007,
        },
    )
    pp_parity_cfg = load_runtime_config(
        "xarm6",
        overrides={
            "gripper.tcp_offset": [12.0, -5.0, 195.0, 0.0, 0.0, 0.0],
            "gripper.grasp_table_clearance_m": 0.018,
            "gripper.grasp_height_extra_m": 0.007,
        },
    )

    def _forbid_reload(*args, **kwargs):
        raise AssertionError(f"load_runtime_config must not be called when runtime_config is passed: {args} {kwargs}")

    monkeypatch.setattr(scene_mod, "load_runtime_config", _forbid_reload)

    defaults = scene_mod._robot_defaults("xarm6", runtime_config=custom_cfg)
    assert defaults["tcp_offset_flange_m"] == pytest.approx((0.012, -0.005, 0.195))
    assert defaults["grasp_link6_z"] == pytest.approx(0.018 + 0.007 + 0.195)
    assert defaults["home_xy"] == pytest.approx((0.34 - 0.012, -0.04 - 0.005))
    assert defaults["home_z"] == pytest.approx(0.35)
    assert defaults["obj_pos_base"] == pytest.approx((0.34, -0.04, 0.020))
    assert defaults["place_pos_base"] == pytest.approx((0.28, 0.26, 0.020))
    assert defaults["obj_size"] == pytest.approx((0.040, 0.040, 0.040))
    assert defaults["obj_mass_kg"] == pytest.approx(0.042)
    assert defaults["excluded_geometry_pairs"] == (("left_finger_0", "right_finger_0"),)
    assert defaults["default_qpos_rad"] == pytest.approx((0.1, -0.2, 0.3, 0.0, 0.4, -0.1))

    heights = dry_heights(runtime_config=custom_cfg)
    assert heights.finger_z_offset == pytest.approx(0.195)
    assert heights.grasp_link6_z == pytest.approx(0.220)
    assert heights.pre_grasp_link6_z == pytest.approx(0.320)
    assert heights.home_pos_base == pytest.approx([0.34 - 0.012, -0.04 - 0.005, 0.35])
    assert heights.gripper is not None
    assert heights.gripper.kp == pytest.approx(55.0)
    assert heights.gripper.open_gap_m == pytest.approx(0.080)
    assert heights.gripper.tcp_offset_mm_deg == pytest.approx((12.0, -5.0, 195.0, 0.0, 0.0, 0.0))

    # 0-DOF vacuum gripper consumes YAML clearance (0.050 + 0.126 = 0.176 m) and custom overrides.
    vac_default_heights = dry_heights(runtime_config=vac_default_cfg)
    assert vac_default_heights.grasp_link6_z == pytest.approx(0.176)
    vac_defaults = scene_mod._robot_defaults("xarm6", runtime_config=vac_custom_cfg)
    assert vac_defaults["grasp_link6_z"] == pytest.approx(0.175)
    assert vac_defaults["excluded_geometry_pairs"] == (("link6_0", "xarm_vacuum_gripper_link_0"),)
    vac_heights = dry_heights(runtime_config=vac_custom_cfg)
    assert vac_heights.gripper is not None
    assert vac_heights.gripper.tcp_offset_mm_deg == pytest.approx((0.0, 0.0, 140.0, 0.0, 0.0, 0.0))

    # F/T sensor present in runtime_config must NOT double-count tool_lift_m (0.0586 m).
    ft_heights = dry_heights(runtime_config=ft_cfg)
    assert ft_heights.finger_z_offset == pytest.approx(0.1786 + 0.0586)
    assert ft_heights.grasp_link6_z == pytest.approx(0.1886 + 0.0586)
    assert dry_heights("xarm6", ft_sensor="ft_sensor_ai1500", runtime_config=ft_cfg).grasp_link6_z == pytest.approx(
        ft_heights.grasp_link6_z
    )

    # Conflicting explicit arguments against runtime_config fail closed.
    with pytest.raises(ValueError, match="conflicts with runtime_config.robot.key"):
        dry_heights("lite6", runtime_config=custom_cfg)
    with pytest.raises(ValueError, match="conflicts with runtime_config.gripper"):
        dry_heights("xarm6", gripper="robotiq_2f_85", runtime_config=custom_cfg)
    with pytest.raises(ValueError, match="conflicts with runtime_config.robot.ft_sensor"):
        dry_heights("xarm6", ft_sensor="other_sensor", runtime_config=ft_cfg)

    # Pick-place program, scene dry_heights, and packaging_layout agree on shared TCP & clearance overrides.
    pp_heights = dry_heights(runtime_config=pp_parity_cfg)
    pp_program = pick_place._build_program(pp_parity_cfg)
    pp_descend = next(seg for seg in pp_program.segments if seg.label == "descend")
    pkg_layout = packaging_layout(pkg_custom_cfg)
    pkg_program = build_packaging_program(pkg_custom_cfg)
    pkg_descend = next(seg for seg in pkg_program.segments if seg.label == "descend")
    assert pp_heights.grasp_link6_z == pytest.approx(0.220)
    assert pkg_layout.grasp_link6_z_m == pytest.approx(0.220)
    assert pp_descend.pose_end == pytest.approx((0.30 - 0.012, 0.00 - 0.005, 0.220))
    assert pkg_descend.pose_end == pytest.approx((0.30 - 0.012, 0.00 - 0.005, 0.220))


def test_build_scene_derives_all_options_from_runtime_config_without_reloading(monkeypatch) -> None:
    from ufactory.trajectory import scene as scene_mod

    cfg = load_runtime_config(
        "xarm6",
        overrides={
            "robot.urdf": "assembly:gripper_g2+ft_sensor_ai1500",
            "simulation.substeps": 4,
            "simulation.solver_iterations": 120,
            "simulation.noslip_iterations": 8,
            "simulation.constraint_time_constant_s": 0.015,
            "simulation.use_gjk_collision": False,
            "gripper.tcp_offset": [0.0, 0.0, 190.0, 0.0, 0.0, 0.0],
            "gripper.excluded_geometry_pairs": [["left_finger_0", "right_finger_0"]],
            "task.parameters.fixed_object_position_m": [0.33, -0.02, 0.020],
            "task.parameters.fixed_target_position_m": [0.29, 0.24, 0.020],
            "task.parameters.object_size_m": [0.040, 0.040, 0.040],
        },
    )

    def _forbid_reload(*args, **kwargs):
        raise AssertionError("build_scene must not reload defaults when runtime_config is passed")

    captured: dict[str, object] = {}

    class _StopBuild(RuntimeError):
        pass

    class _FakeScene:
        def __init__(self, *, sim_options, rigid_options, viewer_options, show_viewer):
            captured["sim_options"] = sim_options
            captured["rigid_options"] = rigid_options
            captured["show_viewer"] = show_viewer
            captured["entities"] = []

        def add_entity(self, morph, surface=None):
            entity = SimpleNamespace(morph=morph, surface=surface, get_link=lambda name: name)
            captured["entities"].append(entity)
            return entity

        def build(self, n_envs=1):
            raise _StopBuild("captured")

    fake_gs = SimpleNamespace(
        options=SimpleNamespace(
            SimOptions=lambda **kw: kw,
            ViewerOptions=lambda **kw: kw,
        ),
        morphs=SimpleNamespace(
            URDF=lambda **kw: ("URDF", kw),
            Box=lambda **kw: ("Box", kw),
            Sphere=lambda **kw: ("Sphere", kw),
        ),
        surfaces=SimpleNamespace(Rough=lambda **kw: kw),
        textures=SimpleNamespace(ColorTexture=lambda **kw: kw),
        Scene=_FakeScene,
    )

    monkeypatch.setattr(scene_mod, "load_runtime_config", _forbid_reload)
    monkeypatch.setattr(scene_mod.GenesisRuntimeManager, "active", staticmethod(lambda: None))
    monkeypatch.setattr(scene_mod, "_genesis", lambda: fake_gs)
    monkeypatch.setattr(scene_mod, "make_rigid_options", lambda _gs, **kw: kw)
    monkeypatch.setattr(scene_mod, "glb_view_surface", lambda: None)
    monkeypatch.setattr(
        scene_mod,
        "_robot_urdf_for_visual_model",
        lambda runtime, visual_model, *, ft_sensor=None: (
            captured.setdefault("urdf_call", (runtime.model.key, runtime.gripper.family, visual_model, ft_sensor))
            and "fake.urdf",
            False,
        ),
    )
    monkeypatch.setattr(
        scene_mod,
        "apply_collision_geometry_filters",
        lambda _robot, pairs: captured.setdefault("excluded_pairs", pairs),
    )
    import ufactory.simulation as sim_pkg

    monkeypatch.setattr(sim_pkg, "add_contact_force_sensor", lambda *_a, **_kw: None)

    with pytest.raises(_StopBuild, match="captured"):
        build_scene(runtime_config=cfg)

    assert captured["urdf_call"] == ("xarm6_1305", "g2", "glb", "ft_sensor_ai1500")
    assert captured["sim_options"] == {"dt": pytest.approx(1.0 / 200.0), "substeps": 4}
    rigid = captured["rigid_options"]
    assert isinstance(rigid, dict)
    assert rigid["iterations"] == 120
    assert rigid["noslip_iterations"] == 8
    assert rigid["constraint_timeconst"] == pytest.approx(0.015)
    assert rigid["use_gjk_collision"] is False
    assert captured["show_viewer"] is False
    assert captured["excluded_pairs"] == (("left_finger_0", "right_finger_0"),)
    entities = captured["entities"]
    assert isinstance(entities, list)
    obj_morph_kind, obj_morph_kw = entities[3].morph
    target_morph_kind, target_morph_kw = entities[4].morph
    assert obj_morph_kind == "Box"
    assert obj_morph_kw["size"] == pytest.approx((0.040, 0.040, 0.040))
    assert obj_morph_kw["pos"] == pytest.approx((0.30 + 0.33, -0.02, 0.4 + 0.020))
    assert target_morph_kind == "Sphere"
    assert target_morph_kw["pos"] == pytest.approx((0.30 + 0.29, 0.24, 0.4 + 0.020))

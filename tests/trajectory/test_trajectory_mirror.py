"""Tests for the kinematic Genesis mirror executor."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from ufactory.config import load_runtime_config
from ufactory.robots.runtime import get_gripper_control_params
from ufactory.simulation import GenesisRuntimeManager
from ufactory.trajectory.ik import compile_cartesian_program_to_joint_stream
from ufactory.trajectory.mirror_executor import (
    LITE6_MIRROR_VISUAL_GAP_SHRINK_M,
    AsyncMirrorBridge,
    KinematicCarryTracker,
    TrajKinematicMirror,
    mirror_grip_drive_for_gap_m,
    resolve_segment_start_arm_q,
    resolve_tick_arm_q,
    resolve_tick_grip_drive,
)
from ufactory.trajectory.planner import CartesianWaypoint, TrajectoryPlannerConfig, plan_mixed_waypoints
from ufactory.trajectory.scene import build_scene, drive_for_gap_m

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_waypoints() -> list[dict]:
    obj_x, obj_y = 0.30, 0.00
    place_x, place_y = 0.30, 0.30
    home = [0.30, 0.00, 0.30]
    finger_z_offset = 0.1026
    grasp_z = 0.010 + 0.015 + 0.061 + finger_z_offset
    pre_grasp_z = grasp_z + 0.10
    lift_z = 0.30
    grip_open_m = 0.084
    grip_close_m = 0.024
    grip_duration_s = 2.0

    pre_grasp = [obj_x, obj_y, pre_grasp_z]
    grasp = [obj_x, obj_y, grasp_z]
    lift = [obj_x, obj_y, lift_z]
    place_top = [place_x, place_y, lift_z]
    place_grasp = [place_x, place_y, grasp_z]
    retreat = [place_x, place_y, lift_z]

    return [
        {"type": "movel", "pose_start": home, "pose_end": pre_grasp, "label": "home->pregrasp"},
        {"type": "movel", "pose_start": pre_grasp, "pose_end": grasp, "label": "descend"},
        {
            "type": "gripper",
            "gap_start": grip_open_m,
            "gap_end": grip_close_m,
            "duration": grip_duration_s,
            "label": "grip",
        },
        {"type": "movel", "pose_start": grasp, "pose_end": lift, "label": "lift"},
        {"type": "movel", "pose_start": lift, "pose_end": place_top, "label": "transit"},
        {"type": "movel", "pose_start": place_top, "pose_end": place_grasp, "label": "place-descend"},
        {
            "type": "gripper",
            "gap_start": grip_close_m,
            "gap_end": grip_open_m,
            "duration": grip_duration_s,
            "label": "release",
        },
        {"type": "movel", "pose_start": place_grasp, "pose_end": retreat, "label": "retreat"},
        {"type": "movel", "pose_start": retreat, "pose_end": home, "label": "return-home"},
    ]


def _default_mixed_waypoints() -> tuple[list[object], list[float]]:
    legacy = _default_waypoints()
    start_xyz = list(legacy[0]["pose_start"])
    waypoints: list[object] = []
    for wp in legacy:
        if wp["type"] == "movel":
            waypoints.append(CartesianWaypoint(wp["pose_end"], label=wp["label"]))
        else:
            waypoints.append(wp)
    return waypoints, start_xyz


def _default_program():
    waypoints, start_xyz = _default_mixed_waypoints()
    config = TrajectoryPlannerConfig(
        robot_key="xarm6",
        rate=50.0,
        speed_rad_s=0.35,
        mvacc_rad_s2=2.0,
        z_min_m=0.0,
    )
    return plan_mixed_waypoints(config, waypoints, start_xyz=start_xyz)


# Genesis only supports one gs.init() per process, so every test that needs a
# real scene must share a single module-scoped build_scene() call rather than
# building its own.
_PRISTINE_OBJ_STATE: dict[str, object] = {}


@pytest.fixture(scope="module")
def shared_ctx():
    config = load_runtime_config("xarm6")
    with GenesisRuntimeManager(config.simulation):
        ctx = build_scene(rate=config.simulation.rate_hz, substeps=config.simulation.substeps, show_viewer=False)
        _PRISTINE_OBJ_STATE["pos"] = ctx.obj.get_pos().clone()
        _PRISTINE_OBJ_STATE["quat"] = ctx.obj.get_quat().clone()
        _PRISTINE_OBJ_STATE["robot_qpos"] = ctx.robot.get_qpos()[0].detach().cpu().numpy().astype(np.float64).copy()
        yield ctx


@pytest.mark.gpu
def test_scene_home_pose_matches_program_start_and_first_segment_accel(shared_ctx):
    from ufactory.cli.pick_place import _backends, _build_program, _home_xyz_m
    from ufactory.safety.statistics import compute_motion_statistics
    from ufactory.trajectory.trajectory_check import create_safety_gate

    ctx = shared_ctx
    config = load_runtime_config("xarm6")
    arm_idx = list(ctx.arm_dof_idx)
    q_home = np.asarray(ctx.home_qpos, dtype=np.float64)[arm_idx]
    q_init = np.asarray(_PRISTINE_OBJ_STATE["robot_qpos"], dtype=np.float64)[arm_idx]
    np.testing.assert_allclose(q_init, q_home, atol=5e-3)

    kinematics, collision = _backends(config, Path(ctx.robot_urdf_path), calibrated_g2=True)
    offset_m = np.asarray(kinematics.forward(q_home), dtype=np.float64)[:3] - _home_xyz_m(config)
    assert np.linalg.norm(offset_m) <= 1e-5, offset_m

    program = _build_program(config, q_home=q_home)
    gate = create_safety_gate(
        config,
        kinematics=kinematics,
        collision=collision,
        urdf_path=ctx.robot_urdf_path,
        calibration_sha256="0" * 64,
        scene_sha256="0" * 64,
    )
    timeline, violations = gate._build_timeline(program)
    assert timeline is not None and not violations, violations
    stats = compute_motion_statistics(timeline.q_rad, timeline.xyz_m, rate_hz=program.rate)
    limit = config.motion.cartesian_acceleration_m_s2
    assert stats.max_cartesian_acceleration_m_s2 <= limit * 1.001 + 1e-12
    report = gate.check_trajectory(program, executor="servo_cartesian")
    assert report.passed, [f"{v.type.value}:{v.stage}:{v.message}" for v in report.violations]


def _fresh_mirror(ctx, program) -> TrajKinematicMirror:
    """Reset the shared object pose and return a freshly primed mirror (test isolation)."""
    ctx.obj.set_pos(_PRISTINE_OBJ_STATE["pos"], zero_velocity=True)
    ctx.obj.set_quat(_PRISTINE_OBJ_STATE["quat"], zero_velocity=True)
    mirror = TrajKinematicMirror(ctx, program)
    mirror.prime_to_home()
    return mirror


def test_resolve_tick_grip_drive_open_and_close():
    g2_params = get_gripper_control_params("gripper_g2")
    samples = np.array([[0.084], [0.024]], dtype=np.float64)
    open_drive = resolve_tick_grip_drive(samples, 0, g2_params)
    close_drive = resolve_tick_grip_drive(samples, 1, g2_params)
    assert open_drive == pytest.approx(g2_params.open_pos)
    assert close_drive > open_drive


def test_mirror_resolve_tick_chains_init_qpos_and_damping_like_compile(monkeypatch):
    from ufactory.trajectory.segments import JointLimits, make_movel

    recorded: list[tuple[list[float], np.ndarray | None, float | None]] = []

    def fake_solve_link6_ik(_robot, _ik_link, pos_world, *, arm_dof_idx, quat=None, init_qpos=None, damping=None):
        del arm_dof_idx, quat
        seed_copy = None if init_qpos is None else np.asarray(init_qpos, dtype=np.float64).copy()
        recorded.append((list(pos_world), seed_copy, damping))
        return np.full(6, float(len(recorded)) * 0.1, dtype=np.float64)

    monkeypatch.setattr("ufactory.trajectory.mirror_executor.solve_link6_ik", fake_solve_link6_ik)
    ctx = SimpleNamespace(
        robot=object(),
        ik_link=object(),
        arm_dof_idx=[0, 1, 2, 3, 4, 5],
        down_quat=None,
        home_qpos=np.full(6, 0.05, dtype=np.float64),
        robot_key="uf850",
        base_to_world=lambda p: [float(p[0]), float(p[1]), float(p[2])],
    )
    limits = JointLimits(0.35, 2.0, 0.14, 0.8)
    seg = make_movel(
        np.array([0.30, 0.0, 0.30]),
        np.array([0.30, 0.0, 0.25]),
        rate=50.0,
        limits=limits,
        label="descend",
    )
    samples, n = seg.samples(50.0)
    assert n >= 2

    q0 = resolve_tick_arm_q(ctx, seg, samples, 0)
    q1 = resolve_tick_arm_q(ctx, seg, samples, 1)

    # Tick 0 solves pose_start seeded from home_qpos, then samples[0] seeded from pose_start's solution.
    # Tick 1 solves samples[1] seeded from tick 0's solution.
    assert len(recorded) == 3
    np.testing.assert_allclose(recorded[0][1], np.full(6, 0.05))
    np.testing.assert_allclose(recorded[1][1], np.full(6, 0.1))
    np.testing.assert_allclose(recorded[2][1], q0)
    np.testing.assert_allclose(q1, np.full(6, 0.3))
    assert all(call[2] == pytest.approx(0.05) for call in recorded)


def test_mirror_grip_drive_floors_g2_and_lite6_visual_gap():
    """Kinematic mirror must not teleport pads past the cube faces."""
    g2_params = get_gripper_control_params("gripper_g2")
    lite6_params = get_gripper_control_params("lite6_gripper")
    obj_w = 0.030
    g2_ctx = SimpleNamespace(gripper=g2_params, obj_size=(obj_w, obj_w, obj_w))
    lite_ctx = SimpleNamespace(gripper=lite6_params, obj_size=(obj_w, obj_w, obj_w))

    g2_floor = obj_w
    lite_floor = obj_w - LITE6_MIRROR_VISUAL_GAP_SHRINK_M
    assert mirror_grip_drive_for_gap_m(g2_ctx, 0.022) == pytest.approx(drive_for_gap_m(g2_floor, g2_params))
    assert mirror_grip_drive_for_gap_m(g2_ctx, g2_floor + 0.001) == pytest.approx(
        drive_for_gap_m(g2_floor + 0.001, g2_params)
    )
    assert mirror_grip_drive_for_gap_m(lite_ctx, 0.020) == pytest.approx(drive_for_gap_m(lite_floor, lite6_params))


def test_default_pick_place_program_uses_mixed_waypoint_planner():
    program = _default_program()

    assert program.robot_key == "xarm6_1305"
    assert program.metadata["planner"] == "ufactory.trajectory.planner"
    assert program.metadata["kind"] == "mixed"
    assert [seg.label for seg in program.segments] == [
        "home->pregrasp",
        "descend",
        "grip",
        "lift",
        "transit",
        "place-descend",
        "release",
        "retreat",
        "return-home",
    ]


def test_async_mirror_bridge_on_tick_does_not_block_on_tracker():
    """Servo-path on_tick must return without waiting for scene.step / tracker work."""
    started = threading.Event()
    release = threading.Event()
    applied: list[tuple[object, int]] = []

    class SlowTracker:
        def on_tick(self, seg, tick_idx: int, *, update_visualizer: bool = True) -> None:
            started.set()
            release.wait(timeout=2.0)
            applied.append((seg, tick_idx))

    bridge = AsyncMirrorBridge(SlowTracker())
    seg_a = SimpleNamespace(label="a")
    seg_b = SimpleNamespace(label="b")
    try:
        t0 = time.perf_counter()
        bridge.on_tick(seg_a, 0)
        # Posting must not wait for the slow tracker (budget << tracker hold).
        assert time.perf_counter() - t0 < 0.05
        assert started.wait(timeout=1.0)

        # Latest-wins: while tracker is busy, overwrite pending with seg_b.
        bridge.on_tick(seg_b, 1)
        release.set()
    finally:
        bridge.close()

    assert applied
    assert applied[-1] == (seg_b, 1) or applied == [(seg_a, 0), (seg_b, 1)]
    # Intermediate frames may drop; final applied tick must be the latest posted.
    assert any(item == (seg_b, 1) for item in applied)


def test_async_mirror_bridge_background_consumes_tracker():
    """Background worker must invoke tracker.on_tick for posted samples."""
    calls: list[tuple[object, int]] = []
    done = threading.Event()

    class CountingTracker:
        def on_tick(self, seg, tick_idx: int, *, update_visualizer: bool = True) -> None:
            calls.append((seg, tick_idx))
            if tick_idx == 2:
                done.set()

    tracker = CountingTracker()
    # Guard: bridge must not touch a scene.step on the posting path.
    scene = MagicMock()
    bridge = AsyncMirrorBridge(tracker)
    seg = SimpleNamespace(label="transit", scene=scene)
    try:
        for i in range(3):
            bridge.on_tick(seg, i)
        assert done.wait(timeout=2.0)
    finally:
        bridge.close()

    assert calls
    assert calls[-1] == (seg, 2)
    scene.step.assert_not_called()


def test_async_mirror_bridge_caps_visual_updates_without_dropping_state():
    calls: list[tuple[int, bool]] = []
    first = threading.Event()
    second = threading.Event()

    class Tracker:
        def on_tick(self, _seg, tick_idx: int, *, update_visualizer: bool = True) -> None:
            calls.append((tick_idx, update_visualizer))
            (first if len(calls) == 1 else second).set()

    bridge = AsyncMirrorBridge(Tracker(), max_visual_hz=0.001)
    seg = SimpleNamespace(label="transit")
    try:
        bridge.on_tick(seg, 0)
        assert first.wait(timeout=1.0)
        bridge.on_tick(seg, 1)
        assert second.wait(timeout=1.0)
    finally:
        bridge.close()

    assert calls == [(0, True), (1, False)]


@pytest.mark.gpu
def test_mirror_tick_targets_hold_and_warmup(shared_ctx):
    torch = pytest.importorskip("torch")
    program = _default_program()
    ctx = shared_ctx
    mirror = _fresh_mirror(ctx, program)

    for seg in program.segments:
        samples, n = seg.samples(program.rate)
        for t in range(n):
            if seg.kind == "gripper":
                assert np.isfinite(resolve_tick_grip_drive(samples, t, ctx.gripper))
                continue
            q = resolve_tick_arm_q(ctx, seg, samples, t)
            assert q.shape == (6,) and np.all(np.isfinite(q))

    first_arm = next(seg for seg in program.segments if seg.kind in ("movej", "movel"))
    q_start = resolve_segment_start_arm_q(ctx, first_arm)
    assert q_start.shape == (6,) and np.all(np.isfinite(q_start))

    mirror.prime_to_segment_start(first_arm)
    mirror.hold_step()
    q_after_one_hold = ctx.robot.get_dofs_position()[0, ctx.arm_dof_idx].detach().cpu().numpy().copy()
    for _ in range(200):
        mirror.hold_step()
    q_after_many_holds = ctx.robot.get_dofs_position()[0, ctx.arm_dof_idx].detach().cpu().numpy()
    np.testing.assert_allclose(
        q_after_many_holds,
        q_after_one_hold,
        atol=1e-4,
        err_msg="arm pose kept drifting across repeated hold_step() calls instead of staying steady",
    )

    mirror = _fresh_mirror(ctx, program)
    tracker = KinematicCarryTracker(mirror, grasp_gap_m=0.024)
    obj_pos = ctx.obj.get_pos().clone()
    obj_quat = ctx.obj.get_quat().clone()
    q_arm = mirror.last_q_arm.copy()
    grip_drive = mirror.grip_drive
    tracker.warm_up()
    assert not tracker.attached
    torch.testing.assert_close(ctx.obj.get_pos(), obj_pos)
    torch.testing.assert_close(ctx.obj.get_quat(), obj_quat)
    np.testing.assert_allclose(mirror.last_q_arm, q_arm)
    assert mirror.grip_drive == pytest.approx(grip_drive)


def _run_ticks_through_label(tracker, program, *, stop_after_label: str, start_after_label: str | None = None):
    """Drive ``tracker.on_tick`` sequentially through segments up to and including ``stop_after_label``."""
    started = start_after_label is None
    for seg in program.segments:
        if not started:
            if seg.label == start_after_label:
                started = True
            continue
        _samples, n = seg.samples(program.rate)
        for t in range(n):
            tracker.on_tick(seg, t)
        if seg.label == stop_after_label:
            return seg, n
    raise AssertionError(f"segment labelled {stop_after_label!r} not found after {start_after_label!r}")


@pytest.mark.gpu
def test_kinematic_carry_cartesian_pick_place_and_out_of_reach(shared_ctx):
    torch = pytest.importorskip("torch")
    program = _default_program()
    ctx = shared_ctx
    mirror = _fresh_mirror(ctx, program)
    tracker = KinematicCarryTracker(mirror, grasp_gap_m=0.024)
    spawn_xy = _PRISTINE_OBJ_STATE["pos"][0, :2].clone()

    max_xy_drift_m = 0.0
    for seg in program.segments:
        if seg.label == "lift":
            break
        _samples, n = seg.samples(program.rate)
        for t in range(n):
            tracker.on_tick(seg, t)
            if seg.label == "grip":
                pos_xy = ctx.obj.get_pos()[0, :2]
                max_xy_drift_m = max(max_xy_drift_m, float(torch.norm(pos_xy - spawn_xy).item()))

    assert tracker.attached, "segment-end latch should engage after the grip close segment"
    assert max_xy_drift_m < 0.001, (
        f"grip segment pushed the object {max_xy_drift_m * 1000:.2f} mm in XY (expected < 1 mm with freeze-until-latch)"
    )

    z_at_grasp = float(ctx.obj.get_pos()[0, 2].item())
    _run_ticks_through_label(tracker, program, start_after_label="grip", stop_after_label="lift")
    z_after_lift = float(ctx.obj.get_pos()[0, 2].item())
    assert tracker.attached, "should remain attached through the lift segment"
    assert z_after_lift > z_at_grasp + 0.05, "carried object should rise with the gripper during lift"

    _run_ticks_through_label(tracker, program, start_after_label="lift", stop_after_label="place-descend")
    assert tracker.attached, "should still be attached right before the release segment"

    _run_ticks_through_label(tracker, program, start_after_label="place-descend", stop_after_label="release")
    assert not tracker.attached, "reopening past release_gap_m should unlatch the carry"

    # Out-of-reach object must not falsely latch on close.
    mirror_far = _fresh_mirror(ctx, program)
    tracker_far = KinematicCarryTracker(mirror_far, grasp_gap_m=0.024, attach_dist_m=0.08)
    ctx.obj.set_pos(torch.tensor([[5.0, 5.0, 5.0]], device=ctx.obj.get_pos().device), zero_velocity=True)
    _run_ticks_through_label(tracker_far, program, stop_after_label="grip")
    assert not tracker_far.attached, "closing far from any object must not falsely latch"


@pytest.mark.gpu
def test_kinematic_carry_compiled_movej(shared_ctx):
    source = _default_program()
    ctx = shared_ctx
    compiled = compile_cartesian_program_to_joint_stream(source, ctx)
    assert all(seg.kind in ("movej", "gripper") for seg in compiled.segments)

    mirror = _fresh_mirror(ctx, compiled)
    tracker = KinematicCarryTracker(mirror, grasp_gap_m=0.024)

    _run_ticks_through_label(tracker, compiled, stop_after_label="grip")
    assert tracker.attached
    _run_ticks_through_label(tracker, compiled, start_after_label="grip", stop_after_label="place-descend")
    assert tracker.attached
    _run_ticks_through_label(tracker, compiled, start_after_label="place-descend", stop_after_label="release")
    assert not tracker.attached


@pytest.mark.display
@pytest.mark.skipif(not os.environ.get("DISPLAY"), reason="No DISPLAY for visual dry-run subprocess")
def test_visual_sim_subprocess():
    script = PROJECT_ROOT / "examples" / "simulation" / "pick_place" / "run.py"
    env = os.environ.copy()
    env.setdefault("NUMBA_CACHE_DIR", os.path.expanduser("~/.cache/numba"))
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--robot",
            "xarm6",
            "--mode",
            "sim",
            "--executor",
            "servo_cartesian",
            "--visual",
        ],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    assert proc.stdout is not None
    assert proc.stderr is not None
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []
    viewer_ready = threading.Event()

    def collect(stream, lines: list[str]) -> None:
        for line in iter(stream.readline, ""):
            lines.append(line)
            if "Viewer open. Press Ctrl+C to exit..." in line:
                viewer_ready.set()

    readers = (
        threading.Thread(target=collect, args=(proc.stdout, stdout_lines), daemon=True),
        threading.Thread(target=collect, args=(proc.stderr, stderr_lines), daemon=True),
    )
    for reader in readers:
        reader.start()

    try:
        deadline = time.monotonic() + 1200.0
        while not viewer_ready.wait(timeout=1.0):
            if proc.poll() is not None or time.monotonic() >= deadline:
                break
        stdout = "".join(stdout_lines)
        stderr = "".join(stderr_lines)
        assert viewer_ready.is_set(), (
            f"visual simulation did not reach the viewer hold (exit {proc.poll()})\n"
            f"stdout:\n{stdout[-4000:]}\n"
            f"stderr:\n{stderr[-4000:]}"
        )

        # --visual intentionally holds until the operator closes the window or
        # presses Ctrl+C. Exercise that documented exit path after the viewer is live.
        time.sleep(1.0)
        os.killpg(proc.pid, signal.SIGINT)
        returncode = proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=30)
        for reader in readers:
            reader.join(timeout=5)

    stdout = "".join(stdout_lines)
    stderr = "".join(stderr_lines)
    assert returncode == 0, (
        f"visual simulation failed (exit {returncode})\nstdout:\n{stdout[-4000:]}\nstderr:\n{stderr[-4000:]}"
    )
    assert "trajectory_check=PASS" in stdout
    assert "place_error_mm=" in stdout

"""Simulation replay executor for the trajectory pipeline.

Replays a :class:`ufactory.trajectory.segments.Program` in Genesis: each tick
sets absolute joint targets via PD position control (arm), while MoveL segments
solve link6 IK per tick and Gripper segments map the gap (m) to a drive value.
Reports per-segment duration/profile and final place/home error.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import genesis as gs
import numpy as np
import torch

from ufactory.grippers.lite6 import LITE6_GRIPPER_HOLD_BIAS_GAP_M
from ufactory.robots.capabilities import GripperActuationKind
from ufactory.simulation import CollisionMonitorError, reset_arm_servo, step_arm_servo
from ufactory.simulation.gripper_protocol import SuctionCommand
from ufactory.simulation.pneumatic_gripper import (
    Lite6PneumaticSimGripper,
    VacuumSuctionSimGripper,
    biased_hold_drive,
    has_bilateral_contact_force,
)
from ufactory.trajectory.mirror_executor import resolve_tick_arm_q, resolve_tick_grip_drive
from ufactory.trajectory.scene import TrajSceneContext, drive_for_gap_m
from ufactory.trajectory.segments import Program, Segment

if TYPE_CHECKING:
    from ufactory.trajectory.bio_g2_replay import BioG2SimContext

# Legacy hold bias in physical gap units, normalized by each gripper's travel.
DEFAULT_GRIPPER_HOLD_BIAS_GAP_M = 0.0069
# Lite6 uses a binary pneumatic actuator without position feedback: full-stroke
# bias keeps driving toward the closed limit while force_range (±3 N) clamps load.
LITE6_GRIPPER_CONTACT_HOLD_BIAS_GAP_M = LITE6_GRIPPER_HOLD_BIAS_GAP_M
DEFAULT_GRASP_WELD_ATTACH_DIST_M = 0.08
# Final metrics are observations, not extra trajectory commands.  Two physics
# ticks let the last already-issued PD target take effect before measuring,
# avoiding a one-tick tracking-lag artifact at the return-home boundary.
DEFAULT_FINAL_METRIC_SETTLE_S = 0.04


@dataclass
class PhaseStatus:
    label: str
    seg_index: int
    ticks: int
    duration: float
    v_max: float
    a_max: float
    eside_arm_mm: float = 0.0
    eside_grip_mm: float = 0.0
    obj_pos_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    link6_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ik_duration_ms: float = 0.0
    ik_failures: int = 0
    cpu_gpu_syncs: int = 0


@dataclass
class SimReport:
    phases: list[PhaseStatus] = field(default_factory=list)
    place_error_mm: float = 0.0
    home_drift_mm: float = 0.0
    total_ticks: int = 0
    total_duration: float = 0.0
    metric_settle_ticks: int = 0
    completed: bool = True
    error_code: int = 0
    timeout_phase: str | None = None
    failure_reason: str | None = None
    collision_event: dict | None = None
    physics_profile: str | None = None
    physics_parameters: dict = field(default_factory=dict)
    confirmations: dict = field(default_factory=dict)
    timing_passed: bool = True
    transport_passed: bool = False
    acceptance: dict = field(default_factory=dict)
    records: list[dict] = field(default_factory=list, repr=False)
    record_paths: dict = field(default_factory=dict)


def physics_steps_for_tick(
    sim_rate_hz: float,
    control_rate_hz: float,
    accumulator_s: float = 0.0,
) -> tuple[int, float]:
    """Return ``(physics_steps, next_accumulator_s)`` for one control tick.

    When ``sim_rate_hz == control_rate_hz`` (default 50 Hz), returns ``(1, 0.0)``.
    When Genesis runs at a higher rate (e.g. 100 Hz or 250 Hz with a 50 Hz servo
    stream), executes matching sub-ticks so simulated time tracks command time.
    """
    sim_r = float(sim_rate_hz)
    ctrl_r = float(control_rate_hz)
    if not math.isfinite(sim_r) or sim_r <= 0.0:
        raise ValueError("sim_rate_hz must be finite and positive")
    if not math.isfinite(ctrl_r) or ctrl_r <= 0.0:
        raise ValueError("control_rate_hz must be finite and positive")
    if math.isclose(sim_r, ctrl_r, rel_tol=1e-9, abs_tol=1e-9):
        return 1, 0.0
    sim_dt = 1.0 / sim_r
    total = float(accumulator_s) + (1.0 / ctrl_r)
    steps = int(math.floor((total + 1e-12) / sim_dt))
    remainder = max(0.0, total - steps * sim_dt)
    if abs(remainder - sim_dt) <= 1e-12:
        steps += 1
        remainder = 0.0
    return steps, remainder


def resolve_sim_rate_hz(ctx: TrajSceneContext, default_rate_hz: float) -> float:
    sim_params = getattr(ctx, "simulation_parameters", None)
    if isinstance(sim_params, dict) and sim_params.get("sim_rate_hz") is not None:
        return float(sim_params["sim_rate_hz"])
    sim_rate = getattr(ctx, "sim_rate_hz", None)
    if sim_rate is not None and isinstance(sim_rate, (int, float)) and not isinstance(sim_rate, bool):
        return float(sim_rate)
    return float(default_rate_hz)


def replay_sim(
    program: Program,
    ctx: TrajSceneContext | BioG2SimContext | Any,
    *,
    gripper_holds_after_grasp: bool = True,
    gripper_hold_bias_gap_m: float | None = None,
    stabilize_grasp_weld: bool = False,
    grasp_weld_attach_dist_m: float = DEFAULT_GRASP_WELD_ATTACH_DIST_M,
    final_metric_settle_s: float = DEFAULT_FINAL_METRIC_SETTLE_S,
    on_phase: Callable[[PhaseStatus, Segment], None] | None = None,
    on_tick: Callable[[Segment, int], None] | None = None,
    csv_path: object | None = None,
    sim_report_path: object | None = None,
) -> SimReport:
    """Replay ``program`` in the Genesis scene and return a SimReport.

    MoveJ segments stream arm joint targets directly; MoveL segments solve
    link6 IK per tick (base->world). Gripper segments stream the drive value.
    During the close segment, the planned target may intentionally be smaller
    than the object width to create contact. Once the close finishes, subsequent
    arm segments hold the actually reached drive value plus a small bias instead
    of continuing to chase the over-closed target. This keeps a clamp load while
    avoiding persistent finger penetration into the cube.  Final metrics are
    sampled after a short physics-only settling window while the final approved
    targets remain latched; this does not append or alter trajectory commands.
    ``on_tick`` runs after each commanded physics step and is intended for
    diagnostics that need to observe intra-segment ordering.
    """
    if program.metadata.get("task") == "bio_g2_microplate":
        from ufactory.trajectory.bio_g2_replay import replay_bio_g2

        return replay_bio_g2(
            program,
            ctx,
            csv_path=csv_path,
            sim_report_path=sim_report_path,
        )
    sim_gripper = getattr(ctx, "sim_gripper", None)
    caps = getattr(sim_gripper, "capabilities", None)
    actuation_kind = None if caps is None else caps.actuation_kind
    family = getattr(ctx.gripper, "family", "")
    if actuation_kind is GripperActuationKind.LINKAGE_SERVO or family in {"g2", "robotiq_2f_85", "robotiq_2f_140"}:
        from ufactory.trajectory.g2_replay import replay_linkage

        return replay_linkage(
            program,
            ctx,
            final_metric_settle_s=final_metric_settle_s,
            on_phase=on_phase,
            on_tick=on_tick,
            csv_path=csv_path,
            sim_report_path=sim_report_path,
        )
    robot = ctx.robot
    scene = ctx.scene
    ik_link = ctx.ik_link
    arm_idx = ctx.arm_dof_idx
    grip_idx = ctx.gripper_dof_idx
    grip_control_idx = (
        ctx.all_gripper_dof_idx if getattr(ctx, "control_all_gripper_dofs", False) else ctx.gripper_dof_idx
    )
    control_all_on_open = bool(getattr(ctx, "control_all_gripper_dofs_on_open", False))
    configured_open_idx = list(getattr(ctx, "gripper_open_dof_idx", ()))
    if configured_open_idx:
        opening_grip_control_idx = configured_open_idx
    elif control_all_on_open:
        opening_grip_control_idx = ctx.all_gripper_dof_idx
    else:
        opening_grip_control_idx = grip_control_idx
    initial_opening_grip_control_idx = list(getattr(ctx, "gripper_initial_open_dof_idx", ()))
    initial_opening_clearance_m = float(getattr(ctx, "gripper_initial_open_clearance_m", 0.0))
    pneumatic_gripper = sim_gripper if isinstance(sim_gripper, Lite6PneumaticSimGripper) else None
    suction_gripper = sim_gripper if isinstance(sim_gripper, VacuumSuctionSimGripper) else None
    binary_gripper_commands = bool(
        getattr(ctx, "gripper_binary_commands", False) or (actuation_kind is GripperActuationKind.PNEUMATIC_BINARY)
    )
    all_opening_grip_control_idx = list(dict.fromkeys([*initial_opening_grip_control_idx, *opening_grip_control_idx]))
    gripper_buffer_width = max(len(grip_control_idx), len(all_opening_grip_control_idx))
    opening_only_grip_idx = [idx for idx in all_opening_grip_control_idx if idx not in grip_control_idx]
    rate = float(program.rate)
    ctrl_dt = 1.0 / rate
    sim_rate_hz = resolve_sim_rate_hz(ctx, rate)
    sim_dt = 1.0 / sim_rate_hz
    sim_time_acc = 0.0
    if not np.isfinite(final_metric_settle_s) or final_metric_settle_s < 0.0:
        raise ValueError("final_metric_settle_s must be finite and non-negative")
    report = SimReport(total_duration=program.total_duration, total_ticks=program.total_ticks)

    gripper = ctx.gripper
    if gripper_hold_bias_gap_m is None:
        if pneumatic_gripper is not None:
            gripper_hold_bias_gap_m = pneumatic_gripper.hold_bias_gap_m
        elif actuation_kind is GripperActuationKind.PNEUMATIC_BINARY or getattr(gripper, "family", "") == "lite6":
            gripper_hold_bias_gap_m = LITE6_GRIPPER_CONTACT_HOLD_BIAS_GAP_M
        else:
            gripper_hold_bias_gap_m = DEFAULT_GRIPPER_HOLD_BIAS_GAP_M
    if pneumatic_gripper is not None:
        pneumatic_gripper.reset()
    elif suction_gripper is not None:
        suction_gripper.reset()
    current_grip_drive = drive_for_gap_m(gripper.open_gap_m, gripper)
    last_q_arm = ctx.home_qpos[arm_idx].astype(np.float64).copy() if len(ctx.home_qpos) else None
    prev_q_arm = None if last_q_arm is None else last_q_arm.copy()
    arm_servo = getattr(ctx, "arm_servo", None)
    arm_controller = getattr(ctx, "arm_controller", None)
    arm_feedforward = bool(getattr(ctx, "arm_feedforward", False))
    arm_collision_monitor = getattr(ctx, "arm_collision_monitor", None)
    if arm_collision_monitor is not None:
        arm_collision_monitor.reset()
    if arm_servo is not None and last_q_arm is not None:
        reset_arm_servo(arm_servo, last_q_arm, arm_controller=arm_controller)
    zero_arm_qd = np.zeros(len(arm_idx), dtype=np.float64)
    grasp_welded = False
    buffers = _TensorBuffers(
        arm=torch.empty((1, len(arm_idx)), device=gs.device, dtype=gs.tc_float),
        gripper=torch.empty((1, gripper_buffer_width), device=gs.device, dtype=gs.tc_float),
        arm_cpu=torch.empty((1, len(arm_idx)), device="cpu", dtype=gs.tc_float),
        gripper_cpu=torch.empty((1, gripper_buffer_width), device="cpu", dtype=gs.tc_float),
    )
    buffers.arm_numpy = buffers.arm_cpu.numpy()
    buffers.gripper_numpy = buffers.gripper_cpu.numpy()

    current_status: PhaseStatus | None = None
    try:
        for si, seg in enumerate(program.segments):
            samples, n = seg.samples(rate)
            if n == 0:
                continue
            status = PhaseStatus(
                label=seg.label or seg.kind,
                seg_index=si,
                ticks=n,
                duration=seg.duration,
                v_max=seg.v_max,
                a_max=seg.a_max,
            )
            current_status = status
            if seg.kind == "gripper":
                is_holding_gap = (
                    seg.gap_start is not None
                    and seg.gap_end is not None
                    and abs(float(seg.gap_end) - float(seg.gap_start)) < 1e-12
                )
                is_closing = (
                    gripper_holds_after_grasp
                    and seg.gap_start is not None
                    and seg.gap_end is not None
                    and seg.gap_end < seg.gap_start
                )
                is_opening = seg.gap_start is not None and seg.gap_end is not None and seg.gap_end > seg.gap_start
                is_holding_fully_open = (
                    is_holding_gap
                    and seg.gap_end is not None
                    and abs(float(seg.gap_end) - float(gripper.open_gap_m)) < 1e-12
                )
                if is_holding_fully_open and initial_opening_grip_control_idx:
                    segment_grip_control_idx = initial_opening_grip_control_idx
                else:
                    segment_grip_control_idx = opening_grip_control_idx if is_opening else grip_control_idx
                if is_opening and grasp_welded:
                    _delete_grasp_weld(ctx)
                    grasp_welded = False
                contact_hold_drive: float | None = None
                final_target_drive = resolve_tick_grip_drive(samples, n - 1, gripper)
                if suction_gripper is not None:
                    midpoint_gap_m = 0.5 * (float(gripper.open_gap_m) + float(getattr(gripper, "closed_gap_m", 0.0)))
                    suction_target = float(seg.gap_end) <= midpoint_gap_m if seg.gap_end is not None else is_closing
                    suction_gripper.send_command(SuctionCommand(suction_on=suction_target))
                elif pneumatic_gripper is not None and (is_closing or is_opening):
                    pneumatic_gripper.command_from_gap_m(
                        float(seg.gap_end if seg.gap_end is not None else (gripper.open_gap_m if is_opening else 0.0))
                    )
                opening_start_targets: dict[int, float] | None = None
                opening_start_finger_span_m: float | None = None
                nominal_opening_start_drive: float | None = None
                if is_opening and all_opening_grip_control_idx:
                    opening_positions = (
                        robot.get_dofs_position(all_opening_grip_control_idx)[0]
                        .detach()
                        .cpu()
                        .numpy()
                        .astype(np.float64)
                    )
                    opening_start_targets = dict(zip(all_opening_grip_control_idx, opening_positions, strict=True))
                    if initial_opening_grip_control_idx and initial_opening_clearance_m > 0.0:
                        opening_start_finger_span_m = _finger_span_m(ctx)
                    nominal_opening_start_drive = resolve_tick_grip_drive(samples, 0, gripper)
                for t in range(n):
                    planned_grip_drive = resolve_tick_grip_drive(samples, t, gripper)
                    grip_targets: np.ndarray | None = None
                    if is_opening and all_opening_grip_control_idx:
                        assert opening_start_targets is not None
                        assert nominal_opening_start_drive is not None
                        denominator = final_target_drive - nominal_opening_start_drive
                        alpha = (
                            1.0
                            if binary_gripper_commands or abs(denominator) < 1e-12
                            else (planned_grip_drive - nominal_opening_start_drive) / denominator
                        )
                        alpha = float(np.clip(alpha, 0.0, 1.0))
                        if (
                            opening_start_finger_span_m is not None
                            and _finger_span_m(ctx) < opening_start_finger_span_m + initial_opening_clearance_m
                        ):
                            segment_grip_control_idx = initial_opening_grip_control_idx
                        else:
                            segment_grip_control_idx = opening_grip_control_idx
                        grip_targets = np.asarray(
                            [
                                opening_start_targets[idx] + alpha * (final_target_drive - opening_start_targets[idx])
                                for idx in segment_grip_control_idx
                            ],
                            dtype=np.float64,
                        )
                        drive_start = opening_start_targets.get(grip_idx[0], planned_grip_drive)
                        current_grip_drive = float(drive_start + alpha * (final_target_drive - drive_start))
                    elif not is_holding_gap:
                        current_grip_drive = (
                            contact_hold_drive if contact_hold_drive is not None else planned_grip_drive
                        )
                    n_phys, sim_time_acc = physics_steps_for_tick(sim_rate_hz, rate, sim_time_acc)
                    _step(
                        robot,
                        scene,
                        arm_idx,
                        segment_grip_control_idx,
                        last_q_arm,
                        grip_drive=current_grip_drive,
                        grip_targets=grip_targets,
                        buffers=buffers,
                        physics_steps=n_phys,
                        arm_servo=arm_servo,
                        arm_controller=arm_controller,
                        arm_feedforward=arm_feedforward,
                        sim_dt=sim_dt,
                        target_qd=zero_arm_qd,
                        suction_gripper=suction_gripper,
                        arm_collision_monitor=arm_collision_monitor,
                        phase=status.label,
                        tick=t,
                    )
                    assert_finite_replay_state(ctx, phase=status.label, tick=t)
                    if on_tick is not None:
                        on_tick(seg, t)
                    if (
                        is_closing
                        and _latches_contact_during_close(gripper, sim_gripper=sim_gripper)
                        and contact_hold_drive is None
                        and _has_bilateral_finger_object_contact(ctx)
                    ):
                        contact_hold_drive = _biased_gripper_hold_drive(
                            _current_drive(robot, grip_idx),
                            final_target_drive,
                            gripper,
                            gripper_hold_bias_gap_m,
                        )
                        current_grip_drive = contact_hold_drive
                if is_closing:
                    # The normalized closing fraction has the same direction for
                    # G2 and Lite6 despite their opposite joint directions.
                    if grip_idx:
                        if contact_hold_drive is not None:
                            current_grip_drive = contact_hold_drive
                        else:
                            current_grip_drive = _biased_gripper_hold_drive(
                                _current_drive(robot, grip_idx),
                                current_grip_drive,
                                gripper,
                                gripper_hold_bias_gap_m,
                            )
                    if stabilize_grasp_weld and _should_weld_grasp(ctx, float(grasp_weld_attach_dist_m)):
                        _add_grasp_weld(ctx)
                        grasp_welded = True
            else:
                for t in range(n):
                    ik_started = time.perf_counter_ns()
                    try:
                        q_arm = resolve_tick_arm_q(ctx, seg, samples, t, init_qpos=last_q_arm, dt_s=1.0 / rate)
                    except Exception:
                        status.ik_failures += 1
                        raise
                    finally:
                        if seg.kind == "movel":
                            status.ik_duration_ms += (time.perf_counter_ns() - ik_started) / 1e6
                    last_q_arm = q_arm
                    target_qd = (
                        zero_arm_qd
                        if prev_q_arm is None
                        else np.clip((q_arm - prev_q_arm) / ctrl_dt, -math.pi, math.pi)
                    )
                    prev_q_arm = q_arm.copy()
                    n_phys, sim_time_acc = physics_steps_for_tick(sim_rate_hz, rate, sim_time_acc)
                    _step(
                        robot,
                        scene,
                        arm_idx,
                        grip_control_idx,
                        q_arm,
                        grip_drive=current_grip_drive,
                        buffers=buffers,
                        physics_steps=n_phys,
                        arm_servo=arm_servo,
                        arm_controller=arm_controller,
                        arm_feedforward=arm_feedforward,
                        sim_dt=sim_dt,
                        target_qd=target_qd,
                        suction_gripper=suction_gripper,
                        arm_collision_monitor=arm_collision_monitor,
                        phase=status.label,
                        tick=t,
                    )
                    assert_finite_replay_state(ctx, phase=status.label, tick=t)
                    if on_tick is not None:
                        on_tick(seg, t)

            # End-side error vs the segment target (both in world frame).
            if seg.kind == "movel" and seg.pose_end is not None:
                target_world = np.asarray(ctx.base_to_world(seg.pose_end), dtype=np.float64)
                link6_w = ik_link.get_pos()[0]
                final_world = np.array([link6_w[i].item() for i in range(3)])
                status.cpu_gpu_syncs += 3
                status.eside_arm_mm = float(np.linalg.norm(final_world - target_world) * 1000.0)
            # Snapshot obj + link6 (world, m -> mm) for diagnostics.
            op = ctx.obj.get_pos()[0]
            status.obj_pos_mm = (
                float(op[0].item()) * 1000.0,
                float(op[1].item()) * 1000.0,
                float(op[2].item()) * 1000.0,
            )
            lp = ik_link.get_pos()[0]
            status.link6_mm = (float(lp[0].item()) * 1000.0, float(lp[1].item()) * 1000.0, float(lp[2].item()) * 1000.0)
            status.cpu_gpu_syncs += 6
            if on_phase is not None:
                on_phase(status, seg)
            report.phases.append(status)
            current_status = None

        # Observe after the final already-issued target has had a brief chance to
        # settle.  Bare steps retain Genesis' latched arm/gripper control targets.
        report.metric_settle_ticks = int(np.ceil(float(final_metric_settle_s) * rate))
        for settle_tick in range(report.metric_settle_ticks):
            n_phys, sim_time_acc = physics_steps_for_tick(sim_rate_hz, rate, sim_time_acc)
            for _ in range(n_phys):
                if arm_servo is not None and last_q_arm is not None:
                    step_arm_servo(
                        robot,
                        arm_idx,
                        last_q_arm,
                        dt_s=sim_dt,
                        arm_servo=arm_servo,
                        target_qd=zero_arm_qd,
                        arm_controller=arm_controller,
                        enable_feedforward=arm_feedforward,
                    )
                scene.step()
                if arm_collision_monitor is not None:
                    arm_collision_monitor.observe_and_raise(
                        scene,
                        dt_s=sim_dt,
                        target_qd_rad_s=zero_arm_qd,
                        arm_servo=arm_servo,
                        arm_feedforward=arm_feedforward,
                        phase="final-settle",
                        tick=settle_tick,
                    )
            assert_finite_replay_state(ctx, phase="final-settle", tick=settle_tick)
    except CollisionMonitorError as exc:
        if current_status is not None and current_status not in report.phases:
            current_status.ticks = max(1, exc.tick + 1)
            current_status.duration = current_status.ticks / rate
            report.phases.append(current_status)
        report.completed = False
        report.error_code = int(exc.error_code)
        report.failure_reason = str(exc.result.message)
        if arm_collision_monitor is not None:
            report.collision_event = arm_collision_monitor.collision_event_dict(
                exc.result,
                phase=exc.phase,
                tick=exc.tick,
            )

    # Final metrics: place error + home drift, both against the complete
    # three-dimensional positions consumed when the scene was constructed.
    obj_pos = ctx.obj.get_pos()[0]
    place_target_world = np.asarray(ctx.base_to_world(ctx.place_pos_base), dtype=np.float64)
    place_target_t = torch.as_tensor(place_target_world, device=obj_pos.device, dtype=obj_pos.dtype)
    report.place_error_mm = float(torch.norm(obj_pos - place_target_t).item() * 1000.0)
    final_link6 = np.array([ik_link.get_pos()[0][i].item() for i in range(3)])
    home_world = np.array(ctx.base_to_world(ctx.home_pos_base))
    report.home_drift_mm = float(np.linalg.norm(final_link6 - home_world) * 1000.0)
    if opening_only_grip_idx:
        # Opening may temporarily put extra mimic DOFs into position-control
        # mode.  Genesis latches that mode across replay calls, so a later
        # close that intentionally drives only the master joint would otherwise
        # fight the stale open target.  Return those release-only DOFs to
        # passive zero-force mode after all metrics have been sampled.
        robot.control_dofs_force(
            torch.zeros((1, len(opening_only_grip_idx)), device=gs.device, dtype=gs.tc_float),
            opening_only_grip_idx,
        )
    if csv_path is not None or sim_report_path is not None:
        from ufactory.trajectory.g2_replay import save_sim_report

        save_sim_report(report, csv_path, sim_report_path)
    return report


@dataclass
class _TensorBuffers:
    arm: torch.Tensor
    gripper: torch.Tensor
    arm_cpu: torch.Tensor
    gripper_cpu: torch.Tensor
    arm_numpy: np.ndarray | None = None
    gripper_numpy: np.ndarray | None = None


def assert_finite_replay_state(ctx: TrajSceneContext, *, phase: str, tick: int) -> None:
    """Fail at the first corrupted trajectory state with phase-local context."""

    all_gripper_dof_idx = list(getattr(ctx, "all_gripper_dof_idx", ctx.gripper_dof_idx))
    dof_idx = list(dict.fromkeys([*ctx.arm_dof_idx, *all_gripper_dof_idx]))
    fields: dict[str, object] = {
        "robot_qpos": ctx.robot.get_dofs_position(dof_idx),
        "object_pos": ctx.obj.get_pos(),
    }
    get_velocity = getattr(ctx.robot, "get_dofs_velocity", None)
    if callable(get_velocity):
        fields["robot_qvel"] = get_velocity(dof_idx)
    get_obj_velocity = getattr(ctx.obj, "get_vel", None)
    if callable(get_obj_velocity):
        fields["object_vel"] = get_obj_velocity()
    for name, value in fields.items():
        tensor = torch.as_tensor(value)
        if not bool(torch.isfinite(tensor).all().item()):
            raise RuntimeError(f"Physical replay produced NaN or Inf in {name} at {phase} tick {tick}")


def _step(
    robot,
    scene,
    arm_idx,
    grip_control_idx,
    q_arm_target,
    grip_drive,
    *,
    buffers: _TensorBuffers,
    grip_targets: np.ndarray | None = None,
    physics_steps: int = 1,
    arm_servo: object | None = None,
    arm_controller: object | None = None,
    arm_feedforward: bool = False,
    sim_dt: float | None = None,
    target_qd: np.ndarray | None = None,
    suction_gripper: VacuumSuctionSimGripper | None = None,
    arm_collision_monitor: object | None = None,
    phase: str = "",
    tick: int = 0,
):
    """Send one control tick and step the scene."""
    if arm_servo is None and q_arm_target is not None:
        assert buffers.arm_numpy is not None
        np.copyto(buffers.arm_numpy[0], np.asarray(q_arm_target, dtype=buffers.arm_numpy.dtype))
        buffers.arm.copy_(buffers.arm_cpu, non_blocking=True)
        robot.control_dofs_position(buffers.arm, arm_idx)
    if grip_control_idx:
        if grip_targets is None:
            buffers.gripper.fill_(float(grip_drive))
        else:
            assert buffers.gripper_numpy is not None
            width = len(grip_control_idx)
            np.copyto(buffers.gripper_numpy[0, :width], np.asarray(grip_targets, dtype=buffers.gripper_numpy.dtype))
            buffers.gripper.copy_(buffers.gripper_cpu, non_blocking=True)
        robot.control_dofs_position(buffers.gripper[:, : len(grip_control_idx)], grip_control_idx)
    step_dt = float(sim_dt) if sim_dt is not None else 0.02
    for _ in range(int(physics_steps)):
        if arm_servo is not None and q_arm_target is not None:
            step_arm_servo(
                robot,
                arm_idx,
                q_arm_target,
                dt_s=step_dt,
                arm_servo=arm_servo,
                target_qd=target_qd,
                arm_controller=arm_controller,
                enable_feedforward=arm_feedforward,
            )
        if suction_gripper is not None:
            suction_gripper.apply(step_dt)
        scene.step()
        if arm_collision_monitor is not None:
            arm_collision_monitor.observe_and_raise(
                scene,
                dt_s=step_dt,
                target_qd_rad_s=target_qd,
                arm_servo=arm_servo,
                arm_feedforward=arm_feedforward,
                phase=phase,
                tick=tick,
            )


def _current_drive(robot, grip_idx) -> float:
    q = robot.get_dofs_position(grip_idx)
    return float(q.reshape(-1)[0].item())


def _latches_contact_during_close(gripper, *, sim_gripper: object | None = None) -> bool:
    """Return true for grippers whose sim close should stop at first bilateral contact."""
    caps = getattr(sim_gripper, "capabilities", None)
    if caps is not None:
        return caps.actuation_kind is GripperActuationKind.PNEUMATIC_BINARY
    return getattr(gripper, "family", "") == "lite6"


def _biased_gripper_hold_drive(actual_drive: float, target_drive: float, gripper, bias_gap_m: float) -> float:
    return biased_hold_drive(
        actual_drive,
        target_drive,
        open_pos=gripper.open_pos,
        close_pos=gripper.close_pos,
        open_gap_m=gripper.open_gap_m,
        closed_gap_m=getattr(gripper, "closed_gap_m", 0.0),
        bias_gap_m=bias_gap_m,
    )


def _finger_span_m(ctx: TrajSceneContext) -> float:
    """Return the dominant horizontal distance between the two finger links."""
    left = ctx.left_finger.get_pos()[0]
    right = ctx.right_finger.get_pos()[0]
    return max(abs(float(left[0] - right[0])), abs(float(left[1] - right[1])))


def _should_weld_grasp(ctx: TrajSceneContext, attach_dist_m: float) -> bool:
    """Debug contact-conditioned weld: allow only real bilateral finger/object contact.

    ``attach_dist_m`` is kept for API compatibility with older callers; default
    sim no longer uses distance-based attachment.
    """
    _ = attach_dist_m
    return _has_bilateral_finger_object_contact(ctx)


def _has_bilateral_finger_object_contact(ctx: TrajSceneContext, *, min_force_n: float = 1e-4) -> bool:
    """Return true when the object is physically contacted by both gripper fingers."""
    return has_bilateral_contact_force(
        getattr(ctx, "left_contact_sensor", None),
        getattr(ctx, "right_contact_sensor", None),
        min_force_n=min_force_n,
    )


def _add_grasp_weld(ctx: TrajSceneContext) -> None:
    solver = getattr(ctx.robot, "_solver", None)
    obj_links = getattr(ctx.obj, "links", None)
    if solver is None or not obj_links:
        return
    solver.add_weld_constraint(ctx.ik_link.idx, obj_links[0].idx)


def _delete_grasp_weld(ctx: TrajSceneContext) -> None:
    solver = getattr(ctx.robot, "_solver", None)
    obj_links = getattr(ctx.obj, "links", None)
    if solver is None or not obj_links:
        return
    solver.delete_weld_constraint(ctx.ik_link.idx, obj_links[0].idx)

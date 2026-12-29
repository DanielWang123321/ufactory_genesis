"""Simulation replay executor for the trajectory pipeline.

Replays a :class:`ufactory.trajectory.segments.Program` in Genesis: each tick
sets absolute joint targets via PD position control (arm), while MoveL segments
solve IK per tick via ``ArmController`` (falling back to Genesis link6 IK when
no ``arm_controller`` is provided) and Gripper segments map the gap (m) to a
drive value.
Reports per-segment duration/profile and final place/home error.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ufactory.control import ERROR_INVALID_MODE, ERROR_NONE, STATE_READY
from ufactory.grippers.lite6 import LITE6_GRIPPER_HOLD_BIAS_GAP_M
from ufactory.robots.capabilities import GripperActuationKind
from ufactory.simulation.gripper_protocol import SuctionCommand
from ufactory.simulation.pneumatic_gripper import (
    Lite6PneumaticSimGripper,
    VacuumSuctionSimGripper,
    biased_hold_drive,
    has_bilateral_contact_force,
)
from ufactory.trajectory.segments import Program, Segment

if TYPE_CHECKING:
    import torch

    from ufactory.trajectory.bio_g2_replay import BioG2SimContext
    from ufactory.trajectory.scene import TrajSceneContext


def __getattr__(name: str) -> Any:
    if name == "gs":
        import genesis as gs_mod

        globals()["gs"] = gs_mod
        return gs_mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _genesis() -> Any:
    existing = globals().get("gs")
    return existing if existing is not None else __getattr__("gs")


logger = logging.getLogger(__name__)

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


def controller_not_ready_error(arm_controller: object | None) -> tuple[int, str] | None:
    """Return ``(error_code, message)`` when ``arm_controller`` is halted or has an active fault."""

    if arm_controller is None:
        return None
    err_code = int(getattr(arm_controller, "error_code", ERROR_NONE))
    ctrl_state = int(getattr(arm_controller, "state", STATE_READY))
    if err_code == ERROR_NONE and ctrl_state == STATE_READY:
        return None
    code = err_code if err_code != ERROR_NONE else ERROR_INVALID_MODE
    if err_code != ERROR_NONE:
        msg = (
            f"controller is not ready (state={ctrl_state}, error_code={err_code}); call clean_error() before replaying"
        )
    else:
        msg = f"controller is not ready (state={ctrl_state}); set state={STATE_READY} before replaying"
    return code, msg


def build_collision_event_payload(
    result: Any,
    arm_controller: object | None,
    arm_collision_monitor: Any | None,
    *,
    phase: str,
    tick: int,
    time_s: float | None = None,
    substep: int | None = None,
) -> dict[str, Any] | None:
    """Serialize ``result`` when it represents a real triggered C31 collision event."""

    if result is None or not bool(getattr(result, "triggered", False)):
        return None
    if arm_collision_monitor is not None:
        return arm_collision_monitor.collision_event_dict(
            result,
            phase=phase,
            tick=tick,
            time_s=time_s,
            substep=substep,
        )
    from ufactory.simulation.collision_monitor import collision_result_to_event_dict

    return collision_result_to_event_dict(
        result,
        rebound_enabled=bool(getattr(arm_controller, "collision_rebound", False)),
        phase=phase,
        tick=tick,
        time_s=time_s,
        substep=substep,
    )


def populate_final_metrics(report: SimReport, ctx: TrajSceneContext) -> None:
    """Measure each final distance independently so a pose failure cannot mask an earlier replay failure."""

    def distance_mm(metric: str, entity: Any, target_base: Sequence[float]) -> float:
        try:
            position = entity.get_pos().detach().reshape(-1, 3)[0].cpu().numpy()
            return float(np.linalg.norm(position - ctx.base_to_world(target_base)) * 1000.0)
        except Exception as exc:
            if report.completed:
                raise
            logger.warning("Failed to sample %s after replay failure: %s", metric, exc)
            return math.nan  # save_sim_report serializes unavailable metrics as JSON null.

    report.place_error_mm = distance_mm("place_error_mm", ctx.obj, ctx.place_pos_base)
    report.home_drift_mm = distance_mm("home_drift_mm", ctx.ik_link, ctx.home_pos_base)


def _populate_phase_snapshot(status: PhaseStatus, seg: Segment | None, ctx: Any) -> None:
    """Sample object/TCP coordinates and optional MoveL tracking error for ``status``."""

    ik_link = getattr(ctx, "ik_link", None)
    obj = getattr(ctx, "obj", None)
    if seg is not None and seg.kind == "movel" and seg.pose_end is not None and ik_link is not None:
        target_world = np.asarray(ctx.base_to_world(seg.pose_end), dtype=np.float64)
        link6_w = ik_link.get_pos()[0]
        final_world = np.array([link6_w[i].item() for i in range(3)])
        status.cpu_gpu_syncs += 3
        status.eside_arm_mm = float(np.linalg.norm(final_world - target_world) * 1000.0)
    if obj is not None:
        op = obj.get_pos()[0]
        status.obj_pos_mm = (
            float(op[0].item()) * 1000.0,
            float(op[1].item()) * 1000.0,
            float(op[2].item()) * 1000.0,
        )
        status.cpu_gpu_syncs += 3
    if ik_link is not None:
        lp = ik_link.get_pos()[0]
        status.link6_mm = (
            float(lp[0].item()) * 1000.0,
            float(lp[1].item()) * 1000.0,
            float(lp[2].item()) * 1000.0,
        )
        status.cpu_gpu_syncs += 3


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

    MoveJ segments stream arm joint targets directly; MoveL segments solve IK
    per tick via ``ArmController`` in base coordinates (falling back to
    base->world Genesis link6 IK only when no ``arm_controller`` is provided).
    Gripper segments stream the drive value.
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
    import torch

    from ufactory.simulation import (
        CollisionMonitorError,
        reset_arm_servo,
        step_single_arm_firmware_subticks,
    )
    from ufactory.simulation.collision_monitor import build_halted_collision_result, hold_arm_stopped
    from ufactory.trajectory.mirror_executor import resolve_tick_arm_q, resolve_tick_grip_drive
    from ufactory.trajectory.scene import drive_for_gap_m

    gs = _genesis()
    robot = ctx.robot
    scene = ctx.scene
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

    arm_servo = getattr(ctx, "arm_servo", None)
    arm_controller = getattr(ctx, "arm_controller", None)
    arm_feedforward = bool(getattr(ctx, "arm_feedforward", False))
    arm_collision_monitor = getattr(ctx, "arm_collision_monitor", None)

    blocked = controller_not_ready_error(arm_controller)
    if blocked is not None:
        blocked_code, blocked_msg = blocked
        hold_arm_stopped(
            robot,
            arm_idx,
            arm_servo=arm_servo,
            arm_controller=arm_controller,
            arm_collision_monitor=arm_collision_monitor,
        )
        report = SimReport(
            total_duration=0.0,
            total_ticks=0,
            metric_settle_ticks=0,
            completed=False,
            error_code=blocked_code,
            failure_reason=blocked_msg,
            timing_passed=False,
            transport_passed=False,
        )
        if arm_controller is not None and bool(getattr(arm_controller, "has_latched_collision", False)):
            latched_res = build_halted_collision_result(arm_controller, arm_collision_monitor)
            report.collision_event = build_collision_event_payload(
                latched_res,
                arm_controller,
                arm_collision_monitor,
                phase="pre-replay",
                tick=0,
            )
        populate_final_metrics(report, ctx)
        if csv_path is not None or sim_report_path is not None:
            from ufactory.trajectory.g2_replay import save_sim_report

            save_sim_report(report, csv_path, sim_report_path)
        return report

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

    def _pd_arm_step(q_sub: np.ndarray, _qd_sub: np.ndarray | None, _dt_s: float) -> None:
        assert buffers.arm_numpy is not None
        np.copyto(buffers.arm_numpy[0], np.asarray(q_sub, dtype=buffers.arm_numpy.dtype))
        buffers.arm.copy_(buffers.arm_cpu, non_blocking=True)
        robot.control_dofs_position(buffers.arm, arm_idx)

    def _write_legacy_gripper_targets(active_idx: list[int], drive: float, targets: np.ndarray | None) -> None:
        if pneumatic_gripper is not None or suction_gripper is not None or not active_idx:
            return
        if targets is None:
            buffers.gripper.fill_(float(drive))
        else:
            assert buffers.gripper_numpy is not None
            width = len(active_idx)
            np.copyto(buffers.gripper_numpy[0, :width], np.asarray(targets, dtype=buffers.gripper_numpy.dtype))
            buffers.gripper.copy_(buffers.gripper_cpu, non_blocking=True)
        robot.control_dofs_position(buffers.gripper[:, : len(active_idx)], active_idx)

    autonomous_actuator_step = (
        pneumatic_gripper.apply
        if pneumatic_gripper is not None
        else (suction_gripper.apply if suction_gripper is not None else None)
    )

    current_status: PhaseStatus | None = None
    current_seg: Segment | None = None
    current_completed_ticks = 0
    phase_phys_steps = 0
    settle_phys_steps = 0
    settle_duration_s = 0.0
    pre_rebound_snapshot: tuple[tuple[float, float, float], tuple[float, float, float], float, int] | None = None
    trigger_snapshot_attempted = False

    def _capture_trigger_snapshot(_res: Any, _sub_idx: int, _steps: int, _last_out: Any) -> None:
        nonlocal pre_rebound_snapshot, trigger_snapshot_attempted
        if current_status is None:
            return
        trigger_snapshot_attempted = True
        tmp = PhaseStatus(
            label=current_status.label,
            seg_index=current_status.seg_index,
            ticks=current_status.ticks,
            duration=current_status.duration,
            v_max=current_status.v_max,
            a_max=current_status.a_max,
        )
        try:
            _populate_phase_snapshot(tmp, current_seg, ctx)
        except Exception as exc:
            logger.warning("sim_executor failed to capture pre-rebound phase snapshot: %s", exc, exc_info=True)
            return
        pre_rebound_snapshot = (tmp.obj_pos_mm, tmp.link6_mm, tmp.eside_arm_mm, tmp.cpu_gpu_syncs)

    def _raise_if_halted(phase_label: str, tick_idx: int, *, completed_substeps: int | None) -> None:
        if controller_not_ready_error(arm_controller) is None:
            return
        hold_arm_stopped(
            robot,
            arm_idx,
            arm_servo=arm_servo,
            arm_controller=arm_controller,
            arm_collision_monitor=arm_collision_monitor,
        )
        halted_res = build_halted_collision_result(arm_controller, arm_collision_monitor)
        raise CollisionMonitorError(
            halted_res,
            phase=phase_label,
            tick=tick_idx,
            substep=completed_substeps,
            substeps_per_tick=1,
            substep_dt_s=sim_dt,
        )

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
            current_seg = seg
            current_completed_ticks = 0
            phase_phys_steps = 0
            pre_rebound_snapshot = None
            trigger_snapshot_attempted = False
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
                if (
                    pneumatic_gripper is None
                    and suction_gripper is None
                    and is_opening
                    and all_opening_grip_control_idx
                ):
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
                pneumatic_latch = (
                    (lambda _dt_s: pneumatic_gripper.observe_and_latch_contact())
                    if (pneumatic_gripper is not None and is_closing)
                    else None
                )
                for t in range(n):
                    _raise_if_halted(status.label, t, completed_substeps=0)
                    planned_grip_drive = resolve_tick_grip_drive(samples, t, gripper)
                    grip_targets: np.ndarray | None = None
                    if pneumatic_gripper is None and suction_gripper is None:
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
                                    opening_start_targets[idx]
                                    + alpha * (final_target_drive - opening_start_targets[idx])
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
                        _write_legacy_gripper_targets(segment_grip_control_idx, current_grip_drive, grip_targets)
                    n_phys, sim_time_acc = physics_steps_for_tick(sim_rate_hz, rate, sim_time_acc)
                    step_single_arm_firmware_subticks(
                        scene,
                        robot,
                        arm_idx,
                        q_prev=last_q_arm,
                        q_target=last_q_arm,
                        target_qd=zero_arm_qd,
                        n_phys=n_phys,
                        sim_dt=sim_dt,
                        arm_servo=arm_servo,
                        arm_controller=arm_controller,
                        arm_feedforward=arm_feedforward,
                        arm_step=_pd_arm_step if arm_servo is None else None,
                        actuator_step=autonomous_actuator_step,
                        post_step=pneumatic_latch,
                        arm_collision_monitor=arm_collision_monitor,
                        phase=status.label,
                        tick=t,
                        on_collision_trigger=_capture_trigger_snapshot,
                    )
                    phase_phys_steps += max(1, int(n_phys))
                    assert_finite_replay_state(ctx, phase=status.label, tick=t)
                    current_completed_ticks = t + 1
                    if on_tick is not None:
                        on_tick(seg, t)
                    _raise_if_halted(status.label, t, completed_substeps=None)
                    if (
                        pneumatic_gripper is None
                        and suction_gripper is None
                        and is_closing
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
                    if pneumatic_gripper is not None:
                        if not pneumatic_gripper.contact_latched:
                            pneumatic_gripper.latch_current_hold()
                        current_grip_drive = pneumatic_gripper.current_target_drive
                    elif suction_gripper is None and grip_idx:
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
                    _raise_if_halted(status.label, t, completed_substeps=0)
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
                    tick_q_prev = q_arm if prev_q_arm is None else prev_q_arm
                    target_qd = (
                        zero_arm_qd
                        if prev_q_arm is None
                        else np.clip((q_arm - prev_q_arm) / ctrl_dt, -math.pi, math.pi)
                    )
                    prev_q_arm = q_arm.copy()
                    _write_legacy_gripper_targets(grip_control_idx, current_grip_drive, None)
                    n_phys, sim_time_acc = physics_steps_for_tick(sim_rate_hz, rate, sim_time_acc)
                    step_single_arm_firmware_subticks(
                        scene,
                        robot,
                        arm_idx,
                        q_prev=tick_q_prev,
                        q_target=q_arm,
                        target_qd=target_qd,
                        n_phys=n_phys,
                        sim_dt=sim_dt,
                        arm_servo=arm_servo,
                        arm_controller=arm_controller,
                        arm_feedforward=arm_feedforward,
                        arm_step=_pd_arm_step if arm_servo is None else None,
                        actuator_step=autonomous_actuator_step,
                        arm_collision_monitor=arm_collision_monitor,
                        phase=status.label,
                        tick=t,
                        on_collision_trigger=_capture_trigger_snapshot,
                    )
                    phase_phys_steps += max(1, int(n_phys))
                    assert_finite_replay_state(ctx, phase=status.label, tick=t)
                    current_completed_ticks = t + 1
                    if on_tick is not None:
                        on_tick(seg, t)
                    _raise_if_halted(status.label, t, completed_substeps=None)

            # End-side error vs the segment target and link/object snapshots.
            status.duration = round(phase_phys_steps * sim_dt, 12)
            _populate_phase_snapshot(status, seg, ctx)
            if on_phase is not None:
                on_phase(status, seg)
            report.phases.append(status)
            current_status = None
            current_seg = None
            _raise_if_halted(status.label, max(0, n - 1), completed_substeps=0)

        # Observe after the final already-issued target has had a brief chance to
        # settle.  Bare steps retain Genesis' latched arm/gripper control targets.
        pre_rebound_snapshot = None
        trigger_snapshot_attempted = False
        planned_settle_ticks = int(np.ceil(float(final_metric_settle_s) * rate))
        for settle_tick in range(planned_settle_ticks):
            _raise_if_halted("final-settle", settle_tick, completed_substeps=0)
            n_phys, sim_time_acc = physics_steps_for_tick(sim_rate_hz, rate, sim_time_acc)
            step_single_arm_firmware_subticks(
                scene,
                robot,
                arm_idx,
                q_prev=last_q_arm,
                q_target=last_q_arm,
                target_qd=zero_arm_qd,
                n_phys=n_phys,
                sim_dt=sim_dt,
                arm_servo=arm_servo,
                arm_controller=arm_controller,
                arm_feedforward=arm_feedforward,
                arm_step=_pd_arm_step if (arm_servo is None and last_q_arm is not None) else None,
                actuator_step=autonomous_actuator_step,
                arm_collision_monitor=arm_collision_monitor,
                phase="final-settle",
                tick=settle_tick,
                on_collision_trigger=_capture_trigger_snapshot,
            )
            assert_finite_replay_state(ctx, phase="final-settle", tick=settle_tick)
            report.metric_settle_ticks += 1
            settle_phys_steps += max(1, int(n_phys))
            settle_duration_s = round(settle_phys_steps * sim_dt, 12)
    except CollisionMonitorError as exc:
        if current_status is not None and current_status not in report.phases:
            if exc.substep is None:
                current_status.ticks = current_completed_ticks
                current_status.duration = round(phase_phys_steps * sim_dt, 12)
            elif exc.substep == 0:
                current_status.ticks = exc.tick
                current_status.duration = round(phase_phys_steps * sim_dt, 12)
            else:
                sub_dt = sim_dt if exc.substep_dt_s is None else float(exc.substep_dt_s)
                current_status.ticks = exc.tick + 1
                current_status.duration = round(phase_phys_steps * sim_dt + int(exc.substep) * sub_dt, 12)
            if current_status.ticks > 0:
                if pre_rebound_snapshot is not None:
                    obj_mm, link6_mm, eside_mm, syncs = pre_rebound_snapshot
                    current_status.obj_pos_mm = obj_mm
                    current_status.link6_mm = link6_mm
                    current_status.eside_arm_mm = eside_mm
                    current_status.cpu_gpu_syncs += syncs
                elif not trigger_snapshot_attempted:
                    try:
                        _populate_phase_snapshot(current_status, current_seg, ctx)
                    except Exception as snap_exc:
                        logger.warning("sim_executor fallback phase snapshot sampling failed: %s", snap_exc)
                report.phases.append(current_status)
            report.metric_settle_ticks = 0
            settle_duration_s = 0.0
        elif exc.phase == "final-settle":
            if exc.substep is None:
                settle_duration_s = round(settle_phys_steps * sim_dt, 12)
            elif exc.substep == 0:
                report.metric_settle_ticks = exc.tick
                settle_duration_s = round(settle_phys_steps * sim_dt, 12)
            else:
                sub_dt = sim_dt if exc.substep_dt_s is None else float(exc.substep_dt_s)
                report.metric_settle_ticks = exc.tick + 1
                settle_duration_s = round(settle_phys_steps * sim_dt + int(exc.substep) * sub_dt, 12)
        report.total_ticks = sum(phase.ticks for phase in report.phases) + report.metric_settle_ticks
        report.total_duration = round(sum(phase.duration for phase in report.phases) + settle_duration_s, 12)
        report.completed = False
        report.timing_passed = False
        report.transport_passed = False
        report.error_code = int(exc.error_code)
        report.failure_reason = str(exc.result.message)
        report.collision_event = build_collision_event_payload(
            exc.result,
            arm_controller,
            arm_collision_monitor,
            phase=exc.phase,
            tick=exc.tick,
            time_s=report.total_duration,
            substep=exc.substep,
        )

    populate_final_metrics(report, ctx)
    if pneumatic_gripper is not None:
        pneumatic_gripper.release_passive_dofs()
    elif opening_only_grip_idx:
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
    import torch

    for name, value in fields.items():
        tensor = torch.as_tensor(value)
        if not bool(torch.isfinite(tensor).all().item()):
            raise RuntimeError(f"Physical replay produced NaN or Inf in {name} at {phase} tick {tick}")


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

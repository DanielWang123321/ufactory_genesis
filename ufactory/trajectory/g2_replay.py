"""State-confirmed trajectory replay for the calibrated G2 drive."""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ufactory.config.models import G2_PHYSICS_PROFILE, G2SimulationConfig, RobotiqSimulationConfig
from ufactory.simulation.firmware_stepper import step_single_arm_firmware_subticks
from ufactory.simulation.g2_adapter import G2GenesisController
from ufactory.simulation.g2_model import g2_physics_summary
from ufactory.simulation.gripper_protocol import GripperSetpointCommand
from ufactory.simulation.robotiq_adapter import RobotiqGenesisController
from ufactory.simulation.robotiq_model import robotiq_physics_summary
from ufactory.trajectory.g2_confirmation import (
    G2Telemetry,
    GripForceGate,
    ReleaseGate,
    grip_timeout_s,
    release_timeout_s,
    robotiq_grip_timeout_s,
    robotiq_release_timeout_s,
)

logger = logging.getLogger(__name__)


def save_sim_report(report, csv_path=None, sim_report_path=None, *, failure_subdir: str = "g2") -> None:
    if not report.completed and (csv_path is None or sim_report_path is None):
        from datetime import datetime

        from ufactory.robots.asset_root import default_user_cache_root

        stem = (
            default_user_cache_root()
            / "reports"
            / failure_subdir
            / "failures"
            / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        csv_path = csv_path or stem.with_suffix(".csv")
        sim_report_path = sim_report_path or stem.with_suffix(".json")
    report.record_paths = {
        "csv": None if csv_path is None else str(csv_path),
        "sim_report": None if sim_report_path is None else str(sim_report_path),
    }
    if csv_path is not None:
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as stream:
            fields = list(report.records[0]) if report.records else ["time_s", "phase"]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(report.records)
    if sim_report_path is not None:
        path = Path(sim_report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(report)
        payload.pop("records")
        payload["csv"] = None if csv_path is None else str(csv_path)

        def finite(value):
            if isinstance(value, float) and not math.isfinite(value):
                return None
            if isinstance(value, dict):
                return {key: finite(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [finite(item) for item in value]
            return value

        path.write_text(
            json.dumps(finite(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )


def _scalar(value) -> float:
    return float(value.detach().reshape(-1)[0].item())


def _record(ctx, adapter, output, phase: str, time_s: float, previous_gap: float, q_arm, dt: float) -> dict:
    from genesis.utils.geom import transform_by_quat

    c, model = adapter.controller, adapter.model
    lookup = c.force_lookup()
    position_mm = _scalar(c.position_mm)
    gap = adapter.gap_mm()
    q = _scalar(ctx.robot.get_dofs_position(ctx.gripper_dof_idx))
    torque = _scalar(ctx.robot.get_dofs_control_force(ctx.gripper_dof_idx))
    left_sensor = getattr(ctx, "left_contact_sensor", None)
    right_sensor = getattr(ctx, "right_contact_sensor", None)
    if left_sensor is None or right_sensor is None:
        raise RuntimeError("g2_replay requires left_contact_sensor and right_contact_sensor on TrajSceneContext")
    left = _scalar(left_sensor.read()[..., 1].abs())
    right = _scalar(right_sensor.read()[..., 1].abs())
    raw_counts = int(adapter.sdk_position_counts(position_mm))
    requested_rpm = getattr(c, "requested_speed_rpm", None)
    motor_rpm = 0 if requested_rpm is None else int(_scalar(requested_rpm))
    cal_rpm = float(getattr(lookup, "calibration_rpm", 0.0))
    outside_cal = bool(lookup.outside_calibration)
    open_gap_mm = float(adapter.open_gap_mm)
    static_force = model.static_force_n(lookup, max(0.0, min(open_gap_mm, gap)))
    row = {
        "time_s": time_s,
        "phase": phase,
        "position_mm": position_mm,
        "position_raw_counts": raw_counts,
        "speed_percent": _scalar(c.speed_percent),
        "force_percent": _scalar(c.force_percent),
        "speed_command_mm_s": _scalar(c.requested_speed_mm_s),
        "motor_speed_command_rpm": motor_rpm,
        "calibration_speed_rpm": cal_rpm,
        "outside_calibration": outside_cal,
        "curve_force_n": lookup.force_n,
        "expected_static_force_n": static_force,
        "reference_gap_mm": _scalar(output.reference_gap_mm),
        "gap_mm": gap,
        "gap_velocity_mm_s": (gap - previous_gap) / dt,
        "drive_rad": q,
        "drive_velocity_rad_s": _scalar(ctx.robot.get_dofs_velocity(ctx.gripper_dof_idx)),
        "drive_torque_nm": torque,
        "torque_limit_nm": _scalar(output.torque_limit_nm),
        "integral_torque_nm": _scalar(output.integral_torque_nm),
        "motor_torque_estimate_nm": model.motor_torque_estimate_nm(torque),
        "left_normal_n": left,
        "right_normal_n": right,
        "sensor_force_n": (left + right) / 2,
    }
    # Enforce the shared record schema before the arm-specific keys are added.
    row = asdict(G2Telemetry(**row))
    position, tool = ctx.obj.get_pos(), ctx.ik_link.get_pos()
    inverse = ctx.ik_link.get_quat().clone()
    inverse[..., 1:] *= -1
    relative = transform_by_quat(position - tool, inverse).detach().cpu().numpy().reshape(3)
    a, b = adapter.pad_centers()
    center = (a + b) / 2
    lq, rq = ctx.left_finger.get_quat(), ctx.right_finger.get_quat()
    sign = ((lq * rq).sum(dim=-1, keepdim=True) >= 0).to(lq.dtype) * 2 - 1
    quat = lq + sign * rq
    quat = quat / quat.norm(dim=-1, keepdim=True)
    quat[..., 1:] *= -1
    pad_relative = transform_by_quat(position - center, quat).detach().cpu().numpy().reshape(3)
    pad_in_tool = transform_by_quat(center - tool, inverse).detach().cpu().numpy().reshape(3)
    object_base = ctx.world_to_base(position.detach().cpu().numpy().reshape(3))
    tool_base = ctx.world_to_base(tool.detach().cpu().numpy().reshape(3))
    for name, values in (
        ("object_base", object_base),
        ("tool_base", tool_base),
        ("object_in_tool", relative),
        ("object_in_pad", pad_relative),
        ("pad_in_tool", pad_in_tool),
    ):
        row.update({f"{name}_{axis}_mm": float(values[i] * 1000) for i, axis in enumerate("xyz")})
    row["object_z_mm"] = _scalar(position[..., 2]) * 1000
    row["object_speed_mm_s"] = _scalar(ctx.obj.get_vel().norm(dim=-1)) * 1000
    row["home_error_mm"] = float(np.linalg.norm(np.asarray(tool_base) - ctx.home_pos_base) * 1000)
    actual = ctx.robot.get_dofs_position(ctx.arm_dof_idx).detach().cpu().numpy().reshape(-1)
    for i, (target, measured) in enumerate(zip(q_arm, actual, strict=True), start=1):
        row[f"arm_target_q{i}_rad"], row[f"arm_q{i}_rad"] = float(target), float(measured)
    return row


def _replay_calibrated(
    program,
    ctx,
    *,
    adapter,
    settings,
    open_mm: float,
    physics_profile: str,
    physics_summary: dict,
    grip_deadline_fn,
    release_deadline_fn,
    failure_subdir: str = "g2",
    final_metric_settle_s: float = 0.04,
    on_phase=None,
    on_tick=None,
    csv_path=None,
    sim_report_path=None,
):
    from ufactory.simulation import CollisionMonitorError, reset_arm_servo
    from ufactory.simulation.collision_monitor import build_halted_collision_result, hold_arm_stopped
    from ufactory.trajectory.g2_confirmation import summarize
    from ufactory.trajectory.mirror_executor import resolve_tick_arm_q
    from ufactory.trajectory.sim_executor import (
        PhaseStatus,
        SimReport,
        assert_finite_replay_state,
        build_collision_event_payload,
        controller_not_ready_error,
        physics_steps_for_tick,
        resolve_sim_rate_hz,
    )

    if not math.isfinite(final_metric_settle_s) or final_metric_settle_s < 0:
        raise ValueError("final_metric_settle_s must be finite and non-negative")
    rate, dt = float(program.rate), 1 / float(program.rate)
    sim_rate_hz = resolve_sim_rate_hz(ctx, rate)
    sim_dt = 1.0 / sim_rate_hz
    arm_servo = getattr(ctx, "arm_servo", None)
    arm_controller = getattr(ctx, "arm_controller", None)
    arm_feedforward = bool(getattr(ctx, "arm_feedforward", False))
    arm_collision_monitor = getattr(ctx, "arm_collision_monitor", None)

    blocked = controller_not_ready_error(arm_controller)
    if blocked is not None:
        blocked_code, blocked_msg = blocked
        hold_arm_stopped(
            ctx.robot,
            ctx.arm_dof_idx,
            arm_servo=arm_servo,
            arm_controller=arm_controller,
            arm_collision_monitor=arm_collision_monitor,
        )
        report = SimReport(
            physics_profile=physics_profile,
            physics_parameters=dict(physics_summary),
            total_ticks=0,
            total_duration=0.0,
            metric_settle_ticks=0,
            completed=False,
            error_code=blocked_code,
            failure_reason=blocked_msg,
            timing_passed=False,
            transport_passed=False,
        )
        report.physics_parameters["command"] = asdict(settings)
        report.physics_parameters.update(getattr(ctx, "simulation_parameters", {}))
        report.physics_parameters["rate_hz"] = program.rate
        report.physics_parameters["sim_rate_hz"] = sim_rate_hz
        if arm_controller is not None and bool(getattr(arm_controller, "has_latched_collision", False)):
            latched_res = build_halted_collision_result(arm_controller, arm_collision_monitor)
            report.collision_event = build_collision_event_payload(
                latched_res,
                arm_controller,
                arm_collision_monitor,
                phase="pre-replay",
                tick=0,
            )
        report.place_error_mm = float(
            np.linalg.norm(ctx.obj.get_pos().detach().cpu().numpy().reshape(3) - ctx.base_to_world(ctx.place_pos_base))
            * 1000
        )
        report.home_drift_mm = float(
            np.linalg.norm(
                ctx.ik_link.get_pos().detach().cpu().numpy().reshape(3) - ctx.base_to_world(ctx.home_pos_base)
            )
            * 1000
        )
        save_sim_report(report, csv_path, sim_report_path, failure_subdir=failure_subdir)
        return report

    adapter.reset(max(0.0, min(open_mm, adapter.gap_mm())))
    if hasattr(adapter, "send_command"):
        adapter.send_command(
            GripperSetpointCommand(
                gap_mm=open_mm,
                speed_percent=settings.speed_percent,
                force_percent=settings.force_percent,
            )
        )
    else:
        adapter.command(open_mm, settings.speed_percent, settings.force_percent)
    report = SimReport(physics_profile=physics_profile, physics_parameters=physics_summary)
    report.physics_parameters["command"] = asdict(settings)
    report.physics_parameters.update(getattr(ctx, "simulation_parameters", {}))
    report.physics_parameters["rate_hz"] = program.rate
    report.physics_parameters["sim_rate_hz"] = sim_rate_hz
    sim_time_acc = 0.0
    elapsed_sim_s = 0.0
    settle_duration_s = 0.0
    total_phys_steps = 0
    phase_phys_steps = 0
    settle_phys_steps = 0
    q_arm = ctx.home_qpos[ctx.arm_dof_idx].astype(np.float64).copy()
    prev_q_arm = q_arm.copy()
    last_tick_q_prev = q_arm.copy()
    if arm_collision_monitor is not None:
        arm_collision_monitor.reset()
    if arm_servo is not None:
        reset_arm_servo(arm_servo, q_arm, arm_controller=arm_controller)
    previous_gap = adapter.gap_mm()
    pending_confirmation = None

    def _pd_arm_fallback(q_sub: np.ndarray, _qd_sub: np.ndarray | None, _dt_s: float) -> None:
        actual_q = ctx.robot.get_dofs_position(ctx.arm_dof_idx)
        ctx.robot.control_dofs_position(actual_q.new_tensor(q_sub).reshape(actual_q.shape), ctx.arm_dof_idx)

    def _sample_phase_snapshot(segment) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
        obj_pos_mm = tuple(float(v) * 1000 for v in ctx.obj.get_pos().detach().cpu().numpy().reshape(3))
        link6_mm = tuple(float(v) * 1000 for v in ctx.ik_link.get_pos().detach().cpu().numpy().reshape(3))
        eside_arm_mm = 0.0
        if segment is not None and segment.kind == "movel" and segment.pose_end is not None:
            eside_arm_mm = float(
                np.linalg.norm(np.asarray(link6_mm) - np.asarray(ctx.base_to_world(segment.pose_end)) * 1000)
            )
        return obj_pos_mm, link6_mm, eside_arm_mm

    def _populate_phase_snapshot(status: PhaseStatus, segment) -> None:
        status.obj_pos_mm, status.link6_mm, status.eside_arm_mm = _sample_phase_snapshot(segment)

    def _raise_if_halted(phase_label: str, tick_index: int, *, completed_substeps: int | None) -> None:
        if controller_not_ready_error(arm_controller) is None:
            return
        hold_arm_stopped(
            ctx.robot,
            ctx.arm_dof_idx,
            arm_servo=arm_servo,
            arm_controller=arm_controller,
            arm_collision_monitor=arm_collision_monitor,
        )
        halted_res = build_halted_collision_result(arm_controller, arm_collision_monitor)
        raise CollisionMonitorError(
            halted_res,
            phase=phase_label,
            tick=tick_index,
            substep=completed_substeps,
            substeps_per_tick=1,
            substep_dt_s=sim_dt,
        )

    current_status: PhaseStatus | None = None
    current_segment = None
    pre_rebound_trigger_row: dict | None = None
    pre_rebound_snapshot: tuple[tuple[float, float, float], tuple[float, float, float], float] | None = None
    trigger_row_attempted = False
    trigger_snapshot_attempted = False

    def tick(segment, tick_index):
        nonlocal previous_gap, pending_confirmation, prev_q_arm, sim_time_acc, elapsed_sim_s, last_tick_q_prev
        nonlocal total_phys_steps, phase_phys_steps, settle_phys_steps, settle_duration_s
        nonlocal pre_rebound_trigger_row, pre_rebound_snapshot, trigger_row_attempted, trigger_snapshot_attempted
        phase_label = segment.label or segment.kind
        _raise_if_halted(phase_label, tick_index, completed_substeps=0)
        tick_q_prev = prev_q_arm.copy()
        last_tick_q_prev = tick_q_prev
        target_qd = np.clip((q_arm - tick_q_prev) / dt, -math.pi, math.pi)
        prev_q_arm = q_arm.copy()
        pre_rebound_trigger_row = None
        trigger_row_attempted = False
        trigger_snapshot_attempted = False
        n_phys, sim_time_acc = physics_steps_for_tick(sim_rate_hz, rate, sim_time_acc)

        def _on_trigger(_res, sub_idx: int, steps: int, last_out) -> None:
            nonlocal pre_rebound_trigger_row, pre_rebound_snapshot
            nonlocal trigger_row_attempted, trigger_snapshot_attempted
            partial_s = int(sub_idx) * sim_dt
            trigger_time_s = round((total_phys_steps + int(sub_idx)) * sim_dt, 12)
            q_cmd_record = (
                tick_q_prev + (float(sub_idx) / float(steps)) * (q_arm - tick_q_prev) if steps and steps > 1 else q_arm
            )
            if last_out is not None:
                trigger_row_attempted = True
                try:
                    pre_rebound_trigger_row = _record(
                        ctx,
                        adapter,
                        last_out,
                        phase_label,
                        trigger_time_s,
                        previous_gap,
                        q_cmd_record,
                        partial_s,
                    )
                except Exception as exc:
                    logger.warning(
                        "g2_replay failed to sample pre-rebound trigger telemetry row (phase=%s tick=%d): %s",
                        phase_label,
                        tick_index,
                        exc,
                        exc_info=True,
                    )
            if current_status is not None:
                trigger_snapshot_attempted = True
                try:
                    pre_rebound_snapshot = _sample_phase_snapshot(segment)
                except Exception as exc:
                    logger.warning(
                        "g2_replay failed to sample pre-rebound phase snapshot (phase=%s tick=%d): %s",
                        phase_label,
                        tick_index,
                        exc,
                        exc_info=True,
                    )

        output = step_single_arm_firmware_subticks(
            ctx.scene,
            ctx.robot,
            ctx.arm_dof_idx,
            q_prev=tick_q_prev,
            q_target=q_arm,
            target_qd=target_qd,
            n_phys=n_phys,
            sim_dt=sim_dt,
            arm_servo=arm_servo,
            arm_controller=arm_controller,
            arm_feedforward=arm_feedforward,
            arm_step=_pd_arm_fallback if arm_servo is None else None,
            actuator_step=adapter.apply,
            arm_collision_monitor=arm_collision_monitor,
            phase=phase_label,
            tick=tick_index,
            on_collision_trigger=_on_trigger,
        )
        assert_finite_replay_state(ctx, phase=segment.label, tick=tick_index)
        actual_steps = max(1, int(n_phys))
        total_phys_steps += actual_steps
        if phase_label == "final-settle":
            settle_phys_steps += actual_steps
            settle_duration_s = round(settle_phys_steps * sim_dt, 12)
        else:
            phase_phys_steps += actual_steps
        tick_phys_dt = actual_steps * sim_dt
        elapsed_sim_s = round(total_phys_steps * sim_dt, 12)
        row = _record(
            ctx,
            adapter,
            output,
            phase_label,
            elapsed_sim_s,
            previous_gap,
            q_arm,
            tick_phys_dt,
        )
        previous_gap = row["gap_mm"]
        report.records.append(row)
        if pending_confirmation is not None:
            confirmation = report.confirmations[pending_confirmation]
            confirmation["next_phase"] = row["phase"]
            confirmation["next_action_time_s"] = row["time_s"]
            confirmation["next_action_delay_s"] = round(row["time_s"] - confirmation["confirmed_time_s"], 12)
            pending_confirmation = None
        if on_tick is not None:
            on_tick(segment, tick_index)
        return row

    try:
        for si, segment in enumerate(program.segments):
            samples, count = segment.samples(rate)
            if count == 0:
                continue
            status = PhaseStatus(segment.label or segment.kind, si, 0, 0, segment.v_max, segment.a_max)
            current_status = status
            current_segment = segment
            phase_phys_steps = 0
            pre_rebound_snapshot = None
            trigger_snapshot_attempted = False
            gate = None
            if segment.kind == "gripper" and segment.label in {"grip", "release"}:
                reference = _scalar(adapter.controller.reference_gap_mm)
                if segment.label == "grip":
                    deadline = grip_deadline_fn(reference, settings.position_mm, settings.speed_percent)
                    gate = GripForceGate(rate, sim_rate_hz=sim_rate_hz)
                    target = settings.position_mm
                else:
                    deadline = release_deadline_fn(reference, settings.speed_percent)
                    gate = ReleaseGate(rate, sim_rate_hz=sim_rate_hz, open_position_mm=open_mm)
                    target = open_mm
                # The approved duration is the maximum reference stroke deadline.
                # Reversal can only reduce the remaining reference travel.
                count = int(math.ceil(min(deadline, segment.duration) * rate - 1e-9))
                if hasattr(adapter, "send_command"):
                    adapter.send_command(
                        GripperSetpointCommand(
                            gap_mm=target,
                            speed_percent=settings.speed_percent,
                            force_percent=settings.force_percent,
                        )
                    )
                else:
                    adapter.command(target, settings.speed_percent, settings.force_percent)
            for t in range(count):
                _raise_if_halted(segment.label or segment.kind, t, completed_substeps=0)
                if segment.kind != "gripper":
                    started = time.perf_counter_ns()
                    try:
                        q_arm = resolve_tick_arm_q(ctx, segment, samples, t, init_qpos=q_arm, dt_s=dt)
                    except Exception:
                        status.ik_failures += 1
                        raise
                    finally:
                        if segment.kind == "movel":
                            status.ik_duration_ms += (time.perf_counter_ns() - started) / 1e6
                row = tick(segment, t)
                status.ticks += 1
                _raise_if_halted(segment.label or segment.kind, t, completed_substeps=None)
                if gate is not None and gate.observe(row):
                    report.confirmations[segment.label] = {
                        "confirmed_time_s": row["time_s"],
                        "deadline_s": count / rate,
                        "samples": [
                            {
                                key: item[key]
                                for key in (
                                    "time_s",
                                    "gap_mm",
                                    "expected_static_force_n",
                                    "left_normal_n",
                                    "right_normal_n",
                                )
                            }
                            for item in report.records[-2:]
                        ],
                    }
                    pending_confirmation = segment.label
                    break
            status.duration = round(phase_phys_steps * sim_dt, 12)
            _populate_phase_snapshot(status, segment)
            report.phases.append(status)
            current_status = None
            current_segment = None
            pre_rebound_snapshot = None
            if on_phase is not None:
                on_phase(status, segment)
            _raise_if_halted(segment.label or segment.kind, max(0, status.ticks - 1), completed_substeps=0)
            if gate is not None and gate.confirmed_time_s is None:
                report.completed = False
                report.timeout_phase = segment.label
                report.failure_reason = f"{segment.label} confirmation timeout after {status.duration:.2f} s"
                break
        if report.completed:
            from ufactory.trajectory.segments import Segment

            pre_rebound_snapshot = None
            trigger_snapshot_attempted = False
            settle_phys_steps = 0
            settle = Segment("gripper", final_metric_settle_s, 0, 0, label="final-settle")
            for t in range(int(math.ceil(final_metric_settle_s * rate))):
                tick(settle, t)
                report.metric_settle_ticks += 1
                _raise_if_halted("final-settle", t, completed_substeps=None)
    except CollisionMonitorError as exc:
        substep = exc.substep
        if substep is not None and substep > 0:
            sub_dt = sim_dt if exc.substep_dt_s is None else float(exc.substep_dt_s)
            partial_s = int(substep) * sub_dt
            trigger_time_s = round(total_phys_steps * sim_dt + partial_s, 12)
            if pre_rebound_trigger_row is not None:
                previous_gap = pre_rebound_trigger_row["gap_mm"]
                report.records.append(pre_rebound_trigger_row)
            elif not trigger_row_attempted and exc.last_actuator_output is not None:
                if exc.substeps_per_tick and exc.substeps_per_tick > 1:
                    q_cmd_record = last_tick_q_prev + (float(substep) / float(exc.substeps_per_tick)) * (
                        q_arm - last_tick_q_prev
                    )
                else:
                    q_cmd_record = q_arm
                phase_name = exc.phase or (
                    (current_segment.label or current_segment.kind) if current_segment is not None else ""
                )
                try:
                    row = _record(
                        ctx,
                        adapter,
                        exc.last_actuator_output,
                        phase_name,
                        trigger_time_s,
                        previous_gap,
                        q_cmd_record,
                        partial_s,
                    )
                except Exception as rec_exc:
                    logger.warning(
                        "g2_replay failed to record fallback trigger telemetry row (phase=%s tick=%d): %s",
                        phase_name,
                        exc.tick,
                        rec_exc,
                        exc_info=True,
                    )
                else:
                    previous_gap = row["gap_mm"]
                    report.records.append(row)
            if current_status is not None and current_status not in report.phases:
                current_status.ticks = max(current_status.ticks + 1, exc.tick + 1)
                current_status.duration = round(phase_phys_steps * sim_dt + partial_s, 12)
                if pre_rebound_snapshot is not None:
                    current_status.obj_pos_mm, current_status.link6_mm, current_status.eside_arm_mm = (
                        pre_rebound_snapshot
                    )
                elif not trigger_snapshot_attempted:
                    try:
                        _populate_phase_snapshot(current_status, current_segment)
                    except Exception as snap_exc:
                        logger.warning("g2_replay fallback phase snapshot sampling failed: %s", snap_exc)
                report.phases.append(current_status)
            elif exc.phase == "final-settle":
                report.metric_settle_ticks = max(report.metric_settle_ticks + 1, exc.tick + 1)
                settle_duration_s = round(settle_phys_steps * sim_dt + partial_s, 12)
        else:
            if current_status is not None and current_status not in report.phases:
                current_status.duration = round(phase_phys_steps * sim_dt, 12)
                if current_status.ticks > 0:
                    if pre_rebound_snapshot is not None:
                        current_status.obj_pos_mm, current_status.link6_mm, current_status.eside_arm_mm = (
                            pre_rebound_snapshot
                        )
                    elif not trigger_snapshot_attempted:
                        try:
                            _populate_phase_snapshot(current_status, current_segment)
                        except Exception as snap_exc:
                            logger.warning("g2_replay fallback phase snapshot sampling failed: %s", snap_exc)
                    report.phases.append(current_status)
            elif exc.phase == "final-settle":
                settle_duration_s = round(settle_phys_steps * sim_dt, 12)
        report.completed = False
        report.timing_passed = False
        report.transport_passed = False
        report.error_code = int(exc.error_code)
        report.failure_reason = str(exc.result.message)
        phase_dur_sum = round(sum(phase.duration for phase in report.phases) + settle_duration_s, 12)
        report.collision_event = build_collision_event_payload(
            exc.result,
            arm_controller,
            arm_collision_monitor,
            phase=exc.phase,
            tick=exc.tick,
            time_s=phase_dur_sum,
            substep=exc.substep,
        )
    except Exception as exc:
        if current_status is not None and current_status not in report.phases:
            current_status.duration = round(phase_phys_steps * sim_dt, 12)
            if pre_rebound_snapshot is not None:
                current_status.obj_pos_mm, current_status.link6_mm, current_status.eside_arm_mm = pre_rebound_snapshot
            elif not trigger_snapshot_attempted:
                try:
                    _populate_phase_snapshot(current_status, current_segment)
                except Exception as snap_exc:
                    logger.warning("g2_replay phase snapshot sampling failed on error: %s", snap_exc)
            report.phases.append(current_status)
        report.completed = False
        report.timing_passed = False
        report.transport_passed = False
        report.failure_reason = f"{type(exc).__name__}: {exc}"
        if controller_not_ready_error(arm_controller) is not None:
            hold_arm_stopped(
                ctx.robot,
                ctx.arm_dof_idx,
                arm_servo=arm_servo,
                arm_controller=arm_controller,
                arm_collision_monitor=arm_collision_monitor,
            )
            err_code = int(getattr(arm_controller, "error_code", 0))
            if err_code != 0:
                report.error_code = err_code
            if arm_controller is not None and bool(getattr(arm_controller, "has_latched_collision", False)):
                latched_res = build_halted_collision_result(arm_controller, arm_collision_monitor)
                phase_dur_sum = round(sum(phase.duration for phase in report.phases) + settle_duration_s, 12)
                report.collision_event = build_collision_event_payload(
                    latched_res,
                    arm_controller,
                    arm_collision_monitor,
                    phase=(current_segment.label or current_segment.kind) if current_segment is not None else "",
                    tick=max(0, current_status.ticks - 1) if current_status is not None else 0,
                    time_s=phase_dur_sum,
                )

    if report.completed:
        executed_ticks = len(report.records)
        report.total_ticks = executed_ticks
        report.total_duration = round(total_phys_steps * sim_dt, 12)
    else:
        report.total_ticks = max(
            len(report.records),
            sum(phase.ticks for phase in report.phases) + report.metric_settle_ticks,
        )
        report.total_duration = round(sum(phase.duration for phase in report.phases) + settle_duration_s, 12)
    report.place_error_mm = float(
        np.linalg.norm(ctx.obj.get_pos().detach().cpu().numpy().reshape(3) - ctx.base_to_world(ctx.place_pos_base))
        * 1000
    )
    report.home_drift_mm = float(
        np.linalg.norm(ctx.ik_link.get_pos().detach().cpu().numpy().reshape(3) - ctx.base_to_world(ctx.home_pos_base))
        * 1000
    )
    if report.records:
        config = SimpleNamespace(
            motion=SimpleNamespace(rate_hz=rate, sim_rate_hz=sim_rate_hz),
            simulation=SimpleNamespace(rate_hz=sim_rate_hz),
            task=SimpleNamespace(
                parameters={
                    "fixed_target_position_m": ctx.place_pos_base,
                    "fixed_object_position_m": ctx.obj_pos_base,
                    "object_size_m": ctx.obj_size,
                }
            ),
        )
        packaging = any(s.label == "post-release-settle" for s in program.segments)
        report.acceptance = summarize(
            report.records,
            config,
            packaging=packaging,
            open_position_mm=open_mm,
            sim_rate_hz=sim_rate_hz,
        )
        report.timing_passed = report.completed and report.acceptance["timing_passed"]
        report.transport_passed = report.completed and report.acceptance["transport_passed"]
    else:
        report.timing_passed = report.transport_passed = False
    save_sim_report(report, csv_path, sim_report_path, failure_subdir=failure_subdir)
    return report


def replay_linkage(
    program,
    ctx,
    *,
    final_metric_settle_s=0.04,
    on_phase=None,
    on_tick=None,
    csv_path=None,
    sim_report_path=None,
):
    """Unified calibrated linkage replay for G2 and Robotiq 2F-85 / 2F-140."""
    family = getattr(ctx.gripper, "family", None)
    if family in (None, "g2", "gripper_g2"):
        return replay_g2(
            program,
            ctx,
            final_metric_settle_s=final_metric_settle_s,
            on_phase=on_phase,
            on_tick=on_tick,
            csv_path=csv_path,
            sim_report_path=sim_report_path,
        )
    if family in {"robotiq_2f_85", "robotiq_2f_140"}:
        return replay_robotiq(
            program,
            ctx,
            final_metric_settle_s=final_metric_settle_s,
            on_phase=on_phase,
            on_tick=on_tick,
            csv_path=csv_path,
            sim_report_path=sim_report_path,
        )
    raise ValueError(f"unsupported linkage gripper family: {family!r}")


def replay_g2(
    program, ctx, *, final_metric_settle_s=0.04, on_phase=None, on_tick=None, csv_path=None, sim_report_path=None
):
    settings = ctx.g2_settings or G2SimulationConfig()
    if settings.speed_percent <= 0:
        raise ValueError("automatic G2 manipulation requires speed_percent > 0")
    adapter = getattr(ctx, "g2_controller", None) or getattr(ctx, "sim_gripper", None)
    if adapter is None:
        adapter = ctx.g2_controller = G2GenesisController(
            ctx.robot, ctx.left_finger, ctx.right_finger, axis_link=ctx.ik_link
        )
    if hasattr(ctx, "sim_gripper") and getattr(ctx, "sim_gripper", None) is None:
        ctx.sim_gripper = adapter
    return _replay_calibrated(
        program,
        ctx,
        adapter=adapter,
        settings=settings,
        open_mm=84.0,
        physics_profile=G2_PHYSICS_PROFILE,
        physics_summary=g2_physics_summary(),
        grip_deadline_fn=grip_timeout_s,
        release_deadline_fn=release_timeout_s,
        failure_subdir="g2",
        final_metric_settle_s=final_metric_settle_s,
        on_phase=on_phase,
        on_tick=on_tick,
        csv_path=csv_path,
        sim_report_path=sim_report_path,
    )


def replay_robotiq(
    program, ctx, *, final_metric_settle_s=0.04, on_phase=None, on_tick=None, csv_path=None, sim_report_path=None
):
    variant = getattr(ctx.gripper, "family", "robotiq_2f_85")
    settings = getattr(ctx, "robotiq_settings", None) or RobotiqSimulationConfig()
    if settings.speed_percent <= 0:
        raise ValueError("automatic Robotiq manipulation requires speed_percent > 0")
    adapter = getattr(ctx, "robotiq_controller", None) or getattr(ctx, "sim_gripper", None)
    if adapter is None:
        adapter = ctx.robotiq_controller = RobotiqGenesisController(
            ctx.robot, ctx.left_finger, ctx.right_finger, variant=variant, axis_link=ctx.ik_link
        )
    if hasattr(ctx, "sim_gripper") and getattr(ctx, "sim_gripper", None) is None:
        ctx.sim_gripper = adapter
    summary = robotiq_physics_summary(variant)
    return _replay_calibrated(
        program,
        ctx,
        adapter=adapter,
        settings=settings,
        open_mm=adapter.model.spec.open_gap_mm,
        physics_profile=summary["physics_profile"],
        physics_summary=summary,
        grip_deadline_fn=lambda ref, pos, spd: robotiq_grip_timeout_s(variant, ref, pos, spd),
        release_deadline_fn=lambda ref, spd: robotiq_release_timeout_s(variant, ref, spd),
        failure_subdir="robotiq",
        final_metric_settle_s=final_metric_settle_s,
        on_phase=on_phase,
        on_tick=on_tick,
        csv_path=csv_path,
        sim_report_path=sim_report_path,
    )

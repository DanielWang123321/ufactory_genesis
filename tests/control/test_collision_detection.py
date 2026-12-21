"""Offline unit tests for firmware-aligned C31 current-and-dynamics collision detection."""

from __future__ import annotations

import math

import numpy as np
import pytest

from ufactory.control import (
    C31_CREDIT_GOAL,
    C31_MIN_JOINT_SPEED_RAD_S,
    C31_SENSITIVITY_TABLE,
    DEFAULT_COLLISION_SENSITIVITY,
    ERROR_COLLISION,
    ERROR_INVALID_ARG,
    ERROR_INVALID_MODE,
    ERROR_NONE,
    ERROR_OVERLOAD,
    MODE_POSITION,
    MODE_SERVO,
    STATE_PAUSE,
    STATE_READY,
    STATE_STOP,
    ArmController,
    CurrentCollisionDetector,
    resolve_joint_coefficients,
)

ALL_ROBOTS = ("xarm5", "xarm6", "xarm7", "lite6", "uf850")
CANONICAL_ROBOTS = ("xarm5_1305", "xarm6_1305", "xarm7_1305", "lite6", "uf850")


class _ForwardingHardwareArm:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def set_mode(self, mode: int) -> int:
        self.calls.append(("set_mode", int(mode)))
        return 0

    def set_state(self, state: int) -> int:
        self.calls.append(("set_state", int(state)))
        return 0

    def clean_error(self) -> int:
        self.calls.append(("clean_error", None))
        return 0

    def set_collision_sensitivity(self, value: int, *, wait: bool = True) -> int:
        self.calls.append(("set_collision_sensitivity", (int(value), bool(wait))))
        return 0

    def set_collision_rebound(self, on: bool) -> int:
        self.calls.append(("set_collision_rebound", bool(on)))
        return 0

    def set_tcp_load(self, weight: float, center_of_gravity: list[float]) -> int:
        self.calls.append(("set_tcp_load", (float(weight), list(center_of_gravity))))
        return 0


def test_robot_coefficients_and_alias_parity() -> None:
    expected_dofs = {"xarm5": 5, "xarm6": 6, "xarm7": 7, "lite6": 6, "uf850": 6}
    for name, dof in expected_dofs.items():
        coeff = resolve_joint_coefficients(name, dof)
        assert coeff.torque_scale.shape == (dof,)
        assert coeff.time_scale.shape == (dof,)
        assert coeff.is_small_joint.shape == (dof,)
        assert not np.any(coeff.is_small_joint[: dof - 2])
        assert np.all(coeff.is_small_joint[dof - 2 :])
        np.testing.assert_allclose(coeff.time_scale, 1.0)
        large_t_scale = 1.1 if name == "uf850" else 1.0
        small_t_scale = 0.15 if name == "lite6" else (0.55 if name == "uf850" else 0.5)
        np.testing.assert_allclose(coeff.torque_scale[: dof - 2], large_t_scale)
        np.testing.assert_allclose(coeff.torque_scale[dof - 2 :], small_t_scale)

    for canonical, dof in zip(CANONICAL_ROBOTS, (5, 6, 7, 6, 6), strict=True):
        short = canonical.split("_")[0]
        c_can = resolve_joint_coefficients(canonical, dof)
        c_short = resolve_joint_coefficients(short, dof)
        np.testing.assert_allclose(c_can.torque_scale, c_short.torque_scale)
        np.testing.assert_allclose(c_can.time_scale, c_short.time_scale)


@pytest.mark.parametrize("sensitivity", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("freq_hz", [250.0, 100.0, 50.0])
def test_c31_lv1_lv2_lv3_integration_durations_and_clear(sensitivity: int, freq_hz: float) -> None:
    params = C31_SENSITIVITY_TABLE[sensitivity]
    dt = 1.0 / freq_hz
    zero_qd = np.full(6, 0.2, dtype=np.float64)

    # 1. Lv1 on large joint (joint 0 -> torque_scale=1.0, time_scale=1.0)
    det = CurrentCollisionDetector("xarm6_1305", 6, sensitivity=sensitivity)
    tau_theory = np.zeros(6, dtype=np.float64)
    tau_meas = np.zeros(6, dtype=np.float64)
    tau_meas[0] = -(params.tau_lv1_nm + 0.5)
    target_ticks_lv1 = int(math.ceil(params.duration_lv1_s * freq_hz - 1e-9))
    for step in range(target_ticks_lv1):
        res = det.update(tau_theory, qd_rad_s=zero_qd, dt_s=dt, tau_measured_nm=tau_meas)
        assert res.active_levels[0] == 1
        if step < target_ticks_lv1 - 1:
            assert not res.triggered
            assert res.error_code == 0
        else:
            assert res.triggered
            assert res.error_code == ERROR_COLLISION == 31
            assert res.trigger_joint == 0
            assert res.rebound_joint == 0
            assert res.rebound_direction == pytest.approx(1.0)

    # 2. Below Lv2 threshold immediately resets credit to 0
    tau_safe = np.zeros(6, dtype=np.float64)
    tau_safe[0] = -(params.tau_lv2_nm * 0.9)
    res_clear = det.update(tau_theory, qd_rad_s=zero_qd, dt_s=dt, tau_measured_nm=tau_safe)
    assert not res_clear.triggered
    assert res_clear.credits[0] == 0.0
    assert res_clear.active_levels[0] == 0

    # 3. Lv2 (> tau_lv2 AND > 2.5 * |tau_theory|) on small joint (joint 4 -> torque_scale=0.5, time_scale=1.0)
    det.reset()
    tau_th_small = np.array([0.0, 0.0, 0.0, 0.0, -0.5, 0.0], dtype=np.float64)
    diff_lv2 = params.tau_lv2_nm * 0.5 + 0.2
    assert diff_lv2 > 2.5 * abs(tau_th_small[4])
    tau_meas_lv2 = tau_th_small.copy()
    tau_meas_lv2[4] += diff_lv2
    ticks_lv2 = int(math.ceil((params.duration_lv2_s * 1.0) * freq_hz - 1e-9))
    for step in range(ticks_lv2):
        res = det.update(tau_th_small, qd_rad_s=zero_qd, dt_s=dt, tau_measured_nm=tau_meas_lv2)
        assert res.active_levels[4] == 2
        if step < ticks_lv2 - 1:
            assert not res.triggered
        else:
            assert res.triggered
            assert res.trigger_joint == 4
            assert res.rebound_direction == pytest.approx(-1.0)

    # 4. Lv3 (> tau_lv2 but <= 2.5 * |tau_theory|, even when tau_theory is negative!)
    det.reset()
    tau_th_neg = np.array([-20.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    diff_lv3 = 0.5 * (params.tau_lv1_nm + params.tau_lv2_nm)
    assert diff_lv3 <= 2.5 * abs(tau_th_neg[0])
    tau_meas_lv3 = tau_th_neg.copy()
    tau_meas_lv3[0] -= diff_lv3
    ticks_lv3 = int(math.ceil(params.duration_lv3_s * freq_hz - 1e-9))
    for step in range(ticks_lv3):
        res = det.update(tau_th_neg, qd_rad_s=zero_qd, dt_s=dt, tau_measured_nm=tau_meas_lv3)
        assert res.active_levels[0] == 3
        if step < ticks_lv3 - 1:
            assert not res.triggered
        else:
            assert res.triggered
            assert res.trigger_joint == 0


def test_uf850_torque_coefficients_and_thresholds() -> None:
    params = C31_SENSITIVITY_TABLE[3]
    det = CurrentCollisionDetector("uf850", 6, sensitivity=3)
    qd = np.full(6, 0.3, dtype=np.float64)
    dt = 0.004

    # Large joint 0: torque_scale=1.1 -> Lv2=11.0 Nm, Lv1=16.5 Nm, time_scale=1.0
    tau_th_large = np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    assert det.update(tau_th_large, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_th_large - 10.5).active_levels[0] == 0
    assert det.credits[0] == 0.0
    assert det.update(tau_th_large, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_th_large - 11.5).active_levels[0] == 3
    assert (
        det.update(np.zeros(6), qd_rad_s=qd, dt_s=dt, tau_measured_nm=np.array([-16.0, 0, 0, 0, 0, 0])).active_levels[0]
        == 2
    )
    assert (
        det.update(np.zeros(6), qd_rad_s=qd, dt_s=dt, tau_measured_nm=np.array([-17.0, 0, 0, 0, 0, 0])).active_levels[0]
        == 1
    )

    # Small joint 4: torque_scale=0.55 -> Lv2=5.5 Nm, Lv1=8.25 Nm, time_scale=1.0
    det.reset()
    tau_th_small = np.array([0.0, 0.0, 0.0, 0.0, 5.0, 0.0], dtype=np.float64)
    assert det.update(tau_th_small, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_th_small - 5.2).active_levels[4] == 0
    assert det.credits[4] == 0.0
    assert det.update(tau_th_small, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_th_small - 5.8).active_levels[4] == 3
    assert (
        det.update(np.zeros(6), qd_rad_s=qd, dt_s=dt, tau_measured_nm=np.array([0, 0, 0, 0, -8.0, 0])).active_levels[4]
        == 2
    )
    assert (
        det.update(np.zeros(6), qd_rad_s=qd, dt_s=dt, tau_measured_nm=np.array([0, 0, 0, 0, -8.5, 0])).active_levels[4]
        == 1
    )

    # Full Lv1 duration at 250 Hz uses time_scale=1.0 (0.15 s -> 38 ticks)
    det.reset()
    tau_meas_trig = np.array([-(params.tau_lv1_nm * 1.1 + 0.5), 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    expected_ticks = int(math.ceil(params.duration_lv1_s * 250.0 - 1e-9))
    for step in range(expected_ticks):
        res = det.update(np.zeros(6), qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_meas_trig)
        assert res.triggered is (step == expected_ticks - 1)


def test_feedback_speed_gate_suppresses_static_and_low_speed_press() -> None:
    det = CurrentCollisionDetector("xarm6_1305", 6, sensitivity=3)
    tau_theory = np.zeros(6, dtype=np.float64)
    tau_meas = np.array([25.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    dt = 0.004

    # First build partial credit during normal feedback motion
    for _ in range(10):
        res = det.update(tau_theory, qd_rad_s=np.full(6, 0.2), dt_s=dt, tau_measured_nm=tau_meas)
        assert not res.triggered
    assert det.credits[0] > 0.0

    # Ultra-low feedback speed (<= 0.01 rad/s) clears credit and never triggers
    for speed in (0.0, 0.005, C31_MIN_JOINT_SPEED_RAD_S):
        res_slow = det.update(
            tau_theory,
            qd_rad_s=np.full(6, speed),
            dt_s=dt,
            tau_measured_nm=tau_meas,
        )
        assert not res_slow.triggered
        assert res_slow.credits[0] == 0.0

    # Moving above 0.01 rad/s with Lv1 residual triggers at 0.15 s (38 ticks at 250 Hz)
    det.reset()
    triggered = False
    for _ in range(45):
        res_move = det.update(
            tau_theory,
            qd_rad_s=np.full(6, 0.2),
            dt_s=dt,
            tau_measured_nm=tau_meas,
        )
        if res_move.triggered:
            triggered = True
            break
    assert triggered
    assert res_move.error_code == ERROR_COLLISION == 31


def test_rebound_joint_selection_pdf_rule_and_lite6_small_joint_factor() -> None:
    # Lite6 sensitivity 3: small joint (j4/j5) Lv1 threshold = 15 * 0.15 = 2.25 Nm, time=0.15*1.0=0.15 s.
    # Large joint (j1) Lv1 threshold = 15 * 1.0 = 15 Nm, time=0.15*1.0=0.15 s.
    # Case A: Small joint j5 in Lv1 (credit fills in 0.15 s) while large joint j1 has larger tau_diff (14 Nm -> Lv3)
    # Wait until j5 hits GOAL first while j1 has the global max tau_diff -> must select large joint j1 to rebound!
    det = CurrentCollisionDetector("lite6", 6, sensitivity=3)
    tau_theory = np.array([0.0, 20.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # j1 diff = 14.0 Nm (> Lv2=10, <= Lv1=15, <= 2.5*20=50 -> Lv3, slow credit 0.75 s)
    # j5 diff = 4.0 Nm (> Lv1=15*0.15=2.25 -> Lv1, fast credit 0.15 s)
    tau_meas = np.array([0.0, 6.0, 0.0, 0.0, 0.0, -4.0], dtype=np.float64)
    qd = np.full(6, 0.3, dtype=np.float64)
    dt = 0.01

    res = None
    for _ in range(20):
        res = det.update(tau_theory, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_meas)
        if res.triggered:
            break
    assert res is not None and res.triggered
    assert res.trigger_joint == 5
    assert res.max_credit_joint == 5
    assert res.max_tau_diff_joint == 1
    assert res.rebound_joint == 1
    assert res.rebound_direction == pytest.approx(1.0)  # tau_theory[1]=20 > tau_meas[1]=6

    # Case B: Small joint hits GOAL first and peak tau_diff is also on a small joint -> pick max credit joint
    det.reset()
    tau_theory_b = np.zeros(6, dtype=np.float64)
    tau_meas_b = np.array([0.0, 0.0, 0.0, 0.0, 3.0, -5.0], dtype=np.float64)
    # Feed j4 slightly earlier so j4 hits GOAL first while j5 has larger diff (still small joint)
    for _ in range(5):
        det.update(tau_theory_b, qd_rad_s=qd, dt_s=dt, tau_measured_nm=np.array([0.0, 0.0, 0.0, 0.0, 3.0, 0.0]))
    res_b = None
    for _ in range(15):
        res_b = det.update(tau_theory_b, qd_rad_s=qd, dt_s=dt, tau_measured_nm=tau_meas_b)
        if res_b.triggered:
            break
    assert res_b is not None and res_b.triggered
    assert res_b.max_credit_joint == 4
    assert res_b.max_tau_diff_joint == 5
    assert res_b.rebound_joint == 4
    assert res_b.rebound_direction == pytest.approx(-1.0)


def test_currents_conversion_and_validation_fail_closed() -> None:
    ctrl = ArmController.from_robot("xarm6_1305")
    assert ctrl.dynamics is not None and ctrl.dynamics.kt_output_nm_per_a is not None
    kt = ctrl.dynamics.kt_output_nm_per_a

    q = np.array([0.0, -0.5, -0.3, 0.0, 0.4, 0.0], dtype=np.float64)
    qd = np.full(6, 0.2, dtype=np.float64)
    tau_th = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6))

    # Nominal currents matching tau_th -> zero diff
    cur_nom = ctrl.dynamics.torques_to_currents(tau_th)
    np.testing.assert_allclose(ctrl.dynamics.currents_to_torques(cur_nom), tau_th, atol=1e-12)

    det_cur = CurrentCollisionDetector("xarm6_1305", 6, sensitivity=4, kt_output_nm_per_a=kt)
    det_tau = CurrentCollisionDetector("xarm6_1305", 6, sensitivity=4)
    cur_col = cur_nom.copy()
    cur_col[1] -= 20.0 / kt[1]
    tau_col = tau_th.copy()
    tau_col[1] -= 20.0

    r_cur = det_cur.update(tau_th, qd_rad_s=qd, dt_s=0.01, currents_a=cur_col)
    r_tau = det_tau.update(tau_th, qd_rad_s=qd, dt_s=0.01, tau_measured_nm=tau_col)
    np.testing.assert_allclose(r_cur.tau_diff_nm, r_tau.tau_diff_nm, atol=1e-12)
    np.testing.assert_allclose(r_cur.credits, r_tau.credits, atol=1e-12)

    # Validation edge cases
    with pytest.raises(TypeError):
        CurrentCollisionDetector("xarm6", 6, sensitivity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CurrentCollisionDetector("xarm6", 6, sensitivity=6)
    with pytest.raises(ValueError):
        det_cur.update(tau_th, qd_rad_s=qd, dt_s=0.01)  # neither currents nor tau_measured
    with pytest.raises(ValueError):
        det_cur.update(tau_th, qd_rad_s=qd, dt_s=0.01, currents_a=cur_nom, tau_measured_nm=tau_col)
    with pytest.raises(ValueError):
        det_cur.update(tau_th, qd_rad_s=qd, dt_s=0.0, tau_measured_nm=tau_col)
    with pytest.raises(ValueError):
        det_cur.update(tau_th, qd_rad_s=[float("nan")] * 6, dt_s=0.01, tau_measured_nm=tau_col)


def test_arm_controller_c31_lifecycle_rebound_and_overload_coexistence() -> None:
    hw = _ForwardingHardwareArm()
    ctrl = ArmController.from_robot("xarm6_1305", hardware_arm=hw, check_torque_limits=True)
    assert ctrl.collision_sensitivity == DEFAULT_COLLISION_SENSITIVITY == 3
    assert ctrl.get_collision_sensitivity() == (ERROR_NONE, 3)
    assert ctrl.collision_rebound is False
    assert ctrl.get_collision_rebound() == (ERROR_NONE, 0)
    assert ERROR_COLLISION == ERROR_OVERLOAD == 31

    # Invalid sensitivity rejected without mutating state
    assert ctrl.set_collision_sensitivity(-1) == ERROR_INVALID_ARG
    assert ctrl.set_collision_sensitivity(6) == ERROR_INVALID_ARG
    assert ctrl.set_collision_sensitivity(True) == ERROR_INVALID_ARG  # type: ignore[arg-type]
    assert ctrl.collision_sensitivity == 3

    with pytest.raises(TypeError):
        ctrl.set_collision_rebound(1)  # type: ignore[arg-type]

    assert ctrl.set_collision_rebound(True) == ERROR_NONE
    assert ctrl.get_collision_rebound() == (ERROR_NONE, 1)
    assert ("set_collision_rebound", True) in hw.calls

    assert ctrl.set_collision_sensitivity(4, wait=False) == ERROR_NONE
    assert ctrl.collision_sensitivity == 4
    assert ("set_collision_sensitivity", (4, False)) in hw.calls

    q = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl.reset_state(q, qd)
    assert ctrl.dynamics is not None
    tau_nom = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6))
    cur_bad = ctrl.dynamics.torques_to_currents(tau_nom)
    cur_bad[0] += 25.0 / ctrl.dynamics.kt_output_nm_per_a[0]

    # Sensitivity 0 disables collision triggering
    assert ctrl.set_collision_sensitivity(0) == ERROR_NONE
    for _ in range(30):
        res_off = ctrl.check_collision_feedback(q, qd, currents_a=cur_bad, dt_s=0.02)
        assert not res_off.triggered
        assert ctrl.error_code == ERROR_NONE

    # Re-enable sensitivity 4 -> trips C31 & STATE_STOP
    assert ctrl.set_collision_sensitivity(4) == ERROR_NONE
    tripped = None
    for _ in range(10):
        res = ctrl.check_collision_feedback(q, qd, currents_a=cur_bad, dt_s=0.02)
        if res.triggered:
            tripped = res
            break
    assert tripped is not None
    assert tripped.error_code == ERROR_COLLISION == 31
    assert ctrl.error_code == ERROR_COLLISION == 31
    assert ctrl.state == STATE_STOP
    assert ctrl.last_collision_check is tripped

    # clean_error / set_mode / set_state(PAUSE) reset credits and state
    assert ctrl.clean_error() == ERROR_NONE
    assert ctrl.error_code == ERROR_NONE
    assert ctrl.state == STATE_READY
    assert ctrl.last_collision_check is None
    assert np.all(ctrl.collision_detector.credits == 0.0)

    # Partial integration cleared by set_mode and set_state(PAUSE)
    ctrl.check_collision_feedback(q, qd, currents_a=cur_bad, dt_s=0.02)
    assert ctrl.collision_detector.credits[0] > 0.0
    assert ctrl.set_mode(MODE_SERVO) == ERROR_NONE
    assert np.all(ctrl.collision_detector.credits == 0.0)
    ctrl.check_collision_feedback(q, qd, currents_a=cur_bad, dt_s=0.02)
    assert ctrl.collision_detector.credits[0] > 0.0
    assert ctrl.set_state(STATE_PAUSE) == ERROR_NONE
    assert np.all(ctrl.collision_detector.credits == 0.0)
    assert ctrl.set_mode(MODE_POSITION) == ERROR_NONE
    assert ctrl.set_state(STATE_READY) == ERROR_NONE

    # Open-loop overload still works alongside C31
    ctrl.set_tcp_load(15.0, [0.0, 0.0, 50.0])
    motion = ctrl.plan_move_j([0.0, 1.3, 0.0, 0.0, 0.0, 0.0], start_q_rad=[0.0, 1.2, 0.0, 0.0, 0.0, 0.0])
    assert motion.error_code == ERROR_OVERLOAD == 31
    assert C31_CREDIT_GOAL == 30.0


def test_sdk1184_list_return_atomic_rollback_and_fault_latch() -> None:
    class _Sdk1184HardwareArm:
        def __init__(self) -> None:
            self.rebound_reply: object = [0]
            self.sens_reply: object = 0
            self.mode_reply: object = 0
            self.state_reply: object = 0
            self.approx_reply: object = 0
            self.tcp_offset_reply: object = 0
            self.tcp_load_reply: object = 0
            self.gravity_reply: object = 0
            self.clean_reply: object = 0

        def set_collision_rebound(self, _on: bool) -> object:
            return self.rebound_reply

        def set_collision_sensitivity(self, _value: int, *, wait: bool = True) -> object:
            _ = wait
            return self.sens_reply

        def set_mode(self, _mode: int) -> object:
            return self.mode_reply

        def set_state(self, _state: int) -> object:
            return self.state_reply

        def set_allow_approx_motion(self, _on_off: bool) -> object:
            return self.approx_reply

        def set_tcp_offset(self, _offset: list[float], *, is_radian: bool = True) -> object:
            _ = is_radian
            return self.tcp_offset_reply

        def set_tcp_load(self, _w: float, _cog: list[float]) -> object:
            return self.tcp_load_reply

        def set_gravity_direction(self, _direction: list[float]) -> object:
            return self.gravity_reply

        def clean_error(self) -> object:
            return self.clean_reply

    hw = _Sdk1184HardwareArm()
    ctrl = ArmController.from_robot("xarm6_1305", collision_sensitivity=3, collision_rebound=False, hardware_arm=hw)
    assert ctrl.has_hardware_arm is True

    # SDK 1.18.4 set_collision_rebound returns [0]; must unwrap cleanly without TypeError
    assert ctrl.set_collision_rebound(True) == ERROR_NONE
    assert ctrl.collision_rebound is True

    # Non-zero return or exception leaves local state untouched
    hw.rebound_reply = [-1]
    assert ctrl.set_collision_rebound(False) == -1
    assert ctrl.collision_rebound is True

    hw.rebound_reply = []
    with pytest.raises(ValueError, match="empty"):
        ctrl.set_collision_rebound(False)
    assert ctrl.collision_rebound is True

    hw.rebound_reply = True
    with pytest.raises(TypeError, match="bool"):
        ctrl.set_collision_rebound(False)
    assert ctrl.collision_rebound is True

    q = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    assert ctrl.dynamics is not None
    tau_nom = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6))
    tau_bad = tau_nom.copy()
    tau_bad[0] += 25.0
    ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_bad, dt_s=0.02)
    credits_before = ctrl.collision_detector.credits[0]
    assert credits_before > 0.0

    hw.sens_reply = -5
    assert ctrl.set_collision_sensitivity(5) == -5
    assert ctrl.collision_sensitivity == 3
    assert ctrl.collision_detector.credits[0] == pytest.approx(credits_before)

    # Unrelated forwarding setters do not mutate local state on SDK failure
    hw.mode_reply = -3
    assert ctrl.set_mode(MODE_SERVO) == -3
    assert ctrl.mode == MODE_POSITION
    hw.approx_reply = -4
    assert ctrl.set_allow_approx_motion(True) == -4
    assert ctrl.is_approx_motion is False
    hw.tcp_load_reply = -6
    assert ctrl.set_tcp_load(2.0, [0.0, 0.0, 10.0]) == -6
    assert ctrl.tcp_load[0] == pytest.approx(0.0)
    hw.gravity_reply = -7
    assert ctrl.set_gravity_direction([0.0, 1.0, 0.0]) == -7
    np.testing.assert_allclose(ctrl.gravity_direction, [0.0, 0.0, -1.0])

    # C31 fault latches until clean_error() succeeds
    hw.rebound_reply = [0]
    hw.sens_reply = 0
    hw.clean_reply = -9
    for _ in range(10):
        res = ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_bad, dt_s=0.02)
        if res.triggered:
            break
    assert ctrl.error_code == ERROR_COLLISION == 31
    assert ctrl.state == STATE_STOP
    # Nominal feedback after C31 does NOT clear or overwrite triggered result
    latched = ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_nom, dt_s=0.02)
    assert latched.triggered is True
    assert latched.error_code == ERROR_COLLISION == 31
    assert ctrl.error_code == ERROR_COLLISION == 31
    assert ctrl.state == STATE_STOP

    assert ctrl.clean_error() == -9
    assert ctrl.error_code == ERROR_COLLISION == 31
    hw.clean_reply = 0
    assert ctrl.clean_error() == ERROR_NONE
    assert ctrl.error_code == ERROR_NONE
    assert ctrl.state == STATE_READY


def test_mode1_default_dt_uses_control_rate_not_servo_rate() -> None:
    ctrl = ArmController.from_robot(
        "xarm6_1305",
        collision_sensitivity=3,
        dynamics_profile="raw",
        check_torque_limits=False,
    )
    assert ctrl.control_rate_hz == pytest.approx(250.0)
    assert ctrl.servo_rate_hz == pytest.approx(50.0)
    assert ctrl.set_mode(MODE_SERVO) == ERROR_NONE
    assert ctrl.set_state(STATE_READY) == ERROR_NONE

    assert ctrl.dynamics is not None
    q = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    tau_nom = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6))
    tau_lv1 = tau_nom.copy()
    tau_lv1[0] += 20.0  # > 15.0 Nm Lv1 at sensitivity=3 -> 0.15 s = 38 ticks at 250 Hz (152 ms)

    triggered_tick: int | None = None
    for k in range(1, 50):
        res = ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_lv1)
        if k == 8:
            # Regression guard: must NOT trip on 8th tick (which corresponded to 50 Hz * 0.15 s)
            assert not res.triggered
        if res.triggered:
            triggered_tick = k
            break

    assert triggered_tick == 38
    assert ctrl.error_code == ERROR_COLLISION == 31


def test_overload_at_sensitivity_zero_not_reported_as_collision() -> None:
    ctrl = ArmController.from_robot(
        "xarm6_1305",
        collision_sensitivity=0,
        dynamics_profile="raw",
        check_torque_limits=True,
        overload_duration_s=0.0,
    )
    assert ctrl.set_mode(MODE_SERVO) == ERROR_NONE
    assert ctrl.set_state(STATE_READY) == ERROR_NONE

    _code, angles = ctrl.get_servo_angle(is_radian=True)
    q0 = np.asarray(angles, dtype=np.float64)
    q_jump = q0.copy()
    q_jump[1] += 0.8
    assert ctrl.set_servo_angle_j(q_jump, dt_s=0.02) == ERROR_OVERLOAD == 31
    assert ctrl.error_code == ERROR_OVERLOAD == 31
    assert ctrl.state == STATE_STOP
    assert ctrl.has_latched_collision is False

    assert ctrl.dynamics is not None
    qd = np.full(6, 0.2, dtype=np.float64)
    tau_nom = ctrl.dynamics.inverse_dynamics(q0, qd, np.zeros(6))
    res_m1 = ctrl.check_collision_feedback(q0, qd, tau_measured_nm=tau_nom, dt_s=0.004)
    assert res_m1.triggered is False
    assert res_m1.error_code == ERROR_OVERLOAD == 31
    assert res_m1.trigger_joint is None

    # Mode 0 overload under sensitivity=0 behaves consistently
    assert ctrl.clean_error() == ERROR_NONE
    assert ctrl.set_mode(MODE_POSITION) == ERROR_NONE
    q_ext = np.array([0.0, 1.3, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl.reset_state(q_ext)
    assert ctrl.set_tcp_load(15.0, [0.0, 0.0, 100.0]) == ERROR_NONE
    q_fast = q_ext.copy()
    q_fast[1] += 0.2
    assert ctrl.set_servo_angle(q_fast, speed=1.0, mvacc=5.0, is_radian=True) == ERROR_OVERLOAD == 31
    assert ctrl.has_latched_collision is False
    res_m0 = ctrl.check_collision_feedback(q_ext, qd, tau_measured_nm=tau_nom, dt_s=0.004)
    assert res_m0.triggered is False
    assert res_m0.error_code == ERROR_OVERLOAD == 31


def test_lite6_sensitivity2_15nm_current_roundtrip_boundary_no_false_trigger() -> None:
    ctrl = ArmController.from_robot(
        "lite6",
        collision_sensitivity=2,
        dynamics_profile="raw",
        check_torque_limits=False,
    )
    assert ctrl.dynamics is not None

    q = np.zeros(6, dtype=np.float64)
    qd = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # 1. Exact 15.0 Nm threshold round-tripped through Lite6 Kt=6.12 -> 15.000000000000002 Nm (+1 ULP)
    cur_exact = ctrl.dynamics.torques_to_currents(np.array([15.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64))
    for _ in range(500):
        res_det = ctrl.collision_detector.update(np.zeros(6), qd_rad_s=qd, dt_s=0.004, currents_a=cur_exact)
        assert not res_det.triggered
        assert res_det.credits[0] == 0.0

    # 2. End-to-end check_collision_feedback with tau_theory + 15.0 Nm via currents_a (+1 ULP residual)
    tau_nom = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6), include_friction=True)
    tau_boundary = tau_nom.copy()
    tau_boundary[0] += 15.0
    cur_boundary = ctrl.dynamics.torques_to_currents(tau_boundary)
    for _ in range(500):
        res = ctrl.check_collision_feedback(
            q,
            qd,
            currents_a=cur_boundary,
            qdd_rad_s2=np.zeros(6),
            dt_s=0.004,
            include_friction=True,
        )
        assert not res.triggered
        assert res.credits[0] == 0.0
    assert ctrl.error_code == ERROR_NONE

    # 3. Genuine exceedance (+15.01 Nm residual) still triggers cleanly
    tau_exceed = tau_nom.copy()
    tau_exceed[0] += 15.01
    cur_exceed = ctrl.dynamics.torques_to_currents(tau_exceed)
    tripped = False
    for _ in range(200):
        res = ctrl.check_collision_feedback(
            q,
            qd,
            currents_a=cur_exceed,
            qdd_rad_s2=np.zeros(6),
            dt_s=0.004,
            include_friction=True,
        )
        if res.triggered:
            tripped = True
            break
    assert tripped
    assert ctrl.error_code == ERROR_COLLISION == 31


def test_latched_collision_survives_sensitivity_change_and_rejects_set_state_before_clean_error() -> None:
    ctrl = ArmController.from_robot("xarm6_1305", collision_sensitivity=3, dynamics_profile="raw")
    q = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl.reset_state(q, qd)
    assert ctrl.dynamics is not None
    tau_nom = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6))
    tau_bad = tau_nom.copy()
    tau_bad[0] += 25.0

    tripped = None
    for _ in range(45):
        res = ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_bad, dt_s=0.004)
        if res.triggered:
            tripped = res
            break
    assert tripped is not None
    assert ctrl.has_latched_collision is True
    assert ctrl.latched_collision is tripped
    assert ctrl.state == STATE_STOP
    assert ctrl.error_code == ERROR_COLLISION == 31

    # Changing sensitivity while faulted must NOT erase the active collision latch or allow motion
    assert ctrl.set_collision_sensitivity(4) == ERROR_NONE
    assert ctrl.collision_sensitivity == 4
    assert ctrl.has_latched_collision is True
    assert ctrl.latched_collision is tripped
    assert ctrl.last_collision_check is tripped
    assert ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_nom, dt_s=0.004).triggered is True
    assert ctrl.set_servo_angle(q) == ERROR_INVALID_MODE

    # Leaving STATE_STOP via set_state(READY / PAUSE) without clean_error must be rejected
    assert ctrl.set_state(STATE_READY) == ERROR_INVALID_MODE
    assert ctrl.state == STATE_STOP
    assert ctrl.has_latched_collision is True
    assert ctrl.set_state(STATE_PAUSE) == ERROR_INVALID_MODE
    assert ctrl.state == STATE_STOP
    assert ctrl.has_latched_collision is True

    # Idempotent STATE_STOP remains valid while faulted
    assert ctrl.set_state(STATE_STOP) == ERROR_NONE
    assert ctrl.has_latched_collision is True

    # Only clean_error() clears the collision latch and unlocks READY
    assert ctrl.clean_error() == ERROR_NONE
    assert ctrl.error_code == ERROR_NONE
    assert ctrl.state == STATE_READY
    assert ctrl.has_latched_collision is False
    assert ctrl.latched_collision is None


def test_hardware_bound_config_getters_read_from_hardware_arm() -> None:
    from types import SimpleNamespace

    # 1. XArmAPI-style rich report properties + RPC get_allow_approx_motion(), degrees tcp_offset
    class _RichHardwareArm:
        def __init__(self) -> None:
            self.write_calls: list[str] = []
            self.collision_sensitivity = 1
            self.is_collision_rebound = True
            self.tcp_load = [1.5, [1.0, -2.0, 15.0]]
            self.gravity_direction = [0.0, 1.0, 0.0]
            self.tcp_offset = [1.0, 2.0, 3.0, 90.0, 0.0, -90.0]
            self.default_is_radian = False

        def get_allow_approx_motion(self) -> tuple[int, int]:
            return (0, 1)

        def set_collision_sensitivity(self, *_a, **_kw) -> int:
            self.write_calls.append("set_collision_sensitivity")
            return 0

    rich_hw = _RichHardwareArm()
    ctrl_rich = ArmController.from_robot("xarm6_1305", hardware_arm=rich_hw)
    assert rich_hw.write_calls == []
    assert ctrl_rich.get_collision_sensitivity() == (ERROR_NONE, 1)
    assert ctrl_rich.collision_sensitivity == 1
    assert ctrl_rich.get_collision_rebound() == (ERROR_NONE, 1)
    assert ctrl_rich.collision_rebound is True
    assert ctrl_rich.get_allow_approx_motion() == (ERROR_NONE, 1)
    assert ctrl_rich.is_approx_motion is True
    code_load, (mass, com_mm) = ctrl_rich.get_tcp_load()
    assert code_load == ERROR_NONE
    assert mass == pytest.approx(1.5)
    np.testing.assert_allclose(com_mm, [1.0, -2.0, 15.0])
    assert ctrl_rich.tcp_load[0] == pytest.approx(1.5)
    np.testing.assert_allclose(ctrl_rich.tcp_load[1], [1.0, -2.0, 15.0])
    assert ctrl_rich.get_gravity_direction() == (ERROR_NONE, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(ctrl_rich.gravity_direction, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(ctrl_rich.tcp_offset, [1.0, 2.0, 3.0, math.pi / 2, 0.0, -math.pi / 2])

    # 2. RPC getters with SDK error propagation
    class _RpcHardwareArm:
        def __init__(self) -> None:
            self.code = 0

        def get_collision_sensitivity(self) -> list[int]:
            return [self.code, 5]

        def get_collision_rebound(self) -> tuple[int, bool]:
            return (self.code, True)

        def get_allow_approx_motion(self) -> tuple[int, int]:
            return (self.code, 1)

        def get_tcp_load(self) -> tuple[int, list[object]]:
            return (self.code, [2.0, [0.0, 0.0, 20.0]])

        def get_gravity_direction(self) -> tuple[int, list[float]]:
            return (self.code, [0.0, 0.0, 1.0])

        def get_tcp_offset(self) -> tuple[int, list[float]]:
            return (self.code, [10.0, 0.0, 0.0, 0.0, 0.5, 0.0])

    rpc_hw = _RpcHardwareArm()
    ctrl_rpc = ArmController.from_robot("xarm6_1305", hardware_arm=rpc_hw)
    assert ctrl_rpc.get_collision_sensitivity() == (ERROR_NONE, 5)
    assert ctrl_rpc.collision_rebound is True
    assert ctrl_rpc.is_approx_motion is True
    assert ctrl_rpc.get_tcp_load() == (ERROR_NONE, (2.0, [0.0, 0.0, 20.0]))
    assert ctrl_rpc.get_gravity_direction() == (ERROR_NONE, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(ctrl_rpc.tcp_offset, [10.0, 0.0, 0.0, 0.0, 0.5, 0.0])

    rpc_hw.code = -8
    assert ctrl_rpc.get_collision_sensitivity()[0] == -8
    assert ctrl_rpc.get_collision_rebound()[0] == -8
    assert ctrl_rpc.get_allow_approx_motion()[0] == -8
    assert ctrl_rpc.get_tcp_load()[0] == -8
    assert ctrl_rpc.get_gravity_direction()[0] == -8
    with pytest.raises(RuntimeError, match="get_collision_sensitivity"):
        _ = ctrl_rpc.collision_sensitivity
    with pytest.raises(RuntimeError, match="get_tcp_offset"):
        _ = ctrl_rpc.tcp_offset

    # 3. XArmAPI with report disabled or non-rich report falls back to local values for report-only props
    xarm_no_report = SimpleNamespace(
        _arm=SimpleNamespace(_enable_report=False, _report_type="rich"),
        collision_sensitivity=0,
        is_collision_rebound=True,
        tcp_load=[9.0, [1.0, 1.0, 1.0]],
        gravity_direction=[1.0, 0.0, 0.0],
        tcp_offset=[9.0, 9.0, 9.0, 0.0, 0.0, 0.0],
        get_allow_approx_motion=lambda: (0, 1),
    )
    ctrl_fallback = ArmController.from_robot(
        "xarm6_1305",
        collision_sensitivity=3,
        collision_rebound=False,
        hardware_arm=xarm_no_report,
    )
    assert ctrl_fallback.get_collision_sensitivity() == (ERROR_NONE, 3)
    assert ctrl_fallback.get_collision_rebound() == (ERROR_NONE, 0)
    assert ctrl_fallback.get_tcp_load() == (ERROR_NONE, (0.0, [0.0, 0.0, 0.0]))
    assert ctrl_fallback.get_gravity_direction() == (ERROR_NONE, [0.0, 0.0, -1.0])
    np.testing.assert_allclose(ctrl_fallback.tcp_offset, np.zeros(6))
    # Direct RPC getter remains active even when socket report is disabled
    assert ctrl_fallback.get_allow_approx_motion() == (ERROR_NONE, 1)


def test_stale_rich_report_does_not_overwrite_sensitivity_rebound_or_clear_credits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ufactory.control.arm_controller as arm_ctrl_mod

    class _StaleRichReportArm:
        def __init__(self) -> None:
            self.collision_sensitivity = 1
            self.is_collision_rebound = False

        def set_collision_sensitivity(self, value: int, *, wait: bool = True) -> int:
            del value, wait
            # Mirrors XArmAPI 1.18.4: RPC succeeds before rich report refreshes (~100 ms later)
            return 0

        def set_collision_rebound(self, on: bool) -> list[int]:
            del on
            return [0]

    clock = [100.0]
    monkeypatch.setattr(arm_ctrl_mod.time, "monotonic", lambda: clock[0])

    hw = _StaleRichReportArm()
    ctrl = ArmController.from_robot("xarm6_1305", hardware_arm=hw)

    assert ctrl.set_collision_sensitivity(4) == ERROR_NONE
    assert ctrl.set_collision_rebound(True) == ERROR_NONE

    q = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    assert ctrl.dynamics is not None
    tau_bad = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6))
    tau_bad[0] += 16.0
    ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_bad, dt_s=0.02)
    credits_before = ctrl.collision_detector.credits[0]
    assert credits_before > 0.0

    # Immediate reads while rich report still holds stale values must preserve writes & credits
    clock[0] = 100.05
    assert ctrl.get_collision_sensitivity() == (ERROR_NONE, 4)
    assert ctrl.collision_sensitivity == 4
    assert ctrl.collision_detector.sensitivity == 4
    assert ctrl.collision_detector.credits[0] == pytest.approx(credits_before)
    assert ctrl.get_collision_rebound() == (ERROR_NONE, 1)
    assert ctrl.collision_rebound is True

    # Once rich report catches up, pending guard clears and future external changes sync
    hw.collision_sensitivity = 4
    hw.is_collision_rebound = True
    assert ctrl.get_collision_sensitivity() == (ERROR_NONE, 4)
    assert ctrl.get_collision_rebound() == (ERROR_NONE, 1)
    assert ctrl.collision_detector.credits[0] == pytest.approx(credits_before)

    hw.collision_sensitivity = 2
    hw.is_collision_rebound = False
    assert ctrl.get_collision_sensitivity() == (ERROR_NONE, 2)
    assert ctrl.collision_rebound is False

    # After settle window expires, stale/external hardware value takes effect again
    assert ctrl.set_collision_sensitivity(5) == ERROR_NONE
    assert ctrl.set_collision_rebound(True) == ERROR_NONE
    clock[0] += 0.6
    assert ctrl.get_collision_sensitivity() == (ERROR_NONE, 2)
    assert ctrl.get_collision_rebound() == (ERROR_NONE, 0)


def test_hardware_tcp_offset_freeze_guard_and_dynamics_sync_with_settle_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import ufactory.control.arm_controller as arm_ctrl_mod
    import ufactory.kinematics.tcp_offset as tcp_offset_mod

    class _SyncRichReportArm:
        def __init__(self) -> None:
            self.error_code = 2
            self.tcp_offset = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            self.tcp_load = [2.0, [10.0, -5.0, 25.0]]
            self.gravity_direction = [0.0, 1.0, 0.0]
            self.default_is_radian = True

        def set_tcp_offset(self, offset: list[float], *, is_radian: bool = True) -> int:
            del offset, is_radian
            return 0

        def set_tcp_load(self, weight: float, center_of_gravity: list[float]) -> int:
            del weight, center_of_gravity
            return 0

        def set_gravity_direction(self, direction: list[float]) -> int:
            del direction
            return 0

    clock = [100.0]
    sdk_ver = ["1.18.4"]
    monkeypatch.setattr(arm_ctrl_mod.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(tcp_offset_mod, "_installed_xarm_sdk_version", lambda: sdk_ver[0])

    hw = _SyncRichReportArm()
    ctrl_baseline = ArmController.from_robot("xarm6_1305")
    ctrl = ArmController.from_robot("xarm6_1305", hardware_arm=hw)
    q = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    g_default = ctrl_baseline.compute_gravity(q)

    # 1. SDK < 1.18.15 refuses frozen zero tcp_offset during error 1-17 without blocking
    with pytest.raises(RuntimeError, match="error code 2"):
        _ = ctrl.tcp_offset

    # SDK >= 1.18.15 permits read; once cleared on < 1.18.15, degrees convert and sync to chain
    sdk_ver[0] = "1.18.15"
    np.testing.assert_allclose(ctrl.tcp_offset, np.zeros(6))

    sdk_ver[0] = "1.18.4"
    hw.error_code = 0
    hw.default_is_radian = False
    hw.tcp_offset = [1.0, 2.0, 3.0, 90.0, 0.0, -90.0]
    np.testing.assert_allclose(ctrl.tcp_offset, [1.0, 2.0, 3.0, math.pi / 2, 0.0, -math.pi / 2])
    np.testing.assert_allclose(ctrl.chain.tcp_offset_mm_rpy, [1.0, 2.0, 3.0, math.pi / 2, 0.0, -math.pi / 2])

    # 2. Reading tcp_load / gravity_direction syncs self._dynamics and updates compute_gravity()
    assert ctrl.get_tcp_load() == (ERROR_NONE, (2.0, [10.0, -5.0, 25.0]))
    assert ctrl.get_gravity_direction() == (ERROR_NONE, [0.0, 1.0, 0.0])
    assert ctrl.dynamics is not None
    assert ctrl.dynamics.tcp_load.mass_kg == pytest.approx(2.0)
    np.testing.assert_allclose(ctrl.dynamics.tcp_load.com_m, [0.01, -0.005, 0.025])
    np.testing.assert_allclose(ctrl.dynamics.gravity_direction, [0.0, 1.0, 0.0])
    assert float(np.max(np.abs(ctrl.compute_gravity(q) - g_default))) > 1.0

    # 3. Writes enter 0.5s settle window so stale rich report does not overwrite local models
    hw.default_is_radian = True
    assert ctrl.set_tcp_load(3.5, [0.0, 0.0, 40.0]) == ERROR_NONE
    assert ctrl.set_gravity_direction([0.0, 0.0, -1.0]) == ERROR_NONE
    assert ctrl.set_tcp_offset([0.0, 0.0, 120.0, 0.0, 0.25, 0.0], is_radian=True) == ERROR_NONE

    clock[0] = 100.05
    assert ctrl.get_tcp_load() == (ERROR_NONE, (3.5, [0.0, 0.0, 40.0]))
    assert ctrl.get_gravity_direction() == (ERROR_NONE, [0.0, 0.0, -1.0])
    np.testing.assert_allclose(ctrl.tcp_offset, [0.0, 0.0, 120.0, 0.0, 0.25, 0.0])
    assert ctrl.dynamics.tcp_load.mass_kg == pytest.approx(3.5)
    np.testing.assert_allclose(ctrl.dynamics.gravity_direction, [0.0, 0.0, -1.0])
    np.testing.assert_allclose(ctrl.chain.tcp_offset_mm_rpy, [0.0, 0.0, 120.0, 0.0, 0.25, 0.0])

    # Rich report catching up clears guard; later external updates sync through
    hw.tcp_load = [3.5, [0.0, 0.0, 40.0]]
    hw.gravity_direction = [0.0, 0.0, -1.0]
    hw.tcp_offset = [0.0, 0.0, 120.0, 0.0, 0.25, 0.0]
    assert ctrl.get_tcp_load() == (ERROR_NONE, (3.5, [0.0, 0.0, 40.0]))
    assert ctrl.get_gravity_direction() == (ERROR_NONE, [0.0, 0.0, -1.0])
    np.testing.assert_allclose(ctrl.tcp_offset, [0.0, 0.0, 120.0, 0.0, 0.25, 0.0])

    hw.tcp_load = [1.0, [0.0, 0.0, 13.0]]
    hw.gravity_direction = [1.0, 0.0, 0.0]
    hw.tcp_offset = [0.0, 0.0, 80.0, 0.0, 0.0, 0.0]
    assert ctrl.get_tcp_load() == (ERROR_NONE, (1.0, [0.0, 0.0, 13.0]))
    assert ctrl.dynamics.tcp_load.mass_kg == pytest.approx(1.0)
    assert ctrl.get_gravity_direction() == (ERROR_NONE, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(ctrl.dynamics.gravity_direction, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(ctrl.tcp_offset, [0.0, 0.0, 80.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(ctrl.chain.tcp_offset_mm_rpy, [0.0, 0.0, 80.0, 0.0, 0.0, 0.0])

    # After settle window expires, stale/external hardware values take effect again
    assert ctrl.set_tcp_load(4.0, [0.0, 0.0, 50.0]) == ERROR_NONE
    clock[0] += 0.6
    assert ctrl.get_tcp_load() == (ERROR_NONE, (1.0, [0.0, 0.0, 13.0]))
    assert ctrl.dynamics.tcp_load.mass_kg == pytest.approx(1.0)

    # 4. Zero-norm uninitialized gravity_direction report does not raise and keeps valid local direction
    hw.gravity_direction = [0.0, 0.0, 0.0]
    assert ctrl.get_gravity_direction() == (ERROR_NONE, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(ctrl.dynamics.gravity_direction, [1.0, 0.0, 0.0])


def test_mark_latched_collision_rebounded_idempotency_and_reset() -> None:
    from dataclasses import replace

    from ufactory.control.collision_detection import CollisionCheckResult

    ctrl = ArmController.from_robot("xarm6_1305", collision_sensitivity=3, dynamics_profile="raw")
    assert ctrl.latched_collision_rebounded is False
    assert ctrl.mark_latched_collision_rebounded() is False

    q = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl.reset_state(q, qd)
    assert ctrl.dynamics is not None
    tau_bad = ctrl.dynamics.inverse_dynamics(q, qd, np.zeros(6))
    tau_bad[0] += 25.0

    def _trip() -> CollisionCheckResult:
        for _ in range(45):
            res = ctrl.check_collision_feedback(q, qd, tau_measured_nm=tau_bad, dt_s=0.004)
            if res.triggered:
                return res
        pytest.fail("expected C31 collision trigger")

    tripped = _trip()
    assert ctrl.latched_collision is tripped
    assert ctrl.latched_collision_rebounded is False

    other = replace(tripped)
    assert other is not tripped
    assert ctrl.mark_latched_collision_rebounded(other) is False
    assert ctrl.latched_collision_rebounded is False

    assert ctrl.mark_latched_collision_rebounded(tripped) is True
    assert ctrl.latched_collision_rebounded is True
    assert ctrl.mark_latched_collision_rebounded() is False

    assert ctrl.clean_error() == ERROR_NONE
    assert ctrl.latched_collision_rebounded is False

    tripped_again = _trip()
    assert tripped_again is not tripped
    assert ctrl.latched_collision_rebounded is False
    assert ctrl.mark_latched_collision_rebounded(tripped_again) is True
    assert ctrl.latched_collision_rebounded is True

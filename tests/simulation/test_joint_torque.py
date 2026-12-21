"""Unit and GPU closed-loop tests for firmware-aligned simulation joint torque readback."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ufactory.control import ERROR_INVALID_ARG, ERROR_NONE, ArmController
from ufactory.robots.runtime import get_robot_runtime_profile
from ufactory.simulation import (
    ArmJointTorqueAdapter,
    ArmJointTorqueConfig,
    JointTorqueReading,
    JointTorqueRegime,
    build_arm_torque_adapter,
    compute_sim_friction_model_nm,
    compute_sim_net_joint_torque_nm,
    compute_sim_net_joint_torque_torch,
)


class _DetachedArray:
    """Minimal tensor-like container exercising `.detach().cpu().numpy()` extraction without torch."""

    def __init__(self, data: np.ndarray) -> None:
        self._data = np.asarray(data, dtype=np.float32)

    def detach(self) -> _DetachedArray:
        return self

    def cpu(self) -> _DetachedArray:
        return self

    def numpy(self) -> np.ndarray:
        return self._data.copy()


class _FakeRobotEntity:
    """Minimal Genesis-like robot mock supporting 1D arrays or 2D batched tensor-like replies."""

    def __init__(
        self,
        dof: int,
        *,
        damping: np.ndarray | None = None,
        frictionloss: np.ndarray | None = None,
        batched: bool = False,
        expose_dynamics_getters: bool = True,
    ) -> None:
        self.dof = int(dof)
        self.q = np.zeros(self.dof, dtype=np.float64)
        self.qd = np.zeros(self.dof, dtype=np.float64)
        self.tau = np.zeros(self.dof, dtype=np.float64)
        self._damping = (
            np.zeros(self.dof, dtype=np.float64) if damping is None else np.asarray(damping, dtype=np.float64)
        )
        self._frictionloss = (
            np.zeros(self.dof, dtype=np.float64) if frictionloss is None else np.asarray(frictionloss, dtype=np.float64)
        )
        self._batched = bool(batched)
        if expose_dynamics_getters:
            self.get_dofs_damping = self._get_dofs_damping
            self.get_dofs_frictionloss = self._get_dofs_frictionloss

    def _pack(self, arr: np.ndarray) -> Any:
        vec = np.asarray(arr, dtype=np.float64).reshape(-1)
        if self._batched:
            return _DetachedArray(vec.reshape(1, -1))
        return vec.copy()

    def get_dofs_position(self, dof_idx: list[int]) -> Any:
        return self._pack(self.q[dof_idx])

    def get_dofs_velocity(self, dof_idx: list[int]) -> Any:
        return self._pack(self.qd[dof_idx])

    def get_dofs_control_force(self, dof_idx: list[int]) -> Any:
        return self._pack(self.tau[dof_idx])

    def _get_dofs_damping(self, dof_idx: list[int]) -> Any:
        return self._pack(self._damping[dof_idx])

    def _get_dofs_frictionloss(self, dof_idx: list[int]) -> Any:
        return self._pack(self._frictionloss[dof_idx])


def test_arm_controller_report_tau_or_i_contract() -> None:
    ctrl = ArmController.from_robot("xarm6_1305")
    assert ctrl.report_tau_or_i == 0
    assert ctrl.get_report_tau_or_i() == (ERROR_NONE, 0)

    assert ctrl.set_report_tau_or_i(1) == ERROR_NONE
    assert ctrl.report_tau_or_i == 1
    assert ctrl.get_report_tau_or_i() == (ERROR_NONE, 1)

    for bad in (True, False, -1, 2, 1.0, "1"):
        assert ctrl.set_report_tau_or_i(bad) == ERROR_INVALID_ARG  # type: ignore[arg-type]
    assert ctrl.report_tau_or_i == 1

    assert ctrl.set_report_tau_or_i(0) == ERROR_NONE
    assert ctrl.report_tau_or_i == 0

    class _HwArmWithGetter:
        def __init__(self) -> None:
            self.flag = 0
            self.fail_get = False

        def set_report_tau_or_i(self, val: int) -> int:
            self.flag = int(val)
            return 0

        def get_report_tau_or_i(self) -> tuple[int, int]:
            if self.fail_get:
                return (-6, 0)
            return (0, self.flag)

    hw = _HwArmWithGetter()
    hw_ctrl = ArmController.from_robot("xarm6_1305", hardware_arm=hw)
    assert hw_ctrl.set_report_tau_or_i(1) == ERROR_NONE
    assert hw.flag == 1
    assert hw_ctrl.get_report_tau_or_i() == (ERROR_NONE, 1)
    assert hw_ctrl.report_tau_or_i == 1

    hw.fail_get = True
    assert hw_ctrl.get_report_tau_or_i() == (-6, 1)
    with pytest.raises(RuntimeError, match="get_report_tau_or_i failed"):
        _ = hw_ctrl.report_tau_or_i

    class _HwArmRichOnly:
        connected = True
        state = 2
        is_report_current = 1

        def set_report_tau_or_i(self, val: int) -> int:
            self.is_report_current = int(val)
            return 0

    rich_hw = _HwArmRichOnly()
    rich_ctrl = ArmController.from_robot("xarm6_1305", hardware_arm=rich_hw)
    assert rich_ctrl.get_report_tau_or_i() == (ERROR_NONE, 1)
    assert rich_ctrl.set_report_tau_or_i(0) == ERROR_NONE
    assert rich_ctrl.get_report_tau_or_i() == (ERROR_NONE, 0)


def test_torque_config_and_adapter_validation() -> None:
    with pytest.raises(TypeError):
        ArmJointTorqueConfig(move_speed_rad_s=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ArmJointTorqueConfig(include_coulomb_friction=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ArmJointTorqueConfig(include_viscous_damping="yes")  # type: ignore[arg-type]
    for bad_cfg in (
        {"move_speed_rad_s": -0.01},
        {"friction_deadband_rad_s": -0.001},
        {"settle_time_s": -0.1},
        {"static_band_scale": -0.1},
        {"static_band_min_nm": -0.1},
        {"hysteresis_ratio": 0.0},
        {"hysteresis_ratio": 1.1},
        {"fluctuation_rate_nm_s": 0.0},
        {"static_band_nm": ()},
        {"static_band_nm": (-0.1, 0.2)},
    ):
        with pytest.raises(ValueError):
            ArmJointTorqueConfig(**bad_cfg)  # type: ignore[arg-type]

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    ctrl_no_dyn = ArmController(ctrl.chain, dynamics=None)
    robot = _FakeRobotEntity(6)

    with pytest.raises(ValueError, match="configured dynamics"):
        ArmJointTorqueAdapter(robot, list(range(6)), ctrl_no_dyn)

    ctrl_hw = ArmController.from_robot("xarm6_1305", hardware_arm=SimpleNamespace())
    with pytest.raises(ValueError, match="simulation-only"):
        ArmJointTorqueAdapter(robot, list(range(6)), ctrl_hw)

    for missing in ("get_dofs_position", "get_dofs_velocity", "get_dofs_control_force"):
        incomplete = SimpleNamespace(
            get_dofs_position=robot.get_dofs_position,
            get_dofs_velocity=robot.get_dofs_velocity,
            get_dofs_control_force=robot.get_dofs_control_force,
        )
        delattr(incomplete, missing)
        with pytest.raises(ValueError, match=missing):
            ArmJointTorqueAdapter(incomplete, list(range(6)), ctrl)

    with pytest.raises(ValueError, match="arm_dof_idx length"):
        ArmJointTorqueAdapter(robot, [0, 1, 2], ctrl)

    with pytest.raises(ValueError, match="static_band_nm length"):
        ArmJointTorqueAdapter(robot, list(range(6)), ctrl, ArmJointTorqueConfig(static_band_nm=(1.0, 2.0)))

    adapter = ArmJointTorqueAdapter(robot, list(range(6)), ctrl)
    with pytest.raises(TypeError, match="settled must be a bool"):
        adapter.reset(settled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="dt_s"):
        adapter.observe_step(dt_s=0.0)

    robot.tau[0] = np.nan
    with pytest.raises(RuntimeError, match="non-finite"):
        adapter.observe_step(dt_s=0.004)


def test_pure_sim_friction_and_net_torque_helpers() -> None:
    damping = np.array([1.0, 2.0, 0.5], dtype=np.float64)
    friction = np.array([4.0, 2.0, 1.0], dtype=np.float64)
    qd = np.array([0.0025, -0.02, 0.0], dtype=np.float64)
    drive = np.array([10.0, -5.0, 3.0], dtype=np.float64)

    expected_fric = np.array([1.0 * 0.0025 + 4.0 * 0.5, 2.0 * (-0.02) - 2.0, 0.0], dtype=np.float64)
    np.testing.assert_allclose(
        compute_sim_friction_model_nm(qd, damping_nm_s_per_rad=damping, frictionloss_nm=friction, deadband_rad_s=0.005),
        expected_fric,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        compute_sim_net_joint_torque_nm(
            drive, qd, damping_nm_s_per_rad=damping, frictionloss_nm=friction, deadband_rad_s=0.005
        ),
        drive - expected_fric,
        atol=1e-12,
    )

    zero_db_fric = compute_sim_friction_model_nm(
        qd, damping_nm_s_per_rad=damping, frictionloss_nm=friction, deadband_rad_s=0.0
    )
    np.testing.assert_allclose(zero_db_fric, damping * qd + friction * np.sign(qd), atol=1e-12)

    with pytest.raises(ValueError, match="shape mismatch"):
        compute_sim_friction_model_nm(qd[:2], damping_nm_s_per_rad=damping, frictionloss_nm=friction)
    with pytest.raises(ValueError, match="does not match friction shape"):
        compute_sim_net_joint_torque_nm(drive[:2], qd, damping_nm_s_per_rad=damping, frictionloss_nm=friction)


def test_compute_sim_net_joint_torque_torch_parity() -> None:
    torch = pytest.importorskip("torch")
    damping = np.array([1.0, 2.0, 0.5], dtype=np.float64)
    friction = np.array([4.0, 2.0, 1.0], dtype=np.float64)
    qd = np.array([0.0025, -0.02, 0.0], dtype=np.float64)
    drive = np.array([10.0, -5.0, 3.0], dtype=np.float64)
    qd_batch = np.vstack([qd, -2.0 * qd, np.array([0.5, -0.5, 0.001]), np.zeros(3)])
    drive_batch = np.vstack([drive, 0.5 * drive, np.array([12.0, -8.0, 4.0]), np.ones(3)])
    net_torch = compute_sim_net_joint_torque_torch(
        torch.as_tensor(drive_batch, dtype=torch.float32),
        torch.as_tensor(qd_batch, dtype=torch.float32),
        damping_nm_s_per_rad=damping,
        frictionloss_nm=friction,
        deadband_rad_s=0.005,
    )
    expected_batch = np.vstack(
        [
            compute_sim_net_joint_torque_nm(
                drive_batch[i],
                qd_batch[i],
                damping_nm_s_per_rad=damping,
                frictionloss_nm=friction,
                deadband_rad_s=0.005,
            )
            for i in range(4)
        ]
    )
    np.testing.assert_allclose(net_torch.detach().cpu().numpy(), expected_batch, atol=1e-5)

    net_torch_zero_db = compute_sim_net_joint_torque_torch(
        torch.as_tensor(drive_batch, dtype=torch.float32),
        torch.as_tensor(qd_batch, dtype=torch.float32),
        damping_nm_s_per_rad=damping,
        frictionloss_nm=friction,
        deadband_rad_s=0.0,
    )
    expected_zero_db = np.vstack(
        [
            compute_sim_net_joint_torque_nm(
                drive_batch[i],
                qd_batch[i],
                damping_nm_s_per_rad=damping,
                frictionloss_nm=friction,
                deadband_rad_s=0.0,
            )
            for i in range(4)
        ]
    )
    np.testing.assert_allclose(net_torch_zero_db.detach().cpu().numpy(), expected_zero_db, atol=1e-5)


def test_three_regime_switching_hysteresis_tcp_load_gravity_and_rtoi() -> None:
    ctrl_comp = ArmController.from_robot("xarm6_1305", dynamics_profile="compensated")
    ctrl_raw = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl_comp.dynamics is not None and ctrl_raw.dynamics is not None

    q = np.array([0.0, -0.5, -0.3, 0.1, 0.6, -0.2], dtype=np.float64)
    robot_comp = _FakeRobotEntity(
        6,
        damping=ctrl_comp.dynamics.damping,
        frictionloss=ctrl_comp.dynamics.frictionloss,
        batched=True,
    )
    robot_raw = _FakeRobotEntity(
        6,
        damping=ctrl_raw.dynamics.damping,
        frictionloss=ctrl_raw.dynamics.frictionloss,
        batched=True,
    )

    adapter = ArmJointTorqueAdapter(robot_raw, list(range(6)), ctrl_raw)
    robot_raw.q[:] = q
    robot_raw.qd[:] = 0.0
    g_nominal = ctrl_raw.compute_gravity(q)

    # 1. STEADY_GRAVITY inside static_band_nm masks internal drive offset and returns G_model.
    robot_raw.tau[:] = g_nominal + np.array([0.4, -0.8, 0.9, -0.3, 0.2, -0.1])
    reading = adapter.observe_step(dt_s=0.004)
    assert isinstance(reading, JointTorqueReading)
    assert reading.regimes == (JointTorqueRegime.STEADY_GRAVITY,) * 6
    np.testing.assert_allclose(reading.reported_torque_nm, g_nominal, atol=1e-12)
    assert adapter.last_reading is reading

    # 2. Live tcp_load & gravity_direction updates immediately track through STEADY_GRAVITY.
    assert ctrl_raw.set_tcp_load(0.82, [0.0, 0.0, 48.0]) == ERROR_NONE
    g_with_load = ctrl_raw.compute_gravity(q)
    assert np.max(np.abs(g_with_load - g_nominal)) > 1.0
    robot_raw.tau[:] = g_with_load + 0.1
    reading_load = adapter.observe_step(dt_s=0.004)
    assert reading_load.regimes == (JointTorqueRegime.STEADY_GRAVITY,) * 6
    np.testing.assert_allclose(reading_load.reported_torque_nm, g_with_load, atol=1e-12)

    assert ctrl_raw.set_gravity_direction([0.0, 0.0, 1.0]) == ERROR_NONE
    g_inverted = ctrl_raw.compute_gravity(q)
    robot_raw.tau[:] = g_inverted
    reading_inv = adapter.observe_step(dt_s=0.004)
    assert reading_inv.regimes == (JointTorqueRegime.STEADY_GRAVITY,) * 6
    np.testing.assert_allclose(reading_inv.reported_torque_nm, g_inverted, atol=1e-12)

    # Restore default load & gravity vector for clean regime tests.
    assert ctrl_raw.set_gravity_direction([0.0, 0.0, -1.0]) == ERROR_NONE
    assert ctrl_raw.set_tcp_load(0.0, [0.0, 0.0, 0.0]) == ERROR_NONE

    # 3. Per-joint DISTURBED_HOLD & hysteresis latch (default hysteresis_ratio = 0.85).
    band2 = float(adapter.static_band_nm[2])
    robot_raw.tau[:] = g_nominal.copy()
    robot_raw.tau[2] = g_nominal[2] + band2 + 0.25
    disturbed = adapter.observe_step(dt_s=0.004)
    assert disturbed.regimes[2] is JointTorqueRegime.DISTURBED_HOLD
    for other in (0, 1, 3, 4, 5):
        assert disturbed.regimes[other] is JointTorqueRegime.STEADY_GRAVITY
    assert disturbed.reported_torque_nm[2] == pytest.approx(robot_raw.tau[2], abs=1e-5)

    # Remains DISTURBED_HOLD inside (hysteresis_ratio * band, band]
    robot_raw.tau[2] = g_nominal[2] + band2 * 0.92
    latched = adapter.observe_step(dt_s=0.004)
    assert latched.regimes[2] is JointTorqueRegime.DISTURBED_HOLD

    # Recovers to STEADY_GRAVITY once <= hysteresis_ratio * band
    g_nominal_f32q = ctrl_raw.compute_gravity(q.astype(np.float32))
    robot_raw.tau[2] = g_nominal[2] + band2 * 0.80
    recovered = adapter.observe_step(dt_s=0.004)
    assert recovered.regimes[2] is JointTorqueRegime.STEADY_GRAVITY
    assert recovered.reported_torque_nm[2] == pytest.approx(g_nominal_f32q[2], abs=1e-12)

    # 4. fluctuation_rate_nm_s triggers DISTURBED_HOLD even inside static_band_nm.
    rate_adapter = ArmJointTorqueAdapter(
        robot_raw,
        list(range(6)),
        ctrl_raw,
        ArmJointTorqueConfig(fluctuation_rate_nm_s=25.0),
    )
    robot_raw.tau[:] = g_nominal.copy()
    assert rate_adapter.observe_step(dt_s=0.004).regimes[0] is JointTorqueRegime.STEADY_GRAVITY
    robot_raw.tau[0] = g_nominal[0] + 0.5  # |delta|/dt = 125 Nm/s > 25 Nm/s while 0.5 < static_band_nm[0]
    assert rate_adapter.observe_step(dt_s=0.004).regimes[0] is JointTorqueRegime.DISTURBED_HOLD

    # 5. MOVING regime: compensated vs raw report identical physical net torque.
    qd_move = np.array([0.35, -0.25, 0.4, 0.0, 0.15, 0.0], dtype=np.float64)
    physical_net = g_nominal + np.array([2.2, -3.5, 1.8, 0.0, -0.9, 0.0])
    fric_comp = compute_sim_friction_model_nm(
        qd_move,
        damping_nm_s_per_rad=ctrl_comp.dynamics.damping,
        frictionloss_nm=ctrl_comp.dynamics.frictionloss,
    )
    fric_raw = compute_sim_friction_model_nm(
        qd_move,
        damping_nm_s_per_rad=ctrl_raw.dynamics.damping,
        frictionloss_nm=ctrl_raw.dynamics.frictionloss,
    )
    robot_comp.q[:] = q
    robot_comp.qd[:] = qd_move
    robot_comp.tau[:] = physical_net + fric_comp
    robot_raw.q[:] = q
    robot_raw.qd[:] = qd_move
    robot_raw.tau[:] = physical_net + fric_raw

    adapter_comp = ArmJointTorqueAdapter(robot_comp, list(range(6)), ctrl_comp)
    r_comp = adapter_comp.observe_step(dt_s=0.004)
    r_raw = adapter.observe_step(dt_s=0.004)
    for j in (0, 1, 2, 4):
        assert r_comp.regimes[j] is JointTorqueRegime.MOVING
        assert r_raw.regimes[j] is JointTorqueRegime.MOVING
    for j in (3, 5):
        assert r_comp.regimes[j] is JointTorqueRegime.STEADY_GRAVITY
        assert r_raw.regimes[j] is JointTorqueRegime.STEADY_GRAVITY
    np.testing.assert_allclose(r_comp.reported_torque_nm, r_raw.reported_torque_nm, atol=1e-5)
    np.testing.assert_allclose(r_raw.reported_torque_nm[[0, 1, 2, 4]], physical_net[[0, 1, 2, 4]], atol=1e-5)

    # 6. Optional settle_time_s post-stop dwell keeps MOVING briefly after stop.
    dwell_adapter = ArmJointTorqueAdapter(
        robot_raw,
        list(range(6)),
        ctrl_raw,
        ArmJointTorqueConfig(settle_time_s=0.012),
    )
    robot_raw.qd[:] = 0.0
    dwell_adapter.reset(settled=False)
    robot_raw.tau[:] = g_nominal + 1.0
    assert dwell_adapter.observe_step(dt_s=0.004).regimes[0] is JointTorqueRegime.MOVING
    assert dwell_adapter.observe_step(dt_s=0.004).regimes[0] is JointTorqueRegime.MOVING
    assert dwell_adapter.observe_step(dt_s=0.004).regimes[0] is JointTorqueRegime.MOVING
    assert dwell_adapter.observe_step(dt_s=0.004).regimes[0] is JointTorqueRegime.STEADY_GRAVITY

    # 7. Uncalibrated zero static band reports physical net torque during stationary hold.
    for cfg in (
        ArmJointTorqueConfig(static_band_nm=(0.0,) * 6),
        ArmJointTorqueConfig(static_band_scale=0.0),
    ):
        uncal = ArmJointTorqueAdapter(robot_raw, list(range(6)), ctrl_raw, cfg)
        robot_raw.tau[:] = g_nominal + 0.08
        uncal_r = uncal.observe_step(dt_s=0.004)
        assert uncal_r.regimes == (JointTorqueRegime.DISTURBED_HOLD,) * 6
        np.testing.assert_allclose(uncal_r.reported_torque_nm, robot_raw.tau, atol=1e-5)

    # 8. report_tau_or_i = 1: reported_value is current (A), get_joints_torque() remains Nm.
    assert ctrl_raw.set_report_tau_or_i(1) == ERROR_NONE
    robot_raw.qd[:] = 0.0
    robot_raw.tau[:] = g_nominal + 0.5
    cur_r = adapter.observe_step(dt_s=0.004)
    assert cur_r.report_tau_or_i == 1
    np.testing.assert_allclose(cur_r.reported_value, ctrl_raw.dynamics.torques_to_currents(robot_raw.tau), atol=1e-5)
    np.testing.assert_allclose(cur_r.reported_torque_nm, g_nominal, atol=1e-12)
    code, rpc_torques = adapter.get_joints_torque(dt_s=0.004)
    assert code == ERROR_NONE
    np.testing.assert_allclose(rpc_torques, g_nominal, atol=1e-12)


def test_five_robot_static_band_and_empirical_summary() -> None:
    robot_keys = ("lite6", "xarm5_1305", "xarm6_1305", "xarm7_1305", "uf850")
    for key in robot_keys:
        runtime = get_robot_runtime_profile(key)
        raw_fl = np.asarray(runtime.arm.dynamics.raw.frictionloss, dtype=np.float64)
        ctrl = ArmController.from_robot(key, dynamics_profile="compensated")
        assert ctrl.dynamics is not None
        fake_robot = _FakeRobotEntity(ctrl.dof, damping=ctrl.dynamics.damping, frictionloss=ctrl.dynamics.frictionloss)
        adapter = ArmJointTorqueAdapter(fake_robot, list(range(ctrl.dof)), ctrl)
        expected_band = np.maximum(1.5 * raw_fl, 0.05)
        np.testing.assert_allclose(adapter.static_band_nm, expected_band, atol=1e-12)


def test_traj_scene_context_get_joints_torque_delegates_and_falls_back() -> None:
    pytest.importorskip("genesis")
    from ufactory.trajectory.scene import TrajSceneContext

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="compensated")
    assert ctrl.dynamics is not None
    q = np.array([0.0, -0.4, -0.3, 0.0, 0.5, 0.0], dtype=np.float64)
    robot = _FakeRobotEntity(6, damping=ctrl.dynamics.damping, frictionloss=ctrl.dynamics.frictionloss)
    robot.q[:] = q
    robot.tau[:] = ctrl.compute_gravity(q) + 0.1
    adapter = ArmJointTorqueAdapter(robot, list(range(6)), ctrl)

    def _make_ctx(*, arm_controller: Any = None, arm_torque_adapter: Any = None) -> TrajSceneContext:
        return TrajSceneContext(
            scene=SimpleNamespace(),
            robot=robot,
            obj=None,
            target_marker=None,
            ik_link=SimpleNamespace(),
            left_finger=None,
            right_finger=None,
            arm_dof_idx=list(range(6)),
            gripper_dof_idx=[],
            all_gripper_dof_idx=[],
            down_quat=np.array([1.0, 0.0, 0.0, 0.0]),
            home_qpos=q.copy(),
            base_pos_world=(0.0, 0.0, 0.0),
            visual_model=None,
            finger_z_offset=0.0,
            finger_y_gap=0.0,
            grasp_link6_z=0.0,
            pre_grasp_link6_z=0.0,
            lift_link6_z=0.0,
            arm_controller=arm_controller,
            arm_torque_adapter=arm_torque_adapter,
        )

    ctx_with_adapter = _make_ctx(arm_controller=ctrl, arm_torque_adapter=adapter)
    code, torques = ctx_with_adapter.get_joints_torque(dt_s=0.004)
    assert code == ERROR_NONE
    np.testing.assert_allclose(torques, ctrl.compute_gravity(q), atol=1e-12)

    ctx_fallback = _make_ctx(arm_controller=ctrl, arm_torque_adapter=None)
    code_fb, torques_fb = ctx_fallback.get_joints_torque()
    assert code_fb == ERROR_NONE
    np.testing.assert_allclose(torques_fb, ctrl.get_joints_torque()[1], atol=1e-12)

    ctx_empty = _make_ctx(arm_controller=None, arm_torque_adapter=None)
    with pytest.raises(RuntimeError, match="neither arm_torque_adapter nor arm_controller"):
        ctx_empty.get_joints_torque()


def _setup_xarm6_genesis_scene(
    gs: Any,
    *,
    dynamics_profile: str,
    q_init: np.ndarray,
    dt_s: float = 0.004,
    substeps: int = 2,
    obstacle_pos: tuple[float, float, float] | None = None,
    obstacle_size: tuple[float, float, float] = (0.12, 0.08, 0.25),
) -> tuple[Any, Any, list[int], Any, ArmController, ArmJointTorqueAdapter]:
    from ufactory.robots.paths import robot_urdf
    from ufactory.simulation import JointServoDrive, make_rigid_options, reset_arm_servo

    urdf_path = robot_urdf("xarm6")
    runtime = get_robot_runtime_profile("xarm6_1305")
    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=dt_s, substeps=substeps),
        rigid_options=make_rigid_options(gs),
        show_viewer=False,
    )
    scene.add_entity(gs.morphs.Plane())
    robot = scene.add_entity(
        gs.morphs.URDF(
            file=str(urdf_path),
            pos=(0.0, 0.0, 0.0),
            fixed=True,
            default_armature=0.0,
        )
    )
    if obstacle_pos is not None:
        scene.add_entity(
            gs.morphs.Box(
                size=obstacle_size,
                pos=obstacle_pos,
                fixed=True,
            )
        )
    scene.build(n_envs=1)
    dof_idx = [robot.get_joint(name).dofs_idx_local[0] for name in runtime.arm.joint_names]
    JointServoDrive.configure_entity(
        robot,
        dof_idx,
        runtime_profile=runtime,
        dynamics_profile=dynamics_profile,
    )
    servo = JointServoDrive.from_runtime_profile(
        runtime,
        enable_delay=False,
        enable_integral=True,
        integral_time_s=0.08,
        num_envs=1,
        device=gs.device,
        dtype=gs.tc_float,
    )
    ctrl = ArmController.from_robot(
        "xarm6_1305",
        urdf_path=urdf_path,
        dynamics_profile=dynamics_profile,
        check_torque_limits=False,
    )
    robot.set_dofs_position(q_init.astype(np.float32), dof_idx)
    robot.set_dofs_velocity(np.zeros(6, dtype=np.float32), dof_idx)
    reset_arm_servo(servo, q_init, arm_controller=ctrl, seed_gravity_integral=True)
    adapter = ArmJointTorqueAdapter(robot, dof_idx, ctrl)
    return scene, robot, dof_idx, servo, ctrl, adapter


@pytest.mark.gpu
def test_genesis_torque_adapter_compensated_vs_raw_and_tcp_load() -> None:
    gs = pytest.importorskip("genesis")
    from ufactory.control.lspb import joint_lspb_trajectory
    from ufactory.simulation import GenesisRuntimeManager, step_arm_servo

    dt_s = 0.004
    q0 = np.array([0.0, -0.5, -0.3, 0.0, 0.8, 0.0], dtype=np.float64)
    q1 = np.array([0.45, -0.15, -0.55, 0.25, 0.55, -0.25], dtype=np.float64)
    q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(q0, q1, rate=1.0 / dt_s, v_max=0.6, a_max=3.0)
    hold_steps = 150
    zero_qd = np.zeros(6, dtype=np.float64)

    traces: dict[str, dict[str, Any]] = {}
    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        for profile in ("compensated", "raw"):
            scene, robot, dof_idx, servo, ctrl, adapter = _setup_xarm6_genesis_scene(
                gs,
                dynamics_profile=profile,
                q_init=q0,
                dt_s=dt_s,
                substeps=2,
            )
            move_readings: list[JointTorqueReading] = []
            hold_readings: list[JointTorqueReading] = []
            qd_hist: list[np.ndarray] = []
            for k in range(n_steps):
                step_arm_servo(
                    robot,
                    dof_idx,
                    q_traj[k],
                    dt_s=dt_s,
                    arm_servo=servo,
                    target_qd=qd_traj[k],
                    arm_controller=ctrl,
                )
                scene.step()
                move_readings.append(adapter.observe_step(dt_s=dt_s))
                qd_hist.append(robot.get_dofs_velocity(dof_idx).detach().cpu().numpy().reshape(-1).astype(np.float64))

            for _ in range(hold_steps):
                step_arm_servo(robot, dof_idx, q1, dt_s=dt_s, arm_servo=servo, target_qd=zero_qd, arm_controller=ctrl)
                scene.step()
                hold_readings.append(adapter.observe_step(dt_s=dt_s))

            traces[profile] = {
                "move_readings": move_readings,
                "hold_readings": hold_readings,
                "qd_hist": qd_hist,
                "ctrl": ctrl,
                "adapter": adapter,
                "scene": scene,
                "robot": robot,
                "dof_idx": dof_idx,
                "servo": servo,
            }

        # Active mid-motion phase: MOVING regime reported net torques match across profiles
        # even while raw drive_torque includes dry friction (~3-4.5 Nm on J0..J2).
        mid_start = n_steps // 4
        mid_end = (3 * n_steps) // 4
        comp_rep = np.array([r.reported_torque_nm for r in traces["compensated"]["move_readings"][mid_start:mid_end]])
        raw_rep = np.array([r.reported_torque_nm for r in traces["raw"]["move_readings"][mid_start:mid_end]])
        comp_drv = np.array([r.drive_torque_nm for r in traces["compensated"]["move_readings"][mid_start:mid_end]])
        raw_drv = np.array([r.drive_torque_nm for r in traces["raw"]["move_readings"][mid_start:mid_end]])
        assert traces["raw"]["move_readings"][n_steps // 2].regimes[0] is JointTorqueRegime.MOVING
        assert float(np.mean(np.abs(raw_drv[:, 0] - comp_drv[:, 0]))) > 2.5
        assert float(np.mean(np.abs(raw_rep[:, :3] - comp_rep[:, :3]))) < 1.5

        # Late post-stop hold phase (last 50 ticks = 0.2 s): both settle to STEADY_GRAVITY == G_model(q).
        for profile in ("compensated", "raw"):
            for r in traces[profile]["hold_readings"][-50:]:
                assert r.regimes == (JointTorqueRegime.STEADY_GRAVITY,) * 6
                np.testing.assert_allclose(r.reported_torque_nm, r.model_gravity_nm, atol=1e-6)

        # Live set_tcp_load changes STEADY_GRAVITY output immediately when within static band,
        # and triggers DISTURBED_HOLD when an unmodeled 3 kg payload mismatch exceeds static band.
        raw_t = traces["raw"]
        ctrl_raw = raw_t["ctrl"]
        adapter_raw = raw_t["adapter"]
        assert ctrl_raw.set_tcp_load(0.82, [0.0, 0.0, 48.0]) == ERROR_NONE
        step_arm_servo(
            raw_t["robot"],
            raw_t["dof_idx"],
            q1,
            dt_s=dt_s,
            arm_servo=raw_t["servo"],
            target_qd=zero_qd,
            arm_controller=ctrl_raw,
        )
        raw_t["scene"].step()
        r_g2 = adapter_raw.observe_step(dt_s=dt_s)
        last_zero_g = traces["raw"]["hold_readings"][-1].model_gravity_nm
        delta_g = np.abs(r_g2.model_gravity_nm - last_zero_g)
        load_sensitive = [j for j in range(6) if delta_g[j] > 0.5]
        assert {1, 2} <= set(load_sensitive), (
            f"expected shoulder/elbow joints J2/J3 to be load-sensitive, got delta_g={delta_g}"
        )
        steady_sensitive = [j for j in load_sensitive if r_g2.regimes[j] is JointTorqueRegime.STEADY_GRAVITY]
        assert steady_sensitive, (
            f"expected at least one load-sensitive joint in {load_sensitive} to stay in STEADY_GRAVITY, "
            f"got {r_g2.regimes}"
        )
        for j in load_sensitive:
            if r_g2.regimes[j] is JointTorqueRegime.STEADY_GRAVITY:
                assert abs(r_g2.net_torque_nm[j] - r_g2.model_gravity_nm[j]) <= adapter_raw.static_band_nm[j] + 1e-6
                assert r_g2.reported_torque_nm[j] == pytest.approx(r_g2.model_gravity_nm[j], abs=1e-6)
                assert abs(r_g2.reported_torque_nm[j] - last_zero_g[j]) > 0.5
            else:
                assert r_g2.regimes[j] is JointTorqueRegime.DISTURBED_HOLD
                assert abs(r_g2.net_torque_nm[j] - r_g2.model_gravity_nm[j]) > adapter_raw.static_band_nm[j] - 1e-6
                assert r_g2.reported_torque_nm[j] == pytest.approx(r_g2.net_torque_nm[j], abs=1e-6)

        assert ctrl_raw.set_tcp_load(3.0, [0.0, 0.0, 21.0]) == ERROR_NONE
        step_arm_servo(
            raw_t["robot"],
            raw_t["dof_idx"],
            q1,
            dt_s=dt_s,
            arm_servo=raw_t["servo"],
            target_qd=zero_qd,
            arm_controller=ctrl_raw,
        )
        raw_t["scene"].step()
        r_mismatch = adapter_raw.observe_step(dt_s=dt_s)
        assert JointTorqueRegime.DISTURBED_HOLD in r_mismatch.regimes
        for j, reg in enumerate(r_mismatch.regimes):
            if reg is JointTorqueRegime.DISTURBED_HOLD:
                assert r_mismatch.reported_torque_nm[j] == pytest.approx(r_mismatch.net_torque_nm[j], abs=1e-6)


@pytest.mark.gpu
def test_genesis_torque_adapter_obstacle_contact_disturbed_hold() -> None:
    gs = pytest.importorskip("genesis")
    from ufactory.control.lspb import joint_lspb_trajectory
    from ufactory.robots.paths import robot_urdf
    from ufactory.simulation import GenesisRuntimeManager, step_arm_servo

    dt_s = 0.004
    q_start = np.array([0.0, 0.35, -0.55, 0.0, 0.2, 0.0], dtype=np.float64)
    ctrl_probe = ArmController.from_robot("xarm6_1305", urdf_path=robot_urdf("xarm6"))
    q_hit = q_start.copy()
    q_hit[0] = 0.45
    ee_hit = ctrl_probe.chain.forward_matrix(q_hit, include_tcp=False)[:3, 3]
    obstacle_pos = (float(ee_hit[0]), float(ee_hit[1]), float(ee_hit[2]))

    q_target = q_start.copy()
    q_target[0] = 0.85
    q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(
        q_start, q_target, rate=1.0 / dt_s, v_max=0.6, a_max=4.0
    )

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene, robot, dof_idx, servo, ctrl, adapter = _setup_xarm6_genesis_scene(
            gs,
            dynamics_profile="raw",
            q_init=q_start,
            dt_s=dt_s,
            substeps=2,
            obstacle_pos=obstacle_pos,
            obstacle_size=(0.12, 0.08, 0.25),
        )
        contact_q: np.ndarray | None = None
        for k in range(n_steps):
            step_arm_servo(
                robot,
                dof_idx,
                q_traj[k],
                dt_s=dt_s,
                arm_servo=servo,
                target_qd=qd_traj[k],
                arm_controller=ctrl,
            )
            scene.step()
            tau = robot.get_dofs_control_force(dof_idx).detach().cpu().numpy().reshape(-1).astype(np.float64)
            if abs(float(tau[0])) > 18.0:
                contact_q = q_traj[k].copy()
                break
        assert contact_q is not None

        # Hold compressed against the fixed obstacle: |qd[0]| <= 0.01 rad/s while contact torque stays high.
        zero_qd = np.zeros(6, dtype=np.float64)
        for _ in range(40):
            step_arm_servo(
                robot,
                dof_idx,
                contact_q,
                dt_s=dt_s,
                arm_servo=servo,
                target_qd=zero_qd,
                arm_controller=ctrl,
            )
            scene.step()
            reading = adapter.observe_step(dt_s=dt_s)

        assert reading.regimes[0] is JointTorqueRegime.DISTURBED_HOLD
        assert abs(float(reading.reported_torque_nm[0] - reading.model_gravity_nm[0])) > float(
            adapter.static_band_nm[0]
        )
        code, rpc_torques = adapter.get_joints_torque(dt_s=dt_s)
        assert code == ERROR_NONE
        assert abs(float(rpc_torques[0] - reading.model_gravity_nm[0])) > float(adapter.static_band_nm[0])


def test_build_arm_torque_adapter_and_rebind_and_packaging_wiring(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("genesis")

    from ufactory.config import load_runtime_config
    from ufactory.manipulation.packaging import simulation as pkg_sim
    from ufactory.manipulation.packaging.scene import make_layout
    from ufactory.trajectory.scene import TrajSceneContext

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="compensated")
    rebound_ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="compensated")
    assert ctrl.dynamics is not None and rebound_ctrl.dynamics is not None
    q = np.array([0.0, -0.4, -0.3, 0.0, 0.5, 0.0], dtype=np.float64)
    robot = _FakeRobotEntity(6, damping=ctrl.dynamics.damping, frictionloss=ctrl.dynamics.frictionloss)
    robot.q[:] = q
    robot.tau[:] = ctrl.compute_gravity(q) + 0.1

    assert build_arm_torque_adapter(robot, list(range(6)), None) is None
    assert build_arm_torque_adapter(robot, list(range(6)), SimpleNamespace(dynamics=None)) is None
    assert build_arm_torque_adapter(SimpleNamespace(), list(range(6)), ctrl) is None
    built = build_arm_torque_adapter(robot, list(range(6)), ctrl)
    assert isinstance(built, ArmJointTorqueAdapter)

    ctx = TrajSceneContext(
        scene=SimpleNamespace(),
        robot=robot,
        obj=None,
        target_marker=None,
        ik_link=SimpleNamespace(),
        left_finger=None,
        right_finger=None,
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[],
        all_gripper_dof_idx=[],
        down_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        home_qpos=q.copy(),
        base_pos_world=(0.0, 0.0, 0.0),
        visual_model="glb",
        finger_z_offset=0.0,
        finger_y_gap=0.0,
        grasp_link6_z=0.0,
        pre_grasp_link6_z=0.0,
        lift_link6_z=0.0,
        arm_controller=ctrl,
        arm_torque_adapter=built,
    )
    ctx.rebind_arm_controller(rebound_ctrl)
    assert ctx.arm_controller is rebound_ctrl
    assert ctx.arm_torque_adapter is not None
    assert ctx.arm_torque_adapter.arm_controller is rebound_ctrl
    rebound_ctrl.set_report_tau_or_i(1)
    assert ctx.arm_torque_adapter.observe_step(dt_s=0.004).report_tau_or_i == 1

    # Packaging wiring: trajectory_context exposes arm_torque_adapter and prepare_packaging_cycle resets it.
    class _FakeFinger:
        def get_pos(self):
            return torch.zeros((1, 3), dtype=torch.float32)

    class _FakeGripperRobot(_FakeRobotEntity):
        def control_dofs_position(self, *_args, **_kwargs) -> None:
            return None

        def control_dofs_force(self, *_args, **_kwargs) -> None:
            return None

    class _FakeScene:
        def step(self) -> None:
            return None

    class _FakeBlock:
        def set_pos(self, *_args, **_kwargs) -> None:
            return None

        def set_quat(self, *_args, **_kwargs) -> None:
            return None

    cfg = load_runtime_config("xarm6", task="packaging_showcase")
    layout = make_layout(runtime_config=cfg)
    pkg_robot = _FakeGripperRobot(
        7, damping=np.r_[ctrl.dynamics.damping, 0.0], frictionloss=np.r_[ctrl.dynamics.frictionloss, 0.0]
    )
    pkg_robot.q[:6] = q
    pkg_robot.tau[:6] = ctrl.compute_gravity(q) + np.array([15.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    pkg_adapter = build_arm_torque_adapter(pkg_robot, list(range(6)), ctrl)
    assert pkg_adapter is not None
    pkg_adapter.observe_step(dt_s=0.004)
    assert pkg_adapter.last_reading is not None

    showcase_ctx = pkg_sim.ShowcaseRobotCtx(
        ik_link=SimpleNamespace(),
        left_finger=_FakeFinger(),
        right_finger=_FakeFinger(),
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[6],
        all_gripper_dof_idx=[6],
        down_quat=np.array([1.0, 0.0, 0.0, 0.0]),
        home_pos=[0.0, 0.0, 0.0],
        home_qpos_saved=torch.zeros((1, 7), dtype=torch.float32),
        arm_controller=ctrl,
        arm_torque_adapter=pkg_adapter,
    )
    monkeypatch.setitem(pkg_sim.__dict__, "gs", SimpleNamespace(device="cpu", tc_float=torch.float32))
    monkeypatch.setattr(pkg_sim, "hold_robot_home", lambda *_args, **_kwargs: None)
    pkg_sim.prepare_packaging_cycle(_FakeScene(), pkg_robot, _FakeBlock(), layout, showcase_ctx)
    assert pkg_adapter.last_reading is None
    traj_ctx = pkg_sim.trajectory_context(_FakeScene(), pkg_robot, _FakeBlock(), layout, showcase_ctx, cfg)
    assert traj_ctx.arm_torque_adapter is pkg_adapter
    code_pkg, pkg_torques = traj_ctx.get_joints_torque(dt_s=0.004)
    assert code_pkg == ERROR_NONE
    assert pkg_adapter.last_reading is not None
    assert pkg_adapter.last_reading.regimes[0] is JointTorqueRegime.DISTURBED_HOLD
    assert pkg_torques[0] == pytest.approx(pkg_robot.tau[0], abs=1e-4)


def test_build_arm_torque_adapter_contracts() -> None:
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="compensated")
    assert ctrl.dynamics is not None
    robot = _FakeRobotEntity(6, damping=ctrl.dynamics.damping, frictionloss=ctrl.dynamics.frictionloss)
    assert build_arm_torque_adapter(robot, list(range(6)), None) is None
    assert build_arm_torque_adapter(robot, list(range(6)), SimpleNamespace(dynamics=None)) is None
    assert (
        build_arm_torque_adapter(
            robot,
            list(range(6)),
            SimpleNamespace(dynamics=ctrl.dynamics, has_hardware_arm=True),
        )
        is None
    )
    assert build_arm_torque_adapter(SimpleNamespace(), list(range(6)), ctrl) is None
    assert isinstance(build_arm_torque_adapter(robot, list(range(6)), ctrl), ArmJointTorqueAdapter)


def test_joint_torque_adapter_edge_branches() -> None:
    class _CpuOnlyArray:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float64)

        def cpu(self) -> _CpuOnlyArray:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr.copy()

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl.dynamics is not None
    q = np.array([0.0, -0.4, -0.3, 0.0, 0.5, 0.0], dtype=np.float64)
    g_nom = ctrl.compute_gravity(q)

    # 1. Missing dynamics getters + _CpuOnlyArray (.cpu().numpy() without .detach())
    no_getter_robot = _FakeRobotEntity(6, expose_dynamics_getters=False)
    no_getter_robot.get_dofs_position = lambda idx: _CpuOnlyArray(q[idx])  # type: ignore[method-assign]
    no_getter_robot.get_dofs_velocity = lambda idx: _CpuOnlyArray(np.zeros(len(idx)))  # type: ignore[method-assign]
    no_getter_robot.get_dofs_control_force = lambda idx: _CpuOnlyArray(g_nom[idx])  # type: ignore[method-assign]
    ad_fb = ArmJointTorqueAdapter(no_getter_robot, list(range(6)), ctrl)
    np.testing.assert_allclose(ad_fb.entity_damping, ctrl.dynamics.damping)
    np.testing.assert_allclose(ad_fb.entity_frictionloss, ctrl.dynamics.frictionloss)
    r_fb = ad_fb.observe_step(dt_s=None)  # uses 1 / control_rate_hz
    np.testing.assert_allclose(r_fb.reported_torque_nm, g_nom, atol=1e-12)

    # 2. Raising / NaN dynamics getters fall back to controller dynamics
    broken_robot = _FakeRobotEntity(6, expose_dynamics_getters=True)
    broken_robot.get_dofs_damping = lambda _idx: (_ for _ in ()).throw(RuntimeError("boom"))  # type: ignore[method-assign]
    broken_robot.get_dofs_frictionloss = lambda idx: np.full(len(idx), np.nan)  # type: ignore[method-assign]
    ad_broken = ArmJointTorqueAdapter(broken_robot, list(range(6)), ctrl)
    np.testing.assert_allclose(ad_broken.entity_damping, ctrl.dynamics.damping)
    np.testing.assert_allclose(ad_broken.entity_frictionloss, ctrl.dynamics.frictionloss)

    # 3. Explicit include_viscous_damping=False and include_coulomb_friction=False + config property
    cfg_zero = ArmJointTorqueConfig(include_viscous_damping=False, include_coulomb_friction=False)
    ad_zero = ArmJointTorqueAdapter(no_getter_robot, list(range(6)), ctrl, cfg_zero)
    assert ad_zero.config is cfg_zero
    np.testing.assert_allclose(ad_zero.entity_damping, np.zeros(6))
    np.testing.assert_allclose(ad_zero.entity_frictionloss, np.zeros(6))

    # 4. Wrong-length robot vector raises ValueError
    short_robot = _FakeRobotEntity(6, expose_dynamics_getters=False)
    short_robot.get_dofs_position = lambda _idx: np.zeros(3)  # type: ignore[method-assign]
    ad_short = ArmJointTorqueAdapter(short_robot, list(range(6)), ctrl)
    with pytest.raises(ValueError, match="expected length 6"):
        ad_short.observe_step(dt_s=0.004)

    # 5. report_tau_or_i=1 without kt_output_nm_per_a raises RuntimeError
    from dataclasses import replace

    ctrl_no_kt = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl_no_kt.dynamics is not None
    ctrl_no_kt._dynamics = replace(ctrl_no_kt.dynamics, kt_output_nm_per_a=None)  # type: ignore[assignment]
    assert ctrl_no_kt.set_report_tau_or_i(1) == ERROR_NONE
    ad_no_kt = ArmJointTorqueAdapter(no_getter_robot, list(range(6)), ctrl_no_kt)
    with pytest.raises(RuntimeError, match="kt_output_nm_per_a"):
        ad_no_kt.observe_step(dt_s=0.004)

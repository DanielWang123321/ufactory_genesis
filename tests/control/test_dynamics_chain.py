"""Unit and MuJoCo parity tests for ArmDynamicsChain, analytical LSPB, and ArmController dynamics/overload."""

from __future__ import annotations

import numpy as np
import pytest

from ufactory.control import (
    ERROR_INVALID_ARG,
    ERROR_INVALID_MODE,
    ERROR_NONE,
    ERROR_OVERLOAD,
    MODE_POSITION,
    MODE_SERVO,
    STANDARD_GRAVITY_M_S2,
    STATE_READY,
    STATE_STOP,
    ArmController,
    ArmDynamicsChain,
    BodyInertia,
    TcpLoad,
    combine_body_inertias,
    load_dynamics_chain,
)
from ufactory.control.kinematics_chain import CalibratedKinematicsChain
from ufactory.control.solvers import solve_exact_ik
from ufactory.dynamics.calibration import DynamicsCalibration, JointDynamicsOverride
from ufactory.robots import robot_urdf
from ufactory.robots.runtime import get_robot_runtime_profile
from ufactory.trajectory import bio_g2_replay as pick_place
from ufactory.trajectory.profile import joint_lspb_trajectory

ROBOT_KEYS = ("lite6", "xarm5_1305", "xarm6_1305", "xarm7_1305", "uf850")


def _cylinder_inertia(mass_kg: float, diameter_m: float, height_m: float) -> np.ndarray:
    radius = 0.5 * diameter_m
    ixx = mass_kg * (3.0 * radius * radius + height_m * height_m) / 12.0
    izz = 0.5 * mass_kg * radius * radius
    return np.diag([ixx, ixx, izz]).astype(np.float64)


class _ForwardingHardwareArm:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []

    def set_tcp_offset(self, offset, *, is_radian: bool = True) -> int:
        self.calls.append(("set_tcp_offset", (list(offset), is_radian)))
        return 0

    def set_tcp_load(self, weight: float, center_of_gravity: list[float]) -> int:
        self.calls.append(("set_tcp_load", (float(weight), list(center_of_gravity))))
        return 0

    def set_state(self, state: int) -> int:
        self.calls.append(("set_state", int(state)))
        return 0

    def set_mode(self, mode: int) -> int:
        self.calls.append(("set_mode", int(mode)))
        return 0

    def clean_error(self) -> int:
        self.calls.append(("clean_error", None))
        return 0

    def set_gravity_direction(self, direction: list[float]) -> int:
        self.calls.append(("set_gravity_direction", list(direction)))
        return 0

    def set_servo_angle_j(self, *, angles: list[float], is_radian: bool = True) -> int:
        self.calls.append(("set_servo_angle_j", (list(angles), is_radian)))
        return 0


def test_combine_body_inertias_matches_two_point_masses() -> None:
    m_a, p_a = 2.0, np.array([0.1, -0.2, 0.3], dtype=np.float64)
    m_b, p_b = 3.0, np.array([0.2, 0.1, -0.1], dtype=np.float64)
    t_ab = np.eye(4, dtype=np.float64)
    t_ab[:3, 3] = np.array([0.4, 0.0, 0.2], dtype=np.float64)
    p_b_in_a = t_ab[:3, 3] + p_b

    base = BodyInertia(mass=m_a, com=p_a, inertia=np.zeros((3, 3), dtype=np.float64))
    child = BodyInertia(mass=m_b, com=p_b, inertia=np.zeros((3, 3), dtype=np.float64))
    combined = combine_body_inertias(base, child, t_ab)

    c_expected = (m_a * p_a + m_b * p_b_in_a) / (m_a + m_b)
    d_a = p_a - c_expected
    d_b = p_b_in_a - c_expected
    i_expected = m_a * (float(np.dot(d_a, d_a)) * np.eye(3) - np.outer(d_a, d_a)) + m_b * (
        float(np.dot(d_b, d_b)) * np.eye(3) - np.outer(d_b, d_b)
    )
    assert combined.mass == pytest.approx(5.0)
    np.testing.assert_allclose(combined.com, c_expected, atol=1e-12)
    np.testing.assert_allclose(combined.inertia, i_expected, atol=1e-12)

    zero_combined = combine_body_inertias(BodyInertia.zero(), BodyInertia.zero(), t_ab)
    assert zero_combined.mass == 0.0
    np.testing.assert_allclose(zero_combined.com, 0.0)


def test_tcp_load_and_gravity_direction_properties() -> None:
    with pytest.raises(ValueError):
        TcpLoad(mass_kg=-0.1)
    with pytest.raises(ValueError):
        TcpLoad(mass_kg=1.0, com_m=np.array([0.0, np.nan, 0.0]))
    with pytest.raises(ValueError):
        TcpLoad(mass_kg=1.0, com_m=np.zeros(3), inertia_kg_m2=np.full((3, 3), np.inf))

    dyn = load_dynamics_chain(
        robot_urdf("xarm6_1305"),
        CalibratedKinematicsChain.from_robot("xarm6_1305"),
    )
    q = np.array([0.0, -0.4, -0.3, 0.2, 0.6, 0.1], dtype=np.float64)
    g_down = dyn.gravity(q)
    dyn_up = dyn.with_gravity_direction((0.0, 0.0, 1.0))
    np.testing.assert_allclose(dyn_up.gravity(q), -g_down, atol=1e-12)
    assert dyn.total_moving_mass_kg() > 5.0
    assert dyn.total_urdf_mass_kg() > dyn.total_moving_mass_kg()

    dyn_loaded = dyn.with_tcp_load(3.0, (0.0, 0.0, 0.021), inertia_kg_m2=_cylinder_inertia(3.0, 0.11, 0.042))
    assert dyn.tcp_load.mass_kg == 0.0
    assert dyn_loaded.tcp_load.mass_kg == pytest.approx(3.0)
    assert abs(dyn_loaded.gravity(q)[1]) > abs(g_down[1])

    with pytest.raises(ValueError):
        dyn.with_gravity_direction((0.0, 0.0, 0.0))


def test_joint_lspb_trajectory_analytical_derivatives() -> None:
    # Zero displacement
    q0 = np.zeros(6, dtype=np.float64)
    q, qd, qdd, n, dur = joint_lspb_trajectory(q0, q0, rate=250.0, v_max=1.0, a_max=5.0)
    assert n == 1 and dur == 0.0
    assert q.shape == (1, 6)
    np.testing.assert_allclose(qd, 0.0)
    np.testing.assert_allclose(qdd, 0.0)

    # Trapezoidal profile (long move)
    q1 = np.array([0.8, -0.5, 0.6, -0.4, 0.3, -0.2], dtype=np.float64)
    q, qd, qdd, n, dur = joint_lspb_trajectory(q0, q1, rate=250.0, v_max=0.6, a_max=3.0)
    dt = 1.0 / 250.0
    assert n == q.shape[0] > 100
    assert dur > 1.0
    np.testing.assert_allclose(q[-1], q1, atol=1e-12)
    np.testing.assert_allclose(qd[-1], 0.0, atol=1e-12)
    np.testing.assert_allclose(qd[1:-1], np.gradient(q, dt, axis=0)[1:-1], atol=1.5e-2)
    grad_qd = np.gradient(qd, dt, axis=0)
    interior = (np.abs(qdd[1:-1] - qdd[:-2]) < 1e-9) & (np.abs(qdd[1:-1] - qdd[2:]) < 1e-9)
    assert np.any(interior)
    np.testing.assert_allclose(qdd[1:-1][interior], grad_qd[1:-1][interior], atol=1e-9)

    # Triangular profile (short move that never hits v_max plateau)
    q_short = np.array([0.05, -0.02, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qt, qdt, qddt, nt, _ = joint_lspb_trajectory(q0, q_short, rate=250.0, v_max=2.0, a_max=4.0)
    assert nt == qt.shape[0] > 5
    np.testing.assert_allclose(qt[-1], q_short, atol=1e-12)
    assert np.max(np.abs(qdt[:, 0])) < 2.0
    assert np.max(np.abs(qddt[:, 0])) == pytest.approx(4.0, abs=1e-9)


@pytest.mark.parametrize("robot_key", ROBOT_KEYS)
def test_mujoco_rnea_and_gravity_parity(robot_key: str) -> None:
    mujoco = pytest.importorskip("mujoco")
    from ufactory.dynamics.reference import MujocoReference

    runtime = get_robot_runtime_profile(robot_key)
    urdf_path = robot_urdf(robot_key)
    chain_dyn = load_dynamics_chain(
        urdf_path,
        CalibratedKinematicsChain.from_robot(robot_key),
        dynamics_profile="raw",
    )

    ref = MujocoReference(urdf_path)
    assert ref.model.nq == chain_dyn.chain.dof

    rng = np.random.default_rng(42)
    for _ in range(4):
        q = rng.uniform(-1.0, 1.0, size=chain_dyn.chain.dof)
        qd = rng.uniform(-1.5, 1.5, size=chain_dyn.chain.dof)
        qdd = rng.uniform(-3.0, 3.0, size=chain_dyn.chain.dof)

        tau_mj = ref.rnea(q, qd, qdd)
        tau_our = chain_dyn.rnea_rigid(q, qd, qdd)
        np.testing.assert_allclose(tau_our, tau_mj, atol=1e-10, rtol=1e-10)

        g_mj = ref.gravity(q)
        g_our = chain_dyn.gravity(q)
        np.testing.assert_allclose(g_our, g_mj, atol=1e-10, rtol=1e-10)

    # Check inverse_dynamics vs manual MuJoCo RNEA + armature + damping + frictionloss
    q = rng.uniform(-0.8, 0.8, size=chain_dyn.chain.dof)
    qd = rng.uniform(-1.2, 1.2, size=chain_dyn.chain.dof)
    qdd = rng.uniform(-2.0, 2.0, size=chain_dyn.chain.dof)
    tau_mj = ref.rnea(q, qd, qdd)
    tau_em = chain_dyn.armature * qdd + chain_dyn.damping * qd + chain_dyn.frictionloss * np.tanh(qd / 0.05)
    np.testing.assert_allclose(chain_dyn.inverse_dynamics(q, qd, qdd), tau_mj + tau_em, atol=1e-10)

    # Check non-zero TcpLoad + tilted gravity direction against MuJoCo
    mass = 3.0
    com_m = np.array([0.01, -0.02, 0.021], dtype=np.float64)
    iner_mat = _cylinder_inertia(mass, 0.11, 0.042)
    dir_raw = np.array([0.2, -0.3, -0.9], dtype=np.float64)
    dir_unit = dir_raw / np.linalg.norm(dir_raw)

    spec = mujoco.MjSpec.from_file(str(urdf_path))
    spec.compiler.fusestatic = False
    spec.option.gravity = (STANDARD_GRAVITY_M_S2 * dir_unit).tolist()
    ee_body = next(b for b in spec.bodies if b.name == runtime.arm.ee_link)
    load_body = ee_body.add_body()
    load_body.name = "test_tcp_load"
    load_body.explicitinertial = True
    load_body.mass = mass
    load_body.pos = [0.0, 0.0, 0.0]
    load_body.ipos = com_m.tolist()
    load_body.fullinertia = [
        float(iner_mat[0, 0]),
        float(iner_mat[1, 1]),
        float(iner_mat[2, 2]),
        float(iner_mat[0, 1]),
        float(iner_mat[0, 2]),
        float(iner_mat[1, 2]),
    ]
    loaded_model = spec.compile()
    loaded_model.dof_damping[:] = 0.0
    loaded_model.dof_frictionloss[:] = 0.0
    loaded_model.dof_armature[:] = 0.0
    loaded_model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT)
    loaded_data = mujoco.MjData(loaded_model)

    our_loaded = chain_dyn.with_tcp_load(mass, com_m, inertia_kg_m2=iner_mat).with_gravity_direction(dir_raw)
    loaded_data.qpos[:] = q
    loaded_data.qvel[:] = qd
    loaded_data.qacc[:] = qdd
    mujoco.mj_kinematics(loaded_model, loaded_data)
    mujoco.mj_comPos(loaded_model, loaded_data)
    mujoco.mj_comVel(loaded_model, loaded_data)
    tau_loaded = np.zeros(loaded_model.nv, dtype=np.float64)
    mujoco.mj_rne(loaded_model, loaded_data, 1, tau_loaded)
    np.testing.assert_allclose(our_loaded.rnea_rigid(q, qd, qdd), tau_loaded, atol=1e-10, rtol=1e-10)

    loaded_data.qpos[:] = q
    loaded_data.qvel[:] = 0.0
    loaded_data.qacc[:] = 0.0
    mujoco.mj_forward(loaded_model, loaded_data)
    np.testing.assert_allclose(our_loaded.gravity(q), loaded_data.qfrc_bias, atol=1e-10, rtol=1e-10)


def test_mujoco_bio_g2_subtree_gravity_parity() -> None:
    mujoco = pytest.importorskip("mujoco")
    from ufactory.dynamics.reference import MujocoReference

    arm_joints = pick_place.ARM_JOINT_NAMES
    combo_urdf = pick_place.COMBO_MODEL_PATH
    dyn = ArmDynamicsChain.from_urdf(combo_urdf, arm_joints, robot_key="xarm6")

    ref = MujocoReference(combo_urdf)
    q_arm = np.array([0.2, -0.6, 0.4, -0.3, 0.7, -0.2], dtype=np.float64)
    q_full = ref.model.qpos0.copy()
    dof_indices: list[int] = []
    for jname, val in zip(arm_joints, q_arm, strict=True):
        jid = int(mujoco.mj_name2id(ref.model, mujoco.mjtObj.mjOBJ_JOINT, jname))
        q_full[int(ref.model.jnt_qposadr[jid])] = val
        dof_indices.append(int(ref.model.jnt_dofadr[jid]))

    g_mj_full = ref.gravity(q_full)
    g_mj_arm = g_mj_full[dof_indices]
    g_our = dyn.gravity(q_arm)
    np.testing.assert_allclose(g_our, g_mj_arm, atol=1e-11)


def test_arm_controller_dynamics_api_and_hardware_forwarding() -> None:
    hw = _ForwardingHardwareArm()
    ctrl = ArmController.from_robot("xarm6", hardware_arm=hw, check_torque_limits=True)

    assert ctrl.dynamics is not None
    assert ctrl.check_torque_limits_enabled is True
    assert ctrl.set_tcp_load(2.5, [0.0, 0.0, 20.0]) == ERROR_NONE
    code, (mass, com_mm) = ctrl.get_tcp_load()
    assert code == ERROR_NONE
    assert mass == pytest.approx(2.5)
    np.testing.assert_allclose(com_mm, [0.0, 0.0, 20.0])

    assert ctrl.set_gravity_direction([0.0, 0.0, -2.0]) == ERROR_NONE
    gcode, gdir = ctrl.get_gravity_direction()
    assert gcode == ERROR_NONE
    np.testing.assert_allclose(gdir, [0.0, 0.0, -1.0])

    # Invalid arg rejections
    assert ctrl.set_tcp_load(True, [0.0, 0.0, 0.0]) == ERROR_INVALID_ARG  # type: ignore[arg-type]
    assert ctrl.set_tcp_load(-1.0, [0.0, 0.0, 0.0]) == ERROR_INVALID_ARG
    assert ctrl.set_gravity_direction([0.0, 0.0, 0.0]) == ERROR_INVALID_ARG
    assert ctrl.set_tcp_offset([0.0, 0.0, 10.0, 0.0, 0.0, 0.0]) == ERROR_NONE

    assert ("set_tcp_load", (2.5, [0.0, 0.0, 20.0])) in hw.calls
    assert ("set_gravity_direction", [0.0, 0.0, -1.0]) in hw.calls
    assert any(call[0] == "set_tcp_offset" for call in hw.calls)

    q_pose = np.array([0.0, -0.5, -0.2, 0.0, 0.3, 0.0], dtype=np.float64)
    ctrl.reset_state(q_pose)
    t_code, torques = ctrl.get_joints_torque()
    assert t_code == ERROR_NONE
    assert len(torques) == 6
    np.testing.assert_allclose(torques, ctrl.compute_gravity(q_pose), atol=1e-12)

    ff = ctrl.compute_feedforward(q_pose, np.full(6, 0.2), include_gravity=True, include_damping=True)
    assert ff.shape == (6,)
    assert not np.allclose(ff, torques)
    assert ctrl.get_joints_torque([0.0])[0] == ERROR_INVALID_ARG


def test_mode0_and_mode1_overload_protection_and_bypass() -> None:
    # Mode 0 MoveJ + MoveL: normal 0 kg passes, heavy overload trips ERROR_OVERLOAD
    ctrl = ArmController.from_robot("lite6", overload_duration_s=0.0)
    ctrl.reset_state(np.zeros(6))
    motion_ok = ctrl.plan_move_j([0.1, -0.1, 0.15, 0.0, 0.1, 0.0], speed_rad_s=1.0, acc_rad_s2=5.0)
    assert motion_ok.error_code == ERROR_NONE
    assert motion_ok.torque_samples_nm is not None
    assert motion_ok.peak_torque_nm is not None

    # Attach extreme payload on lite6 (joint2 limit is ~18 Nm) -> horizontal arm torque >> 18 Nm
    q_over_start = np.array([0.0, 1.3, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_over_end = [0.0, 1.45, 0.0, 0.0, 0.0, 0.0]
    ctrl.reset_state(q_over_start)
    ctrl.set_tcp_load(5.0, [0.0, 0.0, 50.0])
    motion_ov = ctrl.plan_move_j(q_over_end, speed_rad_s=1.0, acc_rad_s2=5.0)
    assert motion_ov.error_code == ERROR_OVERLOAD
    assert "C31" in motion_ov.message
    assert motion_ov.overload_joint is not None

    # Same via set_servo_angle -> stops and records ERROR_OVERLOAD
    assert ctrl.set_servo_angle(q_over_end, speed=1.0, mvacc=5.0, is_radian=True) == ERROR_OVERLOAD
    assert ctrl.error_code == ERROR_OVERLOAD
    assert ctrl.state == STATE_STOP
    assert ctrl.clean_error() == ERROR_NONE

    # check_torque_limits=False bypasses overload check (reuse chain + dynamics to avoid duplicate URDF parse)
    ctrl_bypass = ArmController(ctrl.chain, dynamics=ctrl.dynamics, check_torque_limits=False)
    ctrl_bypass.set_tcp_load(5.0, [0.0, 0.0, 50.0])
    ctrl_bypass.reset_state(q_over_start)
    assert ctrl_bypass.set_servo_angle(q_over_end, speed=1.0, mvacc=5.0, is_radian=True) == ERROR_NONE

    # Mode 0 MoveL overload when moving at extended reach with excessive load
    ctrl_movel = ArmController(ctrl.chain, dynamics=ctrl.dynamics, overload_duration_s=0.0)
    ctrl_movel.set_tcp_load(8.0, [0.0, 0.0, 0.0])
    q_start = np.array([0.0, 1.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl_movel.reset_state(q_start)
    t1 = ctrl_movel.chain.forward_matrix(q_start, include_tcp=True)
    t1[2, 3] -= 0.02
    movel = ctrl_movel.plan_move_l(t1, speed_m_s=0.25, acc_m_s2=1.5)
    assert movel.error_code == ERROR_OVERLOAD

    # Larger overload_duration_s tolerates brief overload, trips when exceeded
    ctrl_dur = ArmController(ctrl.chain, dynamics=ctrl.dynamics, overload_duration_s=10.0)
    ctrl_dur.set_tcp_load(8.0, [0.0, 0.0, 0.0])
    ctrl_dur.reset_state(q_over_start)
    assert ctrl_dur.plan_move_j(q_over_end, speed_rad_s=1.0, acc_rad_s2=5.0).error_code == ERROR_NONE

    # Mode 1 consecutive overload duration accumulation + reset on non-overload tick
    ctrl_m1 = ArmController(ctrl.chain, dynamics=ctrl.dynamics, overload_duration_s=0.05)
    ctrl_m1.set_tcp_load(8.0, [0.0, 0.0, 0.0])
    q_hold = np.array([0.0, 1.4, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl_m1.reset_state(q_hold)
    ctrl_m1.set_mode(MODE_SERVO)
    ctrl_m1.set_state(STATE_READY)

    dq_tick = np.array([0.0, 0.002, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # 20 ms tick < 50 ms allowed -> accumulates 0.02 s
    assert ctrl_m1.set_servo_angle_j(q_hold + dq_tick, dt_s=0.02) == ERROR_NONE
    # Non-overload tick resets the timer
    ctrl_m1.set_tcp_load(0.0, [0.0, 0.0, 0.0])
    assert ctrl_m1.set_servo_angle_j(q_hold, dt_s=0.02) == ERROR_NONE
    # Restore heavy load: 3 consecutive 20 ms ticks (60 ms > 50 ms) trigger C31 on 3rd tick
    ctrl_m1.set_tcp_load(8.0, [0.0, 0.0, 0.0])
    assert ctrl_m1.set_servo_angle_j(q_hold + dq_tick, dt_s=0.02) == ERROR_NONE
    assert ctrl_m1.set_servo_angle_j(q_hold, dt_s=0.02) == ERROR_NONE
    assert ctrl_m1.set_servo_angle_j(q_hold + dq_tick, dt_s=0.02) == ERROR_OVERLOAD
    assert ctrl_m1.error_code == ERROR_OVERLOAD
    assert ctrl_m1.state == STATE_STOP
    assert ctrl_m1.clean_error() == ERROR_NONE
    assert ctrl_m1.state == STATE_READY

    # Mode 1 set_servo_cartesian overload via extended horizontal target
    ctrl_m1.set_mode(MODE_POSITION)
    ctrl_m1.set_mode(MODE_SERVO)
    ctrl_m1.set_overload_duration(0.0)
    ctrl_m1.reset_state(q_hold)
    pose_over = ctrl_m1.chain.forward_pose_mm_rpy(q_hold, include_tcp=True)
    pose_over[0] += 2.0
    assert ctrl_m1.set_servo_cartesian(pose_over, dt_s=0.02) == ERROR_OVERLOAD


def test_calibrated_dynamics_and_no_dynamics_fallback() -> None:
    chain = CalibratedKinematicsChain.from_robot("xarm6_1305")
    ctrl_no_dyn = ArmController(chain, dynamics=None)
    assert ctrl_no_dyn.set_tcp_load(1.0, [0.0, 0.0, 10.0]) == ERROR_NONE
    assert ctrl_no_dyn.get_tcp_load()[1][0] == pytest.approx(1.0)
    assert ctrl_no_dyn.set_gravity_direction([0.0, 1.0, 0.0]) == ERROR_NONE
    np.testing.assert_allclose(ctrl_no_dyn.get_gravity_direction()[1], [0.0, 1.0, 0.0])
    assert ctrl_no_dyn.get_joints_torque()[0] == ERROR_INVALID_MODE
    with pytest.raises(RuntimeError):
        ctrl_no_dyn.compute_gravity()
    with pytest.raises(RuntimeError):
        ctrl_no_dyn.compute_feedforward()

    # DynamicsCalibration override path
    cal = DynamicsCalibration(
        robot_key="xarm6_1305",
        serial_number="XF1305TEST0001",
        joint_names=chain.joint_names,
        joints={name: JointDynamicsOverride(armature=0.2, damping=1.5, frictionloss=0.8) for name in chain.joint_names},
        sha256="test",
    )
    dyn_cal = load_dynamics_chain(
        robot_urdf("xarm6_1305"),
        chain,
        dynamics_profile="raw",
        dynamics_calibration=cal,
    )
    np.testing.assert_allclose(dyn_cal.armature, 0.2)
    np.testing.assert_allclose(dyn_cal.damping, 1.5)
    np.testing.assert_allclose(dyn_cal.frictionloss, 0.8)
    dyn_comp = load_dynamics_chain(
        robot_urdf("xarm6_1305"),
        chain,
        dynamics_profile="compensated",
        dynamics_calibration=cal,
    )
    np.testing.assert_allclose(dyn_comp.frictionloss, 0.0)

    # Confirm IK + overload integration path is consistent
    target = np.eye(4, dtype=np.float64)
    target[:3, 3] = [0.6, 0.0, 0.2]
    target[:3, :3] = np.diag([1.0, -1.0, -1.0])
    ik = solve_exact_ik(chain, target, np.array([0.0, -0.3, -0.4, 0.0, 0.7, 0.0]))
    assert ik.position_error_m < 1e-4

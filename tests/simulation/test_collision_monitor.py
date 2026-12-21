"""Unit and closed-loop Genesis physics tests for ArmCollisionMonitor (C31)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ufactory.control import (  # noqa: E402
    ERROR_COLLISION,
    ERROR_NONE,
    STATE_READY,
    STATE_STOP,
    ArmController,
)
from ufactory.robots import robot_urdf  # noqa: E402
from ufactory.robots.runtime import get_robot_runtime_profile  # noqa: E402
from ufactory.simulation import (  # noqa: E402
    ArmCollisionMonitor,
    ArmCollisionMonitorConfig,
    CollisionMonitorError,
    GenesisRuntimeManager,
    JointServoDrive,
    make_rigid_options,
    reset_arm_servo,
    step_arm_servo,
)
from ufactory.trajectory.profile import joint_lspb_trajectory  # noqa: E402


class _FakeRobot:
    def __init__(self, dof: int, frictionloss: np.ndarray) -> None:
        self.n_envs = 1
        self.q = torch.zeros((1, dof), dtype=torch.float32)
        self.qd = torch.zeros((1, dof), dtype=torch.float32)
        self.tau = torch.zeros((1, dof), dtype=torch.float32)
        self.fl = torch.as_tensor(frictionloss, dtype=torch.float32)
        self.commands: list[np.ndarray] = []

    def get_dofs_position(self, _idx):
        return self.q

    def get_dofs_velocity(self, _idx):
        return self.qd

    def get_dofs_control_force(self, _idx):
        return self.tau

    def get_dofs_frictionloss(self, _idx):
        return self.fl

    def control_dofs_position(self, target, _idx):
        self.commands.append(target.detach().cpu().numpy().reshape(-1).copy())


def test_monitor_config_validation_and_friction_autodetect() -> None:
    with pytest.raises(TypeError):
        ArmCollisionMonitorConfig(sensitivity=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ArmCollisionMonitorConfig(sensitivity=6)
    with pytest.raises(TypeError):
        ArmCollisionMonitorConfig(rebound_enabled=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ArmCollisionMonitorConfig(rebound_angle_rad=0.0)
    with pytest.raises(ValueError):
        ArmCollisionMonitorConfig(rebound_duration_s=-0.1)
    with pytest.raises(ValueError):
        ArmCollisionMonitorConfig(qdd_lpf_tau_s=-0.01)

    ctrl_raw = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    robot_comp = _FakeRobot(6, np.zeros(6))
    mon_comp = ArmCollisionMonitor(robot_comp, list(range(6)), ctrl_raw)
    assert mon_comp.include_friction is False

    robot_raw = _FakeRobot(6, np.asarray(ctrl_raw.dynamics.frictionloss))  # type: ignore[union-attr]
    mon_raw = ArmCollisionMonitor(robot_raw, list(range(6)), ctrl_raw)
    assert mon_raw.include_friction is True

    # Explicit override wins
    mon_override = ArmCollisionMonitor(
        robot_comp,
        list(range(6)),
        ctrl_raw,
        ArmCollisionMonitorConfig(include_friction=True),
    )
    assert mon_override.include_friction is True


def test_monitor_fake_loop_rebound_and_error_dict() -> None:
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl.dynamics is not None
    q0 = np.array([0.1, -0.4, -0.3, 0.0, 0.4, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    robot = _FakeRobot(6, ctrl.dynamics.frictionloss)
    robot.q = torch.as_tensor(q0, dtype=torch.float32).unsqueeze(0)
    robot.qd = torch.as_tensor(qd, dtype=torch.float32).unsqueeze(0)

    tau_nom = ctrl.dynamics.inverse_dynamics(q0, qd, np.zeros(6), include_friction=True)
    tau_impact = tau_nom.copy()
    tau_impact[0] += 25.0  # obstacle pushes back in -q0 -> rebound_direction == -1.0
    robot.tau = torch.as_tensor(tau_impact, dtype=torch.float32).unsqueeze(0)

    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.04, rebound_duration_s=0.06),
    )

    class _FakeScene:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    scene = _FakeScene()
    triggered_err: CollisionMonitorError | None = None
    for tick in range(10):
        try:
            mon.observe_and_raise(scene, dt_s=0.02, phase="movej", tick=tick)
        except CollisionMonitorError as exc:
            triggered_err = exc
            break

    assert triggered_err is not None
    assert triggered_err.error_code == ERROR_COLLISION == 31
    assert ctrl.error_code == ERROR_COLLISION == 31
    assert ctrl.state == STATE_STOP
    assert scene.steps == 3  # 0.06 s / 0.02 s
    assert robot.commands[-1][0] == pytest.approx(q0[0] - 0.04, abs=1e-5)

    event = mon.collision_event_dict(triggered_err.result, phase="movej", tick=triggered_err.tick)
    assert event["error_code"] == 31
    assert event["rebound_joint"] == 0
    assert event["rebound_direction"] == pytest.approx(-1.0)


def _build_xarm6_unmodeled_payload_urdf(tmp_path: Path, mass_kg: float = 3.0) -> Path:
    src = Path(robot_urdf("xarm6")).resolve()
    root = ET.parse(src).getroot()
    for mesh in root.findall(".//mesh"):
        fn = mesh.get("filename")
        if fn and not Path(fn).is_absolute():
            mesh.set("filename", str((src.parent / fn).resolve()))
    r = 0.055
    h = 0.042
    ixx = mass_kg * (3.0 * r * r + h * h) / 12.0
    izz = 0.5 * mass_kg * r * r
    payload_link = ET.SubElement(root, "link", {"name": "payload_extra"})
    inertial = ET.SubElement(payload_link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 0.021", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": f"{mass_kg}"})
    ET.SubElement(
        inertial,
        "inertia",
        {
            "ixx": f"{ixx:.8f}",
            "ixy": "0",
            "ixz": "0",
            "iyy": f"{ixx:.8f}",
            "iyz": "0",
            "izz": f"{izz:.8f}",
        },
    )
    joint = ET.SubElement(root, "joint", {"name": "payload_fixed", "type": "fixed"})
    ET.SubElement(joint, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
    ET.SubElement(joint, "parent", {"link": "link_eef"})
    ET.SubElement(joint, "child", {"link": "payload_extra"})
    out = tmp_path / f"xarm6_payload_{mass_kg:.1f}kg.urdf"
    ET.ElementTree(root).write(out, encoding="unicode")
    return out


def _setup_genesis_arm(
    gs,
    *,
    urdf_path: str | Path,
    dynamics_profile: str,
    q_init: np.ndarray,
    dt_s: float = 0.02,
    substeps: int = 8,
    obstacle_pos: tuple[float, float, float] | None = None,
    obstacle_size: tuple[float, float, float] = (0.18, 0.14, 0.55),
    obstacle_fixed: bool = True,
    obstacle_rho: float = 10000.0,
    obstacle_friction: float = 0.8,
):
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
        material = (
            None if obstacle_fixed else gs.materials.Rigid(rho=float(obstacle_rho), friction=float(obstacle_friction))
        )
        scene.add_entity(
            gs.morphs.Box(
                size=obstacle_size,
                pos=obstacle_pos,
                fixed=obstacle_fixed,
            ),
            material=material,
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
    return scene, robot, dof_idx, servo, ctrl


@pytest.mark.gpu
@pytest.mark.parametrize("dynamics_profile", ["compensated", "raw"])
def test_genesis_freespace_movej_has_zero_false_c31_triggers(dynamics_profile: str) -> None:
    gs = pytest.importorskip("genesis")
    dt_s = 0.004
    q0 = np.array([0.0, -0.5, -0.3, 0.0, 0.8, 0.0], dtype=np.float64)
    q1 = np.array([0.45, -0.2, -0.55, 0.25, 0.55, -0.3], dtype=np.float64)
    q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(q0, q1, rate=1.0 / dt_s, v_max=0.6, a_max=3.0)

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene, robot, dof_idx, servo, ctrl = _setup_genesis_arm(
            gs,
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile=dynamics_profile,
            q_init=q0,
            dt_s=dt_s,
            substeps=2,
        )
        monitor = ArmCollisionMonitor(
            robot,
            dof_idx,
            ctrl,
            ArmCollisionMonitorConfig(sensitivity=3),
        )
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
            res = monitor.observe_step(dt_s=dt_s)
            assert not res.triggered, f"unexpected C31 at step {k} ({dynamics_profile}): {res.message}"

        # Settle hold after motion (0.5 s = 125 steps at 250 Hz)
        zero_qd = np.zeros(6, dtype=np.float64)
        for _ in range(125):
            step_arm_servo(robot, dof_idx, q1, dt_s=dt_s, arm_servo=servo, target_qd=zero_qd, arm_controller=ctrl)
            scene.step()
            res = monitor.observe_step(dt_s=dt_s)
            assert not res.triggered
        assert ctrl.error_code == ERROR_NONE
        assert ctrl.state == STATE_READY


@pytest.mark.gpu
def test_genesis_rigid_obstacle_collision_rebound_low_speed_press_and_sensitivity_zero() -> None:
    gs = pytest.importorskip("genesis")
    dt_s = 0.004
    # Sweep joint1 from 0.0 -> +0.85 rad with extended arm; link6 sweeps across y > 0.14 m.
    q_start = np.array([0.0, 0.35, -0.55, 0.0, 0.2, 0.0], dtype=np.float64)
    ctrl_probe = ArmController.from_robot("xarm6_1305", urdf_path=robot_urdf("xarm6"))
    q_hit = q_start.copy()
    q_hit[0] = 0.45
    ee_hit = ctrl_probe.chain.forward_matrix(q_hit, include_tcp=False)[:3, 3]
    obstacle_pos = (float(ee_hit[0]), float(ee_hit[1]), float(ee_hit[2]))
    sliding_h = float(ee_hit[2]) + 0.15
    sliding_pos = (float(ee_hit[0]), float(ee_hit[1]), sliding_h / 2.0)
    sliding_size = (0.14, 0.14, sliding_h)

    q_target = q_start.copy()
    q_target[0] = 0.85
    q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(
        q_start, q_target, rate=1.0 / dt_s, v_max=0.6, a_max=4.0
    )

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        # 1. Normal speed into sliding heavy obstacle at sensitivity=3 -> triggers C31 on joint0 & rebound unloads contact
        scene, robot, dof_idx, servo, ctrl = _setup_genesis_arm(
            gs,
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile="raw",
            q_init=q_start,
            dt_s=dt_s,
            substeps=2,
            obstacle_pos=sliding_pos,
            obstacle_size=sliding_size,
            obstacle_fixed=False,
            obstacle_rho=10000.0,
            obstacle_friction=0.8,
        )
        monitor = ArmCollisionMonitor(
            robot,
            dof_idx,
            ctrl,
            ArmCollisionMonitorConfig(
                sensitivity=3,
                rebound_enabled=True,
                rebound_angle_rad=0.05,
                rebound_duration_s=0.10,
            ),
        )

        hit_result = None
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
            res = monitor.observe_step(dt_s=dt_s)
            if res.triggered:
                hit_result = res
                break

        assert hit_result is not None
        assert hit_result.error_code == ERROR_COLLISION == 31
        assert ctrl.error_code == ERROR_COLLISION == 31
        assert ctrl.state == STATE_STOP
        assert hit_result.rebound_joint == 0
        assert hit_result.rebound_direction == pytest.approx(-1.0)

        q_before_rebound = float(robot.get_dofs_position(dof_idx).detach().cpu().numpy().reshape(-1)[0])
        peak_tau_before = float(abs(robot.get_dofs_control_force(dof_idx).detach().cpu().numpy().reshape(-1)[0]))
        q_after = monitor.execute_rebound(scene, dt_s=dt_s, result=hit_result, arm_servo=servo)
        q_after_j0 = float(robot.get_dofs_position(dof_idx).detach().cpu().numpy().reshape(-1)[0])
        tau_after_j0 = float(abs(robot.get_dofs_control_force(dof_idx).detach().cpu().numpy().reshape(-1)[0]))
        assert q_after[0] < q_before_rebound
        assert q_after_j0 < q_before_rebound - 0.01
        assert tau_after_j0 < peak_tau_before

        # 2. Sensitivity 0 (disabled) on same sliding obstacle impact -> never triggers C31
        scene_off, robot_off, dof_idx_off, servo_off, ctrl_off = _setup_genesis_arm(
            gs,
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile="raw",
            q_init=q_start,
            dt_s=dt_s,
            substeps=2,
            obstacle_pos=sliding_pos,
            obstacle_size=sliding_size,
            obstacle_fixed=False,
            obstacle_rho=10000.0,
            obstacle_friction=0.8,
        )
        monitor_off = ArmCollisionMonitor(robot_off, dof_idx_off, ctrl_off, ArmCollisionMonitorConfig(sensitivity=0))
        for k in range(n_steps):
            step_arm_servo(
                robot_off,
                dof_idx_off,
                q_traj[k],
                dt_s=dt_s,
                arm_servo=servo_off,
                target_qd=qd_traj[k],
                arm_controller=ctrl_off,
            )
            scene_off.step()
            res = monitor_off.observe_step(dt_s=dt_s)
            assert not res.triggered
        assert ctrl_off.error_code == ERROR_NONE

        # 3. Ultra-low-speed pressing (0.005 rad/s) against fixed obstacle from just outside contact:
        #    builds >10 Nm contact residual yet C31 credit stays 0 due to <=0.01 rad/s feedback speed gate
        scene_fix, robot_fix, dof_idx_fix, servo_fix, ctrl_fix = _setup_genesis_arm(
            gs,
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile="raw",
            q_init=q_start,
            dt_s=dt_s,
            substeps=2,
            obstacle_pos=obstacle_pos,
            obstacle_size=(0.12, 0.08, 0.25),
            obstacle_fixed=True,
        )
        q_contact_j0: float | None = None
        for k in range(n_steps):
            step_arm_servo(
                robot_fix,
                dof_idx_fix,
                q_traj[k],
                dt_s=dt_s,
                arm_servo=servo_fix,
                target_qd=qd_traj[k],
                arm_controller=ctrl_fix,
            )
            scene_fix.step()
            tau0 = float(abs(robot_fix.get_dofs_control_force(dof_idx_fix).detach().cpu().numpy().reshape(-1)[0]))
            if tau0 > 30.0:
                q_contact_j0 = float(robot_fix.get_dofs_position(dof_idx_fix).detach().cpu().numpy().reshape(-1)[0])
                break
        assert q_contact_j0 is not None

        q_near = q_start.copy()
        q_near[0] = q_contact_j0 - 0.001
        robot_fix.set_dofs_position(q_near.astype(np.float32), dof_idx_fix)
        robot_fix.set_dofs_velocity(np.zeros(6, dtype=np.float32), dof_idx_fix)
        reset_arm_servo(servo_fix, q_near, arm_controller=ctrl_fix, seed_gravity_integral=True)
        for _ in range(25):
            step_arm_servo(
                robot_fix,
                dof_idx_fix,
                q_near,
                dt_s=dt_s,
                arm_servo=servo_fix,
                target_qd=np.zeros(6, dtype=np.float64),
                arm_controller=ctrl_fix,
            )
            scene_fix.step()
        ctrl_fix.clean_error()
        monitor_press = ArmCollisionMonitor(robot_fix, dof_idx_fix, ctrl_fix, ArmCollisionMonitorConfig(sensitivity=3))
        press_speed = 0.005
        press_qd = np.array([press_speed, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        q_cmd = q_near.copy()
        max_tau_diff_j0 = 0.0
        for _ in range(800):
            q_cmd[0] += press_speed * dt_s
            step_arm_servo(
                robot_fix,
                dof_idx_fix,
                q_cmd,
                dt_s=dt_s,
                arm_servo=servo_fix,
                target_qd=press_qd,
                arm_controller=ctrl_fix,
            )
            scene_fix.step()
            res = monitor_press.observe_step(dt_s=dt_s)
            max_tau_diff_j0 = max(max_tau_diff_j0, float(res.tau_diff_nm[0]))
            assert not res.triggered
            assert float(res.credits[0]) == 0.0
        assert max_tau_diff_j0 > 10.0
        assert ctrl_fix.error_code == ERROR_NONE


@pytest.mark.gpu
def test_genesis_unmodeled_payload_mismatch_triggers_c31(tmp_path: Path) -> None:
    gs = pytest.importorskip("genesis")
    dt_s = 0.004
    urdf_heavy = _build_xarm6_unmodeled_payload_urdf(tmp_path, mass_kg=4.0)
    q0 = np.array([0.0, 0.15, -0.50, 0.0, 0.35, 0.0], dtype=np.float64)
    q1 = np.array([0.0, 0.45, -0.50, 0.0, 0.35, 0.0], dtype=np.float64)
    q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(q0, q1, rate=1.0 / dt_s, v_max=0.5, a_max=3.0)

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene, robot, dof_idx, servo, ctrl_modeled = _setup_genesis_arm(
            gs,
            urdf_path=urdf_heavy,
            dynamics_profile="raw",
            q_init=q0,
            dt_s=dt_s,
            substeps=2,
        )
        # Negative control: when the 4 kg payload IS modeled in ctrl_modeled, no false C31 trigger occurs.
        monitor_modeled = ArmCollisionMonitor(robot, dof_idx, ctrl_modeled, ArmCollisionMonitorConfig(sensitivity=3))
        for k in range(n_steps):
            step_arm_servo(
                robot,
                dof_idx,
                q_traj[k],
                dt_s=dt_s,
                arm_servo=servo,
                target_qd=qd_traj[k],
                arm_controller=ctrl_modeled,
            )
            scene.step()
            contacts = robot.get_contacts()
            assert int(contacts["valid_mask"].sum().item()) == 0
            res_ok = monitor_modeled.observe_step(dt_s=dt_s)
            assert not res_ok.triggered, f"false C31 on modeled 4kg payload at step {k}: {res_ok.message}"
        assert ctrl_modeled.error_code == ERROR_NONE

        # Reset arm and switch to controller assuming bare arm (0 kg payload) while Genesis carries unmodeled 4 kg.
        robot.set_dofs_position(q0.astype(np.float32), dof_idx)
        robot.set_dofs_velocity(np.zeros(6, dtype=np.float32), dof_idx)
        ctrl_unmodeled = ArmController.from_robot(
            "xarm6_1305",
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile="raw",
            check_torque_limits=False,
        )
        reset_arm_servo(servo, q0, arm_controller=ctrl_unmodeled, seed_gravity_integral=True)
        monitor = ArmCollisionMonitor(robot, dof_idx, ctrl_unmodeled, ArmCollisionMonitorConfig(sensitivity=3))
        triggered = False
        for k in range(n_steps):
            step_arm_servo(
                robot,
                dof_idx,
                q_traj[k],
                dt_s=dt_s,
                arm_servo=servo,
                target_qd=qd_traj[k],
                arm_controller=ctrl_unmodeled,
            )
            scene.step()
            contacts = robot.get_contacts()
            assert int(contacts["valid_mask"].sum().item()) == 0
            res = monitor.observe_step(dt_s=dt_s)
            if res.triggered:
                triggered = True
                break
        assert triggered
        assert ctrl_unmodeled.error_code == ERROR_COLLISION == 31
        assert ctrl_unmodeled.state == STATE_STOP


def test_monitor_rejects_hardware_bound_controller() -> None:
    class _DummyHardwareArm:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def set_collision_sensitivity(self, *_args, **_kwargs) -> int:
            self.calls.append("set_collision_sensitivity")
            return 0

        def set_collision_rebound(self, *_args, **_kwargs) -> int:
            self.calls.append("set_collision_rebound")
            return 0

    hw = _DummyHardwareArm()
    ctrl = ArmController.from_robot("xarm7_1305", hardware_arm=hw)
    robot = _FakeRobot(7, np.zeros(7))
    with pytest.raises(ValueError, match="hardware_arm"):
        ArmCollisionMonitor(robot, list(range(7)), ctrl)
    assert hw.calls == []


def test_monitor_runtime_rebound_sync_reset_isolation_and_event_error_code() -> None:
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl.dynamics is not None
    q0 = np.array([0.1, -0.4, -0.3, 0.0, 0.4, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    robot = _FakeRobot(6, ctrl.dynamics.frictionloss)
    robot.q = torch.as_tensor(q0, dtype=torch.float32).unsqueeze(0)
    robot.qd = torch.as_tensor(qd, dtype=torch.float32).unsqueeze(0)
    tau_nom = ctrl.dynamics.inverse_dynamics(q0, qd, np.zeros(6), include_friction=True)
    tau_impact = tau_nom.copy()
    tau_impact[0] += 25.0

    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.04, rebound_duration_s=0.06),
    )

    class _FakeScene:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    scene = _FakeScene()

    # Non-triggered result serializes with error_code=0 and triggered=False
    robot.tau = torch.as_tensor(tau_nom, dtype=torch.float32).unsqueeze(0)
    ok_res = mon.observe_step(dt_s=0.02)
    ok_event = mon.collision_event_dict(ok_res, phase="free", tick=0)
    assert ok_event["triggered"] is False
    assert ok_event["error_code"] == ERROR_NONE == 0

    # Runtime disable rebound suppresses execute_rebound even when config started with True
    ctrl.set_collision_rebound(False)
    assert mon.rebound_enabled is False
    robot.tau = torch.as_tensor(tau_impact, dtype=torch.float32).unsqueeze(0)
    exc_off: CollisionMonitorError | None = None
    for tick in range(10):
        try:
            mon.observe_and_raise(scene, dt_s=0.02, phase="movej", tick=tick)
        except CollisionMonitorError as exc:
            exc_off = exc
            break
    assert exc_off is not None
    assert scene.steps == 0
    assert mon.collision_event_dict(exc_off.result, phase="movej", tick=exc_off.tick)["rebound_enabled"] is False

    # Calling observe_and_raise again without clean_error keeps halted without rebounding
    robot.tau = torch.as_tensor(tau_nom, dtype=torch.float32).unsqueeze(0)
    with pytest.raises(CollisionMonitorError) as exc_halted:
        mon.observe_and_raise(scene, dt_s=0.02, phase="movej", tick=9)
    assert exc_halted.value.error_code == ERROR_COLLISION == 31
    assert scene.steps == 0

    # After mon.reset(), execute_rebound(scene, dt_s=...) must NOT reuse stale controller.last_collision_check
    mon.reset()
    q_held = mon.execute_rebound(scene, dt_s=0.02)
    assert scene.steps == 0
    np.testing.assert_allclose(q_held, q0, atol=1e-6)

    # Runtime enable rebound triggers rebound even if config started with False
    assert ctrl.clean_error() == ERROR_NONE
    mon2 = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(
            sensitivity=3, rebound_enabled=False, rebound_angle_rad=0.04, rebound_duration_s=0.06
        ),
    )
    ctrl.set_collision_rebound(True)
    assert mon2.rebound_enabled is True
    robot.tau = torch.as_tensor(tau_impact, dtype=torch.float32).unsqueeze(0)
    exc_on: CollisionMonitorError | None = None
    for tick in range(10):
        try:
            mon2.observe_and_raise(scene, dt_s=0.02, phase="movej", tick=tick)
        except CollisionMonitorError as exc:
            exc_on = exc
            break
    assert exc_on is not None
    assert scene.steps == 3


def test_replay_sim_failure_report_metrics_and_stop_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    import genesis as gs

    from ufactory.manipulation.packaging.simulation import ShowcaseRobotCtx, prepare_packaging_cycle
    from ufactory.trajectory.segments import Program, Segment
    from ufactory.trajectory.sim_executor import replay_sim

    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl.dynamics is not None

    class _SimRobot(_FakeRobot):
        def __init__(self, dof: int, frictionloss: np.ndarray) -> None:
            super().__init__(dof, frictionloss)
            self.target_history: list[np.ndarray] = []
            self.inject_collision = True

        def control_dofs_position(self, target, _idx):
            arr = target.detach().cpu().numpy().reshape(-1).copy()
            self.commands.append(arr)
            self.target_history.append(arr)

        def get_dofs_control_force(self, _idx):
            q_np = self.q.detach().cpu().numpy().reshape(-1)
            qd_np = self.qd.detach().cpu().numpy().reshape(-1)
            tau_th = ctrl.dynamics.inverse_dynamics(q_np, qd_np, np.zeros(6), include_friction=True)  # type: ignore[union-attr]
            if self.inject_collision:
                tau_th = tau_th + np.array([25.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            return torch.as_tensor(tau_th, dtype=torch.float32).unsqueeze(0)

    class _DummyScene:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    class _DummyLink:
        def get_pos(self):
            return torch.zeros((1, 3), dtype=torch.float32)

    class _DummyObj:
        def get_pos(self):
            return torch.zeros((1, 3), dtype=torch.float32)

        def get_vel(self):
            return torch.zeros((1, 3), dtype=torch.float32)

    robot = _SimRobot(6, ctrl.dynamics.frictionloss)
    robot.qd = torch.full((1, 6), 0.5, dtype=torch.float32)
    scene = _DummyScene()
    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=False),
    )
    gripper = SimpleNamespace(
        family="parallel",
        open_gap_m=0.08,
        closed_gap_m=0.0,
        open_pos=0.0,
        close_pos=1.0,
        has_actuated_joints=False,
        all_joint_names=(),
    )
    ctx = SimpleNamespace(
        robot=robot,
        scene=scene,
        ik_link=_DummyLink(),
        obj=_DummyObj(),
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[],
        all_gripper_dof_idx=[],
        gripper=gripper,
        home_qpos=np.zeros(6, dtype=np.float64),
        place_pos_base=(0.0, 0.0, 0.0),
        home_pos_base=(0.0, 0.0, 0.0),
        base_to_world=lambda p: list(p),
        arm_controller=ctrl,
        arm_collision_monitor=mon,
        arm_servo=None,
        arm_feedforward=False,
        sim_rate_hz=50.0,
    )
    seg = Segment(
        kind="movej",
        duration=1.0,
        v_max=1.0,
        a_max=5.0,
        label="move",
        q_start=np.zeros(6, dtype=np.float64),
        q_end=np.full(6, 0.5, dtype=np.float64),
        q_samples=np.linspace(0.0, 0.5, 50)[:, None] * np.ones((1, 6)),
        samples_count=50,
    )
    prog = Program(segments=[seg], rate=50.0, robot_key="xarm6_1305")

    # Collides on 8th tick (tick=7) at 50 Hz (0.15 s / 0.02 s -> 8 ticks) -> failure report must record 8 ticks / 0.16 s / timing_passed=False
    rep1 = replay_sim(prog, ctx)
    assert rep1.completed is False
    assert rep1.error_code == ERROR_COLLISION == 31
    assert len(rep1.phases) == 1
    assert rep1.phases[0].ticks == 8
    assert rep1.phases[0].duration == pytest.approx(0.16)
    assert rep1.total_ticks == 8
    assert rep1.total_duration == pytest.approx(0.16)
    assert rep1.metric_settle_ticks == 0
    assert rep1.timing_passed is False
    assert rep1.transport_passed is False
    assert rep1.collision_event is not None and rep1.collision_event["error_code"] == 31
    assert ctrl.error_code == ERROR_COLLISION == 31
    assert ctrl.state == STATE_STOP

    # prepare_packaging_cycle must also refuse when controller is faulted/stopped
    with pytest.raises(RuntimeError, match="clean_error"):
        prepare_packaging_cycle(
            scene,
            robot,
            _DummyObj(),
            SimpleNamespace(),
            ShowcaseRobotCtx(
                ik_link=_DummyLink(),
                left_finger=_DummyLink(),
                right_finger=_DummyLink(),
                arm_dof_idx=list(range(6)),
                gripper_dof_idx=[],
                all_gripper_dof_idx=[],
                down_quat=torch.zeros((1, 4)),
                home_pos=[0.0, 0.0, 0.0],
                home_qpos_saved=torch.zeros((1, 6)),
                arm_controller=ctrl,
            ),
        )

    # Second replay without clean_error() must refuse immediately with 0 steps and 0 ticks
    steps_before = scene.steps
    cmds_before = len(robot.commands)
    robot.inject_collision = False
    rep2 = replay_sim(prog, ctx)
    assert rep2.completed is False
    assert rep2.error_code == ERROR_COLLISION == 31
    assert rep2.total_ticks == 0
    assert rep2.total_duration == 0.0
    assert rep2.timing_passed is False
    assert scene.steps == steps_before
    # Only hold_stopped (holding q0) may be issued; no trajectory target is sent
    assert len(robot.commands) == cmds_before + 1
    np.testing.assert_allclose(robot.commands[-1], np.zeros(6), atol=1e-6)

    # After clean_error(), collision-free replay succeeds
    assert ctrl.clean_error() == ERROR_NONE
    rep3 = replay_sim(prog, ctx)
    assert rep3.completed is True
    assert rep3.error_code == ERROR_NONE
    assert rep3.total_ticks == 50
    assert rep3.total_duration == pytest.approx(1.0)
    assert rep3.timing_passed is True


@pytest.mark.gpu
def test_genesis_xarm7_stop_gate_cannot_be_bypassed_without_clean_error() -> None:
    from ufactory.config import load_runtime_config
    from ufactory.trajectory.scene import build_scene
    from ufactory.trajectory.segments import JointLimits, Program, make_movej
    from ufactory.trajectory.sim_executor import replay_sim

    gs = pytest.importorskip("genesis")
    dt_s = 0.02
    ctrl_probe = ArmController.from_robot("xarm7_1305", urdf_path=robot_urdf("xarm7"))
    q_start = np.array([0.0, 0.35, 0.0, 0.55, 0.0, 0.2, 0.0], dtype=np.float64)
    q_hit = q_start.copy()
    q_hit[0] = 0.45
    ee_hit = ctrl_probe.chain.forward_matrix(q_hit, include_tcp=False)[:3, 3]
    obstacle_pos = (float(ee_hit[0]), float(ee_hit[1]), float(ee_hit[2]))

    cfg = load_runtime_config("xarm7")
    with GenesisRuntimeManager(cfg.simulation):
        # 1. Rigid-obstacle impact on xArm7 GPU simulation -> C31 + STATE_STOP via replay_sim
        runtime = get_robot_runtime_profile("xarm7_1305")
        scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=dt_s, substeps=8),
            rigid_options=make_rigid_options(gs),
            show_viewer=False,
        )
        scene.add_entity(gs.morphs.Plane())
        robot = scene.add_entity(
            gs.morphs.URDF(file=str(robot_urdf("xarm7")), pos=(0.0, 0.0, 0.0), fixed=True, default_armature=0.0)
        )
        scene.add_entity(gs.morphs.Box(size=(0.12, 0.08, 0.25), pos=obstacle_pos, fixed=True))
        obj = scene.add_entity(gs.morphs.Box(size=(0.03, 0.03, 0.03), pos=(0.0, 0.0, 0.015), fixed=True))
        scene.build(n_envs=1)
        dof_idx = [robot.get_joint(name).dofs_idx_local[0] for name in runtime.arm.joint_names]
        JointServoDrive.configure_entity(robot, dof_idx, runtime_profile=runtime, dynamics_profile="raw")
        servo = JointServoDrive.from_runtime_profile(
            runtime, enable_delay=False, enable_integral=True, num_envs=1, device=gs.device, dtype=gs.tc_float
        )
        ctrl = ArmController.from_robot(
            "xarm7_1305", urdf_path=robot_urdf("xarm7"), dynamics_profile="raw", check_torque_limits=False
        )
        robot.set_dofs_position(q_start.astype(np.float32), dof_idx)
        robot.set_dofs_velocity(np.zeros(7, dtype=np.float32), dof_idx)
        reset_arm_servo(servo, q_start, arm_controller=ctrl, seed_gravity_integral=True)
        mon = ArmCollisionMonitor(robot, dof_idx, ctrl, ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=False))
        ctx_bare = SimpleNamespace(
            robot=robot,
            scene=scene,
            ik_link=robot.get_link(runtime.model.ee_link),
            obj=obj,
            arm_dof_idx=dof_idx,
            gripper_dof_idx=[],
            all_gripper_dof_idx=[],
            gripper=SimpleNamespace(
                family="bare",
                open_gap_m=0.0,
                closed_gap_m=0.0,
                open_pos=0.0,
                close_pos=0.0,
                has_actuated_joints=False,
                all_joint_names=(),
            ),
            home_qpos=robot.get_qpos()[0].detach().cpu().numpy().astype(np.float64),
            place_pos_base=(0.0, 0.0, 0.0),
            home_pos_base=(0.0, 0.0, 0.0),
            base_to_world=lambda p: list(p),
            arm_controller=ctrl,
            arm_servo=servo,
            arm_feedforward=False,
            arm_collision_monitor=mon,
            sim_rate_hz=50.0,
        )
        q_target_hit = q_start.copy()
        q_target_hit[0] = 0.85
        prog_hit = Program(
            segments=[make_movej(q_start, q_target_hit, rate=50.0, limits=JointLimits.from_speed_mvacc(0.6, 4.0))],
            rate=50.0,
            robot_key="xarm7_1305",
        )
        rep_hit = replay_sim(prog_hit, ctx_bare)
        assert rep_hit.completed is False
        assert rep_hit.error_code == ERROR_COLLISION == 31
        assert rep_hit.timing_passed is False
        assert rep_hit.total_ticks < prog_hit.total_ticks
        assert ctrl.error_code == ERROR_COLLISION == 31
        assert ctrl.state == STATE_STOP

        # Replaying another trajectory without clean_error() must be blocked with zero joint movement
        q_stopped = robot.get_dofs_position(dof_idx)[0].detach().cpu().numpy().astype(np.float64).copy()
        q_retreat = q_stopped.copy()
        q_retreat[0] -= 0.35
        prog_retreat = Program(
            segments=[make_movej(q_stopped, q_retreat, rate=50.0, limits=JointLimits.from_speed_mvacc(0.8, 4.0))],
            rate=50.0,
            robot_key="xarm7_1305",
        )
        ctx_bare.home_qpos[dof_idx] = q_stopped
        rep_blocked = replay_sim(prog_retreat, ctx_bare)
        q_after_blocked = robot.get_dofs_position(dof_idx)[0].detach().cpu().numpy().astype(np.float64).copy()
        assert rep_blocked.completed is False
        assert rep_blocked.error_code == ERROR_COLLISION == 31
        assert rep_blocked.total_ticks == 0
        assert rep_blocked.total_duration == 0.0
        assert rep_blocked.timing_passed is False
        assert float(np.max(np.abs(q_after_blocked - q_stopped))) < 1e-6

        # Calling clean_error() unlocks subsequent collision-free replay from safe start
        assert ctrl.clean_error() == ERROR_NONE
        robot.set_dofs_position(q_start.astype(np.float32), dof_idx)
        robot.set_dofs_velocity(np.zeros(7, dtype=np.float32), dof_idx)
        q_safe_target = q_start.copy()
        q_safe_target[0] = -0.35
        prog_safe = Program(
            segments=[make_movej(q_start, q_safe_target, rate=50.0, limits=JointLimits.from_speed_mvacc(0.6, 3.0))],
            rate=50.0,
            robot_key="xarm7_1305",
        )
        ctx_bare.home_qpos[dof_idx] = q_start
        rep_ok = replay_sim(prog_safe, ctx_bare)
        q_after_ok = robot.get_dofs_position(dof_idx)[0].detach().cpu().numpy().astype(np.float64).copy()
        assert rep_ok.completed is True
        assert rep_ok.error_code == ERROR_NONE
        assert rep_ok.timing_passed is True
        assert float(q_after_ok[0]) < -0.25

        # 2. Full xArm7+G2 scene (_replay_calibrated path) also enforces the stop gate
        ctx_g2 = build_scene(robot_key="xarm7", collision_sensitivity=3, collision_rebound=False)
        q_g2_home = ctx_g2.home_qpos[ctx_g2.arm_dof_idx].astype(np.float64).copy()
        assert ctx_g2.arm_controller is not None
        tau_nom_g2 = ctx_g2.arm_controller.dynamics.inverse_dynamics(q_g2_home, np.zeros(7), np.zeros(7))
        for _ in range(30):
            r = ctx_g2.arm_controller.check_collision_feedback(
                q_g2_home, np.full(7, 0.2), tau_measured_nm=tau_nom_g2 + np.array([40.0, 0, 0, 0, 0, 0, 0]), dt_s=0.02
            )
            if r.triggered:
                break
        assert ctx_g2.arm_controller.error_code == ERROR_COLLISION == 31
        assert ctx_g2.arm_controller.state == STATE_STOP
        q_g2_move = q_g2_home.copy()
        q_g2_move[0] += 0.25
        prog_g2 = Program(
            segments=[make_movej(q_g2_home, q_g2_move, rate=50.0, limits=JointLimits.from_speed_mvacc(0.8, 4.0))],
            rate=50.0,
            robot_key="xarm7_1305",
        )
        q_g2_before = ctx_g2.robot.get_dofs_position(ctx_g2.arm_dof_idx)[0].detach().cpu().numpy().copy()
        rep_g2_blocked = replay_sim(prog_g2, ctx_g2)
        q_g2_after = ctx_g2.robot.get_dofs_position(ctx_g2.arm_dof_idx)[0].detach().cpu().numpy().copy()
        assert rep_g2_blocked.completed is False
        assert rep_g2_blocked.error_code == ERROR_COLLISION == 31
        assert rep_g2_blocked.total_ticks == 0
        assert rep_g2_blocked.timing_passed is False
        assert float(np.max(np.abs(q_g2_after - q_g2_before))) < 1e-6


@pytest.mark.gpu
def test_genesis_xarm7_pick_place_kinematics_parity_with_collision_detection() -> None:
    from ufactory.cli.pick_place import _arm_q_from_scene, _backends, _build_ik_scene, _model_and_hashes
    from ufactory.config import load_runtime_config
    from ufactory.manipulation.commands import build_arm_controller

    cfg = load_runtime_config("xarm7", overrides={"motion.rate_hz": 100.0, "motion.allow_approx_motion": True})
    urdf_init, _, _ = _model_and_hashes(cfg, None, None)

    with GenesisRuntimeManager(cfg.simulation, require_gpu_device=True):
        ctrl0 = build_arm_controller(cfg, urdf_init)
        ctx0 = _build_ik_scene(cfg, calibration=None, calibrated_g2=True, arm_controller=ctrl0, collision_sensitivity=0)
        kin0, _ = _backends(cfg, Path(ctx0.robot_urdf_path), calibrated_g2=True)
        ctx0.arm_controller = kin0
        q0 = _arm_q_from_scene(ctx0)

        ctrl3 = build_arm_controller(cfg, urdf_init)
        ctx3 = _build_ik_scene(cfg, calibration=None, calibrated_g2=True, arm_controller=ctrl3, collision_sensitivity=3)
        kin3, _ = _backends(cfg, Path(ctx3.robot_urdf_path), calibrated_g2=True)
        ctx3.arm_controller = kin3
        assert ctx3.arm_collision_monitor is not None
        assert ctx3.arm_collision_monitor.config.sensitivity == 3
        q3 = _arm_q_from_scene(ctx3)

        np.testing.assert_allclose(q0, q3, atol=1e-12)
        assert ctx0.arm_controller.servo_rate_hz == pytest.approx(100.0)
        assert ctx3.arm_controller.servo_rate_hz == pytest.approx(100.0)
        assert ctx0.arm_controller.is_approx_motion is True
        assert ctx3.arm_controller.is_approx_motion is True
        assert ctx0.arm_controller.dynamics is not None
        assert ctx0.arm_controller.dynamics.dynamics_profile == cfg.arm.dynamics_profile
        assert ctx3.arm_controller.dynamics is not None
        assert ctx3.arm_controller.dynamics.dynamics_profile == cfg.arm.dynamics_profile

        # Step both scenes along a short free-space MoveJ segment and verify parity with zero false C31 triggers.
        q_target = q0.copy()
        q_target[0] += 0.15
        dt_s = 1.0 / float(cfg.simulation.rate_hz)
        q_traj, qd_traj, _qdd, n_steps, _dur = joint_lspb_trajectory(
            q0, q_target, rate=1.0 / dt_s, v_max=0.5, a_max=3.0
        )
        for k in range(min(n_steps, 40)):
            step_arm_servo(
                ctx0.robot,
                ctx0.arm_dof_idx,
                q_traj[k],
                dt_s=dt_s,
                arm_servo=ctx0.arm_servo,
                target_qd=qd_traj[k],
                arm_controller=kin0,
            )
            ctx0.scene.step()
            step_arm_servo(
                ctx3.robot,
                ctx3.arm_dof_idx,
                q_traj[k],
                dt_s=dt_s,
                arm_servo=ctx3.arm_servo,
                target_qd=qd_traj[k],
                arm_controller=kin3,
            )
            ctx3.scene.step()
            res3 = ctx3.arm_collision_monitor.observe_step(dt_s=dt_s)
            assert not res3.triggered, f"unexpected C31 on xarm7 free-space step {k}: {res3.message}"
        q0_end = _arm_q_from_scene(ctx0)
        q3_end = _arm_q_from_scene(ctx3)
        np.testing.assert_allclose(q0_end, q3_end, atol=1e-6)


def test_clean_error_invalidates_rebound_and_respects_rebound_switch() -> None:
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl.dynamics is not None
    q0 = np.array([0.1, -0.4, -0.3, 0.0, 0.4, 0.0], dtype=np.float64)
    qd = np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    robot = _FakeRobot(6, ctrl.dynamics.frictionloss)
    robot.q = torch.as_tensor(q0, dtype=torch.float32).unsqueeze(0)
    robot.qd = torch.as_tensor(qd, dtype=torch.float32).unsqueeze(0)
    tau_nom = ctrl.dynamics.inverse_dynamics(q0, qd, np.zeros(6), include_friction=True)
    tau_bad = tau_nom.copy()
    tau_bad[0] += 25.0

    class _Scene:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    scene = _Scene()

    # 1. rebound_enabled=True -> triggers C31; AFTER clean_error(), manual execute_rebound must do 0 steps & 0 move
    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.10),
    )
    robot.tau = torch.as_tensor(tau_bad, dtype=torch.float32).unsqueeze(0)
    hit_res = None
    for _ in range(45):
        res = mon.observe_step(dt_s=0.004)
        if res.triggered:
            hit_res = res
            break
    assert hit_res is not None
    assert ctrl.has_latched_collision is True
    assert mon.triggered_result is hit_res

    assert ctrl.clean_error() == ERROR_NONE
    assert ctrl.has_latched_collision is False
    assert mon.triggered_result is None
    steps_before = scene.steps
    q_held_no_arg = mon.execute_rebound(scene, dt_s=0.004)
    q_held_with_stale_res = mon.execute_rebound(scene, dt_s=0.004, result=hit_res)
    assert scene.steps == steps_before == 0
    np.testing.assert_allclose(q_held_no_arg, q0, atol=1e-6)
    np.testing.assert_allclose(q_held_with_stale_res, q0, atol=1e-6)

    # 2. Active C31 latch with rebound_enabled=False -> manual execute_rebound still does 0 steps & 0 move
    mon_off = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(
            sensitivity=3, rebound_enabled=False, rebound_angle_rad=0.05, rebound_duration_s=0.10
        ),
    )
    hit_res2 = None
    for _ in range(45):
        res = mon_off.observe_step(dt_s=0.004)
        if res.triggered:
            hit_res2 = res
            break
    assert hit_res2 is not None
    assert ctrl.has_latched_collision is True
    assert mon_off.rebound_enabled is False
    q_held_disabled = mon_off.execute_rebound(scene, dt_s=0.004)
    q_held_disabled_explicit = mon_off.execute_rebound(scene, dt_s=0.004, result=hit_res2)
    assert scene.steps == 0
    np.testing.assert_allclose(q_held_disabled, q0, atol=1e-6)
    np.testing.assert_allclose(q_held_disabled_explicit, q0, atol=1e-6)


def test_packaging_hold_and_phase0_refuse_when_halted(monkeypatch: pytest.MonkeyPatch) -> None:
    import genesis as gs

    from ufactory.manipulation.packaging.simulation import ShowcaseRobotCtx, hold_robot_home, run_pick_place_cycle

    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw")
    assert ctrl.dynamics is not None
    q_cur = np.array([0.25, -0.3, -0.2, 0.0, 0.4, 0.0], dtype=np.float64)
    q_home = np.zeros(6, dtype=np.float64)
    robot = _FakeRobot(6, ctrl.dynamics.frictionloss)
    robot.q = torch.as_tensor(q_cur, dtype=torch.float32).unsqueeze(0)
    robot.qd = torch.full((1, 6), 0.4, dtype=torch.float32)

    tau_nom = ctrl.dynamics.inverse_dynamics(q_cur, np.full(6, 0.4), np.zeros(6), include_friction=True)
    robot.tau = torch.as_tensor(tau_nom + np.array([25.0, 0, 0, 0, 0, 0]), dtype=torch.float32).unsqueeze(0)
    mon = ArmCollisionMonitor(robot, list(range(6)), ctrl, ArmCollisionMonitorConfig(sensitivity=3))
    for _ in range(45):
        if mon.observe_step(dt_s=0.004).triggered:
            break
    assert ctrl.error_code == ERROR_COLLISION == 31
    assert ctrl.state == STATE_STOP

    class _Scene:
        def __init__(self) -> None:
            self.steps = 0

        def step(self) -> None:
            self.steps += 1

    scene = _Scene()
    dummy = SimpleNamespace()
    showcase_ctx = ShowcaseRobotCtx(
        ik_link=dummy,
        left_finger=dummy,
        right_finger=dummy,
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[],
        all_gripper_dof_idx=[],
        down_quat=torch.zeros((1, 4)),
        home_pos=[0.0, 0.0, 0.0],
        home_qpos_saved=torch.as_tensor(q_home, dtype=torch.float32).unsqueeze(0),
        arm_controller=ctrl,
        arm_collision_monitor=mon,
    )

    robot.commands.clear()
    with pytest.raises(RuntimeError, match="clean_error"):
        hold_robot_home(robot, scene, showcase_ctx, steps=200)
    assert scene.steps == 0
    # hold_stopped only issues current position q_cur, never q_home
    assert len(robot.commands) == 1
    np.testing.assert_allclose(robot.commands[-1], q_cur, atol=1e-6)

    captures: list[str] = []
    robot.commands.clear()
    with pytest.raises(RuntimeError, match="clean_error"):
        run_pick_place_cycle(
            scene,
            robot,
            dummy,
            SimpleNamespace(robot_key="xarm6_1305"),
            ctx=showcase_ctx,
            stop_after_phase0=True,
            capture_hook=captures.append,
        )
    assert scene.steps == 0
    assert captures == []
    assert len(robot.commands) == 1
    np.testing.assert_allclose(robot.commands[-1], q_cur, atol=1e-6)


def test_replay_sim_midrun_callback_halt_with_and_without_monitor_and_overload_separation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import genesis as gs

    from ufactory.control import ERROR_OVERLOAD, MODE_SERVO
    from ufactory.trajectory.segments import Program, Segment
    from ufactory.trajectory.sim_executor import replay_sim

    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    def _make_setup(sensitivity: int = 3, *, with_monitor: bool = True, check_torque_limits: bool = False):
        ctrl = ArmController.from_robot(
            "xarm6_1305",
            dynamics_profile="raw",
            collision_sensitivity=sensitivity,
            check_torque_limits=check_torque_limits,
            overload_duration_s=0.0,
        )
        assert ctrl.dynamics is not None

        class _TrackingRobot(_FakeRobot):
            def __init__(self) -> None:
                super().__init__(6, ctrl.dynamics.frictionloss)
                self.cmds: list[np.ndarray] = []

            def control_dofs_position(self, target, _idx):
                self.cmds.append(target.detach().cpu().numpy().reshape(-1).copy())

            def get_dofs_control_force(self, _idx):
                return torch.as_tensor(
                    ctrl.dynamics.inverse_dynamics(np.zeros(6), np.full(6, 0.5), np.zeros(6), include_friction=True),
                    dtype=torch.float32,
                ).unsqueeze(0)

        robot = _TrackingRobot()
        robot.qd = torch.full((1, 6), 0.5, dtype=torch.float32)
        scene = SimpleNamespace(steps=0)

        def _step() -> None:
            scene.steps += 1

        scene.step = _step
        mon = (
            ArmCollisionMonitor(robot, list(range(6)), ctrl, ArmCollisionMonitorConfig(sensitivity=sensitivity))
            if with_monitor
            else None
        )
        ctx = SimpleNamespace(
            robot=robot,
            scene=scene,
            ik_link=SimpleNamespace(get_pos=lambda: torch.tensor([[0.3, 0.1, 0.5]])),
            obj=SimpleNamespace(
                get_pos=lambda: torch.tensor([[0.4, -0.1, 0.2]]),
                get_vel=lambda: torch.zeros((1, 3)),
            ),
            arm_dof_idx=list(range(6)),
            gripper_dof_idx=[],
            all_gripper_dof_idx=[],
            gripper=SimpleNamespace(
                family="parallel",
                open_gap_m=0.08,
                closed_gap_m=0.0,
                open_pos=0.0,
                close_pos=1.0,
                has_actuated_joints=False,
                all_joint_names=(),
            ),
            home_qpos=np.zeros(6, dtype=np.float64),
            place_pos_base=(0.0, 0.0, 0.0),
            home_pos_base=(0.0, 0.0, 0.0),
            base_to_world=lambda p: list(p),
            arm_controller=ctrl,
            arm_collision_monitor=mon,
            arm_servo=None,
            arm_feedforward=False,
            sim_rate_hz=50.0,
        )
        return ctrl, robot, scene, mon, ctx

    n_seg = 10
    seg = Segment(
        kind="movej",
        duration=n_seg / 50.0,
        v_max=1.0,
        a_max=5.0,
        label="move",
        q_start=np.zeros(6, dtype=np.float64),
        q_end=np.full(6, 0.5, dtype=np.float64),
        q_samples=np.linspace(0.05, 0.5, n_seg)[:, None] * np.ones((1, 6)),
        samples_count=n_seg,
    )
    prog = Program(segments=[seg], rate=50.0, robot_key="xarm6_1305")

    def _trip_c31(ctrl_obj: ArmController) -> None:
        assert ctrl_obj.dynamics is not None
        q = np.zeros(6, dtype=np.float64)
        qd = np.full(6, 0.5, dtype=np.float64)
        tau_bad = ctrl_obj.dynamics.inverse_dynamics(q, qd, np.zeros(6)) + np.array([25.0, 0, 0, 0, 0, 0])
        for _ in range(45):
            if ctrl_obj.check_collision_feedback(q, qd, tau_measured_nm=tau_bad, dt_s=0.004).triggered:
                break

    # A. Monitor mounted + on_tick triggers C31 on tick=3 -> NO next-tick target is issued
    ctrl_a, robot_a, scene_a, _mon_a, ctx_a = _make_setup(with_monitor=True)
    rep_a = replay_sim(prog, ctx_a, on_tick=lambda _s, t: _trip_c31(ctrl_a) if t == 3 else None)
    assert rep_a.completed is False
    assert rep_a.error_code == ERROR_COLLISION == 31
    assert rep_a.phases[0].ticks == 4
    assert scene_a.steps == 4
    # Ticks 0..3 sent 4 targets + 1 hold_stopped(q=0) after callback halted
    assert len(robot_a.cmds) == 5
    np.testing.assert_allclose(robot_a.cmds[3], seg.q_samples[3], atol=1e-6)
    np.testing.assert_allclose(robot_a.cmds[4], np.zeros(6), atol=1e-6)

    # B. Monitor NOT mounted + on_tick triggers C31 on tick=3 -> stops immediately (never reports success)
    ctrl_b, robot_b, scene_b, _mon_b, ctx_b = _make_setup(with_monitor=False)
    rep_b = replay_sim(prog, ctx_b, on_tick=lambda _s, t: _trip_c31(ctrl_b) if t == 3 else None)
    assert rep_b.completed is False
    assert rep_b.error_code == ERROR_COLLISION == 31
    assert rep_b.phases[0].ticks == 4
    assert scene_b.steps == 4
    assert rep_b.collision_event is not None and rep_b.collision_event["triggered"] is True

    # C. Monitor NOT mounted + on_phase triggers C31 on final tick/segment with final_metric_settle_s=0.0
    ctrl_c, _r_c, _s_c, _m_c, ctx_c = _make_setup(with_monitor=False)
    rep_c = replay_sim(
        prog,
        ctx_c,
        final_metric_settle_s=0.0,
        on_phase=lambda _st, _sg: _trip_c31(ctrl_c),
    )
    assert rep_c.completed is False
    assert rep_c.error_code == ERROR_COLLISION == 31
    assert rep_c.timing_passed is False

    # D. sensitivity=0 + Mode 1 overload -> NOT misclassified as collision event
    ctrl_d, _r_d, _s_d, mon_d, ctx_d = _make_setup(sensitivity=0, with_monitor=True, check_torque_limits=True)
    assert mon_d is not None
    assert ctrl_d.set_mode(MODE_SERVO) == ERROR_NONE

    def _trip_overload(_seg, t: int) -> None:
        if t == 2:
            assert ctrl_d.set_servo_angle_j(np.array([0.0, 0.9, 0.0, 0.0, 0.0, 0.0]), dt_s=0.02) == ERROR_OVERLOAD

    rep_d = replay_sim(prog, ctx_d, on_tick=_trip_overload)
    assert rep_d.completed is False
    assert rep_d.error_code == ERROR_OVERLOAD == 31
    assert rep_d.collision_event is None
    assert mon_d._latched_halted_result().triggered is False


@pytest.fixture(params=["parallel", "g2"])
def collision_replay_250hz(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Inject a J1 collision at physics step 38 of a 50 Hz command stream."""
    import genesis as gs

    from ufactory.config.models import G2SimulationConfig
    from ufactory.trajectory.segments import Program, Segment

    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    obj_world = (0.45, -0.12, 0.85)
    link6_world = (0.38, 0.21, 0.92)

    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl.dynamics is not None

    class _SimRobot250(_FakeRobot):
        def get_dofs_position(self, idx):
            return torch.zeros((1, len(idx)), dtype=torch.float32)

        def get_dofs_velocity(self, idx):
            return torch.full((1, len(idx)), 0.5 if len(idx) == 6 else 0.0, dtype=torch.float32)

        def get_dofs_control_force(self, idx):
            if len(idx) != 6:
                return torch.zeros((1, len(idx)), dtype=torch.float32)
            tau = ctrl.dynamics.inverse_dynamics(np.zeros(6), np.full(6, 0.5), np.zeros(6), include_friction=True)  # type: ignore[union-attr]
            return torch.as_tensor(tau + np.array([25.0, 0, 0, 0, 0, 0]), dtype=torch.float32).unsqueeze(0)

    robot = _SimRobot250(6, ctrl.dynamics.frictionloss)
    scene = SimpleNamespace(step=lambda: None)
    mon = ArmCollisionMonitor(robot, list(range(6)), ctrl, ArmCollisionMonitorConfig(sensitivity=3))
    ctx = SimpleNamespace(
        robot=robot,
        scene=scene,
        ik_link=SimpleNamespace(get_pos=lambda: torch.tensor([list(link6_world)], dtype=torch.float32)),
        obj=SimpleNamespace(
            get_pos=lambda: torch.tensor([list(obj_world)], dtype=torch.float32),
            get_vel=lambda: torch.zeros((1, 3), dtype=torch.float32),
        ),
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[],
        all_gripper_dof_idx=[],
        gripper=SimpleNamespace(
            family="parallel",
            open_gap_m=0.08,
            closed_gap_m=0.0,
            open_pos=0.0,
            close_pos=1.0,
            has_actuated_joints=False,
            all_joint_names=(),
        ),
        home_qpos=np.zeros(6, dtype=np.float64),
        place_pos_base=(0.0, 0.0, 0.0),
        home_pos_base=(0.0, 0.0, 0.0),
        base_to_world=lambda p: list(p),
        arm_controller=ctrl,
        arm_collision_monitor=mon,
        arm_servo=None,
        arm_feedforward=False,
        sim_rate_hz=250.0,
    )
    seg = Segment(
        kind="movej",
        duration=1.0,
        v_max=1.0,
        a_max=5.0,
        label="transit",
        q_start=np.zeros(6, dtype=np.float64),
        q_end=np.full(6, 0.5, dtype=np.float64),
        q_samples=np.linspace(0.0, 0.5, 50)[:, None] * np.ones((1, 6)),
        samples_count=50,
    )
    prog = Program(segments=[seg], rate=50.0, robot_key="xarm6_1305")
    if request.param == "parallel":
        return prog, ctx, obj_world, link6_world

    unit_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    dummy_sensor = SimpleNamespace(read=lambda: torch.zeros((1, 3), dtype=torch.float32))
    ctx.g2_controller = SimpleNamespace(
        open_gap_mm=84.0,
        controller=SimpleNamespace(
            reference_gap_mm=torch.tensor([84.0]),
            force_lookup=lambda: SimpleNamespace(
                calibration_rpm=500.0,
                outside_calibration=False,
                force_n=35.0,
            ),
            position_mm=torch.tensor([84.0]),
            speed_percent=torch.tensor([50.0]),
            force_percent=torch.tensor([50.0]),
            requested_speed_mm_s=torch.tensor([50.0]),
            requested_speed_rpm=torch.tensor([500.0]),
        ),
        model=SimpleNamespace(
            static_force_n=lambda _lookup, _gap: 35.0,
            motor_torque_estimate_nm=lambda tau: float(tau),
        ),
        gap_mm=lambda: 84.0,
        reset=lambda _gap: None,
        send_command=lambda _cmd: None,
        apply=lambda _dt: SimpleNamespace(
            reference_gap_mm=torch.tensor([84.0]),
            torque_limit_nm=torch.tensor([5.0]),
            integral_torque_nm=torch.tensor([0.0]),
        ),
        sdk_position_counts=lambda _pos: 840,
        pad_centers=lambda: (
            torch.tensor([[link6_world[0], link6_world[1] - 0.04, link6_world[2]]], dtype=torch.float32),
            torch.tensor([[link6_world[0], link6_world[1] + 0.04, link6_world[2]]], dtype=torch.float32),
        ),
    )
    ctx.g2_settings = G2SimulationConfig()
    ctx.gripper.family = "g2"
    ctx.ik_link.get_quat = lambda: unit_quat
    ctx.left_finger = ctx.right_finger = SimpleNamespace(get_quat=lambda: unit_quat)
    ctx.left_contact_sensor = ctx.right_contact_sensor = dummy_sensor
    ctx.gripper_dof_idx = ctx.all_gripper_dof_idx = [6]
    ctx.home_qpos = np.zeros(7, dtype=np.float64)
    ctx.obj_pos_base = obj_world
    ctx.obj_size = (0.04, 0.04, 0.04)
    ctx.world_to_base = lambda p: np.asarray(p, dtype=np.float64)
    return prog, ctx, obj_world, link6_world


def test_substep_250hz_collision_report_csv_and_phase_snapshot_alignment(
    collision_replay_250hz, tmp_path: Path
) -> None:
    import csv

    from ufactory.trajectory.sim_executor import replay_sim

    prog, ctx, obj_world, link6_world = collision_replay_250hz
    csv_out = tmp_path / "collision.csv"
    rep = replay_sim(prog, ctx, csv_path=csv_out, sim_report_path=tmp_path / "collision.json")
    assert rep.completed is False
    assert rep.error_code == ERROR_COLLISION == 31
    assert rep.total_ticks == 8
    assert rep.total_duration == pytest.approx(0.152)
    assert rep.phases[0].duration == pytest.approx(0.152)
    assert rep.phases[0].obj_pos_mm == pytest.approx([v * 1000.0 for v in obj_world])
    assert rep.phases[0].link6_mm == pytest.approx([v * 1000.0 for v in link6_world])
    assert rep.collision_event is not None
    assert rep.collision_event["time_s"] == pytest.approx(0.152)
    assert rep.collision_event["substep"] == 3
    if ctx.gripper.family == "g2":
        with csv_out.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert float(rows[-1]["time_s"]) == pytest.approx(0.152)
        assert len(rows) == 8


@pytest.mark.parametrize("failed_pose", ["obj", "ik_link", "both"])
def test_c31_report_survives_persistent_pose_failure(collision_replay_250hz, tmp_path: Path, failed_pose: str) -> None:
    import json

    from ufactory.trajectory.sim_executor import replay_sim

    prog, ctx, obj_world, link6_world = collision_replay_250hz
    ctrl = ctx.arm_controller

    def fail_after_collision(read):
        def get_pos():
            if ctrl.has_latched_collision:
                raise RuntimeError("pose unavailable after C31")
            return read()

        return get_pos

    for name in ("obj", "ik_link"):
        if failed_pose in (name, "both"):
            entity = getattr(ctx, name)
            entity.get_pos = fail_after_collision(entity.get_pos)

    # The second attempt must return the latched C31 without executing any ticks.
    for phase, ticks in (("transit", 8), ("pre-replay", 0)):
        path = tmp_path / f"{phase}.json"
        rep = replay_sim(prog, ctx, csv_path=path.with_suffix(".csv"), sim_report_path=path)
        assert not rep.completed and not rep.timing_passed and not rep.transport_passed
        assert ctrl.state == STATE_STOP
        assert rep.error_code == ctrl.error_code == ERROR_COLLISION
        assert rep.total_ticks == ticks
        assert rep.collision_event["phase"] == phase
        if ticks:
            assert rep.collision_event["time_s"] == pytest.approx(0.152)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["error_code"] == 31
        assert saved["collision_event"] == rep.collision_event
        assert path.with_suffix(".csv").is_file()
        for name, metric, position in (("obj", "place_error_mm", obj_world), ("ik_link", "home_drift_mm", link6_world)):
            if failed_pose in (name, "both"):
                assert math.isnan(getattr(rep, metric))
                assert saved[metric] is None
            else:
                assert saved[metric] == getattr(rep, metric) == pytest.approx(np.linalg.norm(position) * 1000)


def test_final_pose_failure_propagates_without_an_earlier_fault(collision_replay_250hz) -> None:
    from ufactory.trajectory.segments import Program
    from ufactory.trajectory.sim_executor import replay_sim

    _, ctx, _, _ = collision_replay_250hz

    def unavailable():
        raise RuntimeError("final pose unavailable")

    ctx.obj.get_pos = unavailable
    # With no commands or settling steps, the first pose read is the final metric.
    with pytest.raises(RuntimeError, match="final pose unavailable"):
        replay_sim(Program(), ctx, final_metric_settle_s=0.0)
    assert ctx.arm_controller.error_code == ERROR_NONE


def test_hold_robot_home_midrun_c31_stops_immediately_with_and_without_monitor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import genesis as gs

    from ufactory.manipulation.packaging.simulation import ShowcaseRobotCtx, hold_robot_home

    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    q_cur = np.array([0.2, -0.3, -0.2, 0.0, 0.4, 0.0], dtype=np.float64)
    q_home = np.zeros(6, dtype=np.float64)

    # 1. With monitor attached: step 1 triggers C31 immediately -> stops at step 1, never sends 199 more targets
    ctrl_m = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl_m.dynamics is not None
    robot_m = _FakeRobot(6, ctrl_m.dynamics.frictionloss)
    robot_m.q = torch.as_tensor(q_cur, dtype=torch.float32).unsqueeze(0)
    robot_m.qd = torch.full((1, 6), 0.5, dtype=torch.float32)
    tau_bad = ctrl_m.dynamics.inverse_dynamics(q_cur, np.full(6, 0.5), np.zeros(6), include_friction=True)
    tau_bad[0] += 80.0
    robot_m.tau = torch.as_tensor(tau_bad, dtype=torch.float32).unsqueeze(0)
    mon_m = ArmCollisionMonitor(robot_m, list(range(6)), ctrl_m, ArmCollisionMonitorConfig(sensitivity=5))
    # Pre-accumulate credits up to 1 step before Lv1 trip (37/38 ticks at 250 Hz, duration_lv1_s=0.15s)
    for _ in range(37):
        res = mon_m.observe_step(dt_s=0.004)
        assert not res.triggered
    scene_m = SimpleNamespace(steps=0, step=lambda: setattr(scene_m, "steps", scene_m.steps + 1))
    ctx_m = ShowcaseRobotCtx(
        ik_link=SimpleNamespace(),
        left_finger=SimpleNamespace(),
        right_finger=SimpleNamespace(),
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[],
        all_gripper_dof_idx=[],
        down_quat=torch.zeros((1, 4)),
        home_pos=[0.0, 0.0, 0.0],
        home_qpos_saved=torch.as_tensor(q_home, dtype=torch.float32).unsqueeze(0),
        arm_controller=ctrl_m,
        arm_collision_monitor=mon_m,
    )

    robot_m.commands.clear()
    with pytest.raises(CollisionMonitorError):
        hold_robot_home(robot_m, scene_m, ctx_m, steps=200)
    assert scene_m.steps == 1
    assert ctrl_m.error_code == ERROR_COLLISION == 31
    assert ctrl_m.state == STATE_STOP
    # Step 1 home target + step 1 hold_stopped (2 commands total), NOT 200 home targets
    assert len(robot_m.commands) == 2

    # 2. Without monitor: external C31 latch on step 1 still aborts before issuing step 2..200
    ctrl_nom = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", collision_sensitivity=5)
    assert ctrl_nom.dynamics is not None
    robot_nom = _FakeRobot(6, ctrl_nom.dynamics.frictionloss)
    robot_nom.q = torch.as_tensor(q_cur, dtype=torch.float32).unsqueeze(0)
    scene_nom = SimpleNamespace(steps=0)

    def _step_and_trip() -> None:
        scene_nom.steps += 1
        qd = np.full(6, 0.5, dtype=np.float64)
        tau = ctrl_nom.dynamics.inverse_dynamics(q_cur, qd, np.zeros(6), include_friction=True)  # type: ignore[union-attr]
        tau[0] += 80.0
        for _ in range(45):
            if ctrl_nom.check_collision_feedback(q_cur, qd, tau_measured_nm=tau, dt_s=0.004).triggered:
                break

    scene_nom.step = _step_and_trip
    ctx_nom = ShowcaseRobotCtx(
        ik_link=SimpleNamespace(),
        left_finger=SimpleNamespace(),
        right_finger=SimpleNamespace(),
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[],
        all_gripper_dof_idx=[],
        down_quat=torch.zeros((1, 4)),
        home_pos=[0.0, 0.0, 0.0],
        home_qpos_saved=torch.as_tensor(q_home, dtype=torch.float32).unsqueeze(0),
        arm_controller=ctrl_nom,
        arm_collision_monitor=None,
    )
    robot_nom.commands.clear()
    with pytest.raises(RuntimeError, match="clean_error"):
        hold_robot_home(robot_nom, scene_nom, ctx_nom, steps=200)
    assert scene_nom.steps == 1
    assert len(robot_nom.commands) == 2


def test_stale_result_rejected_after_opposite_collision_and_duplicate_rebound() -> None:
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl.dynamics is not None
    q0 = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl.reset_state(q0, qd)
    tau_nom = ctrl.dynamics.inverse_dynamics(q0, qd, np.zeros(6), include_friction=True)

    class _PosTrackRobot(_FakeRobot):
        def control_dofs_position(self, target, _idx):
            super().control_dofs_position(target, _idx)
            self.q = target.clone()

    robot = _PosTrackRobot(6, ctrl.dynamics.frictionloss)
    robot.q = torch.as_tensor(q0, dtype=torch.float32).unsqueeze(0)
    robot.qd = torch.as_tensor(qd, dtype=torch.float32).unsqueeze(0)
    scene = SimpleNamespace(steps=0, step=lambda: setattr(scene, "steps", scene.steps + 1))
    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.10),
    )

    # First collision: positive tau_diff -> rebound_direction = -1.0
    tau_hit1 = tau_nom.copy()
    tau_hit1[0] += 25.0
    robot.tau = torch.as_tensor(tau_hit1, dtype=torch.float32).unsqueeze(0)
    hit1 = None
    for _ in range(45):
        res = mon.observe_step(dt_s=0.004)
        if res.triggered:
            hit1 = res
            break
    assert hit1 is not None
    assert hit1.rebound_direction == pytest.approx(-1.0)

    # Clear error and trigger opposite-direction collision -> rebound_direction = +1.0
    assert ctrl.clean_error() == ERROR_NONE
    mon.reset()
    tau_hit2 = tau_nom.copy()
    tau_hit2[0] -= 25.0
    robot.tau = torch.as_tensor(tau_hit2, dtype=torch.float32).unsqueeze(0)
    hit2 = None
    for _ in range(45):
        res = mon.observe_step(dt_s=0.004)
        if res.triggered:
            hit2 = res
            break
    assert hit2 is not None
    assert hit2.rebound_direction == pytest.approx(1.0)

    # Passing stale hit1 MUST be rejected (0 steps, 0 motion)
    mon.execute_rebound(scene, dt_s=0.004, result=hit1)
    assert scene.steps == 0
    assert float(robot.q[0, 0].item()) == pytest.approx(q0[0], abs=1e-6)

    # Current active hit2 executes 25 steps in +1.0 direction
    mon.execute_rebound(scene, dt_s=0.004, result=hit2)
    assert scene.steps == 25
    assert float(robot.q[0, 0].item()) == pytest.approx(q0[0] + 0.05, abs=1e-5)

    # Duplicate call with same hit2 MUST also do 0 steps
    scene.steps = 0
    mon.execute_rebound(scene, dt_s=0.004, result=hit2)
    assert scene.steps == 0
    assert float(robot.q[0, 0].item()) == pytest.approx(q0[0] + 0.05, abs=1e-5)


def test_non_integer_100hz_control_250hz_sim_timing_and_pre_rebound_trigger_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    import csv

    import genesis as gs

    from ufactory.config.models import G2SimulationConfig
    from ufactory.trajectory.g2_replay import _replay_calibrated
    from ufactory.trajectory.segments import Program, Segment
    from ufactory.trajectory.sim_executor import replay_sim

    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    obj_world = (0.45, -0.12, 0.85)

    # Part 1: 100 Hz control + 250 Hz sim (ratio 2.5 -> 2/3/2/3 steps), 38th physics step = 0.152 s
    def _make_100hz_g2_ctx(rebound: bool):
        ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
        assert ctrl.dynamics is not None

        class _StatefulG2Robot(_FakeRobot):
            def get_dofs_position(self, idx):
                if len(idx) == 6:
                    return self.q
                return torch.zeros((1, len(idx)), dtype=torch.float32)

            def get_dofs_velocity(self, idx):
                val = 0.5 if len(idx) == 6 else 0.0
                return torch.full((1, len(idx)), val, dtype=torch.float32)

            def get_dofs_control_force(self, idx):
                if len(idx) == 6:
                    tau = ctrl.dynamics.inverse_dynamics(  # type: ignore[union-attr]
                        self.q.detach().cpu().numpy().reshape(-1),
                        np.full(6, 0.5),
                        np.zeros(6),
                        include_friction=True,
                    )
                    return torch.as_tensor(tau + np.array([25.0, 0, 0, 0, 0, 0]), dtype=torch.float32).unsqueeze(0)
                return torch.zeros((1, len(idx)), dtype=torch.float32)

            def control_dofs_position(self, target, idx):
                if len(idx) == 6:
                    super().control_dofs_position(target, idx)
                    self.q = target.clone()

        robot = _StatefulG2Robot(6, ctrl.dynamics.frictionloss)
        mon = ArmCollisionMonitor(
            robot,
            list(range(6)),
            ctrl,
            ArmCollisionMonitorConfig(
                sensitivity=3, rebound_enabled=rebound, rebound_angle_rad=0.05, rebound_duration_s=0.10
            ),
        )
        unit_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        dummy_sensor = SimpleNamespace(read=lambda: torch.zeros((1, 3), dtype=torch.float32))
        dummy_adapter = SimpleNamespace(
            open_gap_mm=84.0,
            controller=SimpleNamespace(
                reference_gap_mm=torch.tensor([84.0]),
                force_lookup=lambda: SimpleNamespace(
                    calibration_rpm=500.0,
                    outside_calibration=False,
                    force_n=35.0,
                ),
                position_mm=torch.tensor([84.0]),
                speed_percent=torch.tensor([50.0]),
                force_percent=torch.tensor([50.0]),
                requested_speed_mm_s=torch.tensor([50.0]),
                requested_speed_rpm=torch.tensor([500.0]),
            ),
            model=SimpleNamespace(
                static_force_n=lambda _lookup, _gap: 35.0,
                motor_torque_estimate_nm=lambda tau: float(tau),
            ),
            gap_mm=lambda: 84.0,
            reset=lambda _gap: None,
            send_command=lambda _cmd: None,
            apply=lambda _dt: SimpleNamespace(
                reference_gap_mm=torch.tensor([84.0]),
                torque_limit_nm=torch.tensor([5.0]),
                integral_torque_nm=torch.tensor([0.0]),
            ),
            sdk_position_counts=lambda _pos: 840,
            pad_centers=lambda: (
                torch.tensor([[0.4, -0.04, 0.9]], dtype=torch.float32),
                torch.tensor([[0.4, 0.04, 0.9]], dtype=torch.float32),
            ),
        )
        ctx = SimpleNamespace(
            robot=robot,
            scene=SimpleNamespace(step=lambda: None),
            ik_link=SimpleNamespace(
                get_pos=lambda: torch.tensor([[0.4, float(np.sin(robot.q[0, 0].item())), 0.9]], dtype=torch.float32),
                get_quat=lambda: unit_quat,
            ),
            left_finger=SimpleNamespace(get_quat=lambda: unit_quat),
            right_finger=SimpleNamespace(get_quat=lambda: unit_quat),
            left_contact_sensor=dummy_sensor,
            right_contact_sensor=dummy_sensor,
            obj=SimpleNamespace(
                get_pos=lambda: torch.tensor([list(obj_world)], dtype=torch.float32),
                get_vel=lambda: torch.zeros((1, 3), dtype=torch.float32),
            ),
            arm_dof_idx=list(range(6)),
            gripper_dof_idx=[6],
            all_gripper_dof_idx=[6],
            gripper=SimpleNamespace(
                family="parallel",
                open_gap_m=0.08,
                closed_gap_m=0.0,
                open_pos=0.0,
                close_pos=1.0,
                has_actuated_joints=False,
                all_joint_names=(),
            ),
            home_qpos=np.zeros(7, dtype=np.float64),
            place_pos_base=(0.0, 0.0, 0.0),
            obj_pos_base=obj_world,
            obj_size=(0.04, 0.04, 0.04),
            home_pos_base=(0.4, 0.0, 0.9),
            base_to_world=lambda p: list(p),
            world_to_base=lambda p: np.asarray(p, dtype=np.float64),
            arm_controller=ctrl,
            arm_collision_monitor=mon,
            arm_servo=None,
            arm_feedforward=False,
            sim_rate_hz=250.0,
        )
        return ctx, robot, dummy_adapter

    # Two segments at 100 Hz: seg0 = 1 tick (2 phys steps = 0.008s), seg1 hits on 38th overall phys step (0.152s)
    seg0_q = np.array([[0.001, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64)
    seg0 = Segment(
        kind="movej",
        duration=0.01,
        v_max=1.0,
        a_max=5.0,
        label="lead",
        q_start=np.zeros(6, dtype=np.float64),
        q_end=seg0_q[0],
        q_samples=seg0_q,
        samples_count=1,
    )
    q1_end = 0.05
    seg1 = Segment(
        kind="movej",
        duration=0.5,
        v_max=1.0,
        a_max=5.0,
        label="transit",
        q_start=seg0_q[0],
        q_end=np.array([q1_end, 0.0, 0.0, 0.0, 0.0, 0.0]),
        q_samples=np.linspace(0.001, q1_end, 50)[:, None] * np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        samples_count=50,
    )
    prog100 = Program(segments=[seg0, seg1], rate=100.0, robot_key="xarm6_1305")

    ctx_sim, _rob_sim, _ = _make_100hz_g2_ctx(rebound=False)
    rep_sim = replay_sim(prog100, ctx_sim)
    assert rep_sim.completed is False
    assert rep_sim.error_code == ERROR_COLLISION == 31
    assert rep_sim.phases[0].duration == pytest.approx(0.008)
    assert rep_sim.phases[1].duration == pytest.approx(0.144)
    assert rep_sim.total_duration == pytest.approx(0.152)
    assert rep_sim.collision_event is not None
    assert rep_sim.collision_event["time_s"] == pytest.approx(0.152)

    ctx_g2, _rob_g2, adapter_g2 = _make_100hz_g2_ctx(rebound=False)
    csv_100 = tmp_path / "g2_100hz.csv"
    rep_g2 = _replay_calibrated(
        prog100,
        ctx_g2,
        adapter=adapter_g2,
        settings=G2SimulationConfig(),
        open_mm=84.0,
        physics_profile="g2_calibrated",
        physics_summary={},
        grip_deadline_fn=lambda *_a: 1.0,
        release_deadline_fn=lambda *_a: 1.0,
        csv_path=csv_100,
        sim_report_path=tmp_path / "g2_100hz.json",
    )
    assert rep_g2.phases[0].duration == pytest.approx(0.008)
    assert rep_g2.phases[1].duration == pytest.approx(0.144)
    assert rep_g2.total_duration == pytest.approx(0.152)
    assert rep_g2.collision_event is not None
    assert rep_g2.collision_event["time_s"] == pytest.approx(0.152)
    with csv_100.open(encoding="utf-8") as stream:
        rows_100 = list(csv.DictReader(stream))
    assert float(rows_100[-1]["time_s"]) == pytest.approx(0.152)

    # Part 2: rebound_enabled=True at 50 Hz control + 250 Hz sim -> CSV/phases capture pre-rebound trigger pose
    seg50 = Segment(
        kind="movej",
        duration=1.0,
        v_max=1.0,
        a_max=5.0,
        label="test",
        q_start=np.zeros(6, dtype=np.float64),
        q_end=np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
        q_samples=np.linspace(0.004, 0.2, 50)[:, None] * np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        samples_count=50,
    )
    prog50 = Program(segments=[seg50], rate=50.0, robot_key="xarm6_1305")
    # Substep 3 of tick 7 (0.028 + 3/5 * 0.004 = 0.0304 rad)
    expected_trigger_q1 = 0.028 + (3.0 / 5.0) * 0.004

    ctx_reb_sim, rob_reb_sim, _ = _make_100hz_g2_ctx(rebound=True)
    rep_reb_sim = replay_sim(prog50, ctx_reb_sim)
    assert rep_reb_sim.phases[0].duration == pytest.approx(0.152)
    assert rep_reb_sim.phases[0].link6_mm[1] == pytest.approx(math.sin(expected_trigger_q1) * 1000.0, abs=1e-2)
    # Scene robot ended rebounded (-0.05 rad)
    assert float(rob_reb_sim.q[0, 0].item()) == pytest.approx(expected_trigger_q1 - 0.05, abs=1e-4)

    ctx_reb_g2, rob_reb_g2, adapter_reb_g2 = _make_100hz_g2_ctx(rebound=True)
    csv_reb = tmp_path / "g2_rebound.csv"
    rep_reb_g2 = _replay_calibrated(
        prog50,
        ctx_reb_g2,
        adapter=adapter_reb_g2,
        settings=G2SimulationConfig(),
        open_mm=84.0,
        physics_profile="g2_calibrated",
        physics_summary={},
        grip_deadline_fn=lambda *_a: 1.0,
        release_deadline_fn=lambda *_a: 1.0,
        csv_path=csv_reb,
        sim_report_path=tmp_path / "g2_rebound.json",
    )
    assert rep_reb_g2.total_duration == pytest.approx(0.152)
    assert rep_reb_g2.phases[0].link6_mm[1] == pytest.approx(math.sin(expected_trigger_q1) * 1000.0, abs=1e-2)
    with csv_reb.open(encoding="utf-8") as stream:
        rows_reb = list(csv.DictReader(stream))
    assert float(rows_reb[-1]["time_s"]) == pytest.approx(0.152)
    assert float(rows_reb[-1]["arm_q1_rad"]) == pytest.approx(expected_trigger_q1, abs=1e-4)
    assert float(rows_reb[-1]["tool_base_y_mm"]) == pytest.approx(math.sin(expected_trigger_q1) * 1000.0, abs=1e-2)
    assert float(rob_reb_g2.q[0, 0].item()) == pytest.approx(expected_trigger_q1 - 0.05, abs=1e-4)


@pytest.mark.parametrize("persistent_sensor_failure", [False, True])
def test_on_trigger_sensor_exception_preserves_hold_rebound_and_c31_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path, persistent_sensor_failure: bool
) -> None:
    import json

    import genesis as gs

    from ufactory.config.models import G2SimulationConfig
    from ufactory.trajectory.g2_replay import _replay_calibrated
    from ufactory.trajectory.segments import Program, Segment

    monkeypatch.setattr(gs, "device", torch.device("cpu"), raising=False)
    monkeypatch.setattr(gs, "tc_float", torch.float32, raising=False)

    # Part 1: direct observe_and_raise with raising on_trigger hook (rebound False -> hold_stopped, True -> rebound)
    ctrl_hook = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl_hook.dynamics is not None
    q0 = np.zeros(6, dtype=np.float64)
    qd = np.full(6, 0.5, dtype=np.float64)
    ctrl_hook.reset_state(q0, qd)
    tau_nom = ctrl_hook.dynamics.inverse_dynamics(q0, qd, np.zeros(6), include_friction=True)
    tau_hit = tau_nom.copy()
    tau_hit[0] += 25.0

    class _HookRobot(_FakeRobot):
        def control_dofs_position(self, target, idx):
            super().control_dofs_position(target, idx)
            self.q = target.clone()

    rob_hook = _HookRobot(6, ctrl_hook.dynamics.frictionloss)
    rob_hook.q = torch.as_tensor(q0, dtype=torch.float32).unsqueeze(0)
    rob_hook.qd = torch.as_tensor(qd, dtype=torch.float32).unsqueeze(0)
    rob_hook.tau = torch.as_tensor(tau_hit, dtype=torch.float32).unsqueeze(0)
    scene_hook = SimpleNamespace(steps=0, step=lambda: setattr(scene_hook, "steps", scene_hook.steps + 1))
    mon_hold = ArmCollisionMonitor(
        rob_hook,
        list(range(6)),
        ctrl_hook,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=False),
    )

    def _raising_hook(_res) -> None:
        raise RuntimeError("injected on_trigger read failure")

    with pytest.raises(CollisionMonitorError) as exc_hold:
        for t in range(45):
            rob_hook.commands.clear()
            mon_hold.observe_and_raise(
                scene_hook,
                dt_s=0.004,
                phase="test",
                tick=t,
                on_trigger=_raising_hook,
            )
    assert exc_hold.value.error_code == ERROR_COLLISION == 31
    assert isinstance(exc_hold.value.on_trigger_error, RuntimeError)
    assert ctrl_hook.has_latched_collision is True
    assert ctrl_hook.state == STATE_STOP
    assert scene_hook.steps == 0
    assert len(rob_hook.commands) == 1
    np.testing.assert_allclose(rob_hook.commands[0], q0, atol=1e-6)

    assert ctrl_hook.clean_error() == ERROR_NONE
    mon_reb = ArmCollisionMonitor(
        rob_hook,
        list(range(6)),
        ctrl_hook,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.10),
    )
    with pytest.raises(CollisionMonitorError) as exc_reb:
        for t in range(45):
            mon_reb.observe_and_raise(
                scene_hook,
                dt_s=0.004,
                phase="test",
                tick=t,
                on_trigger=_raising_hook,
            )
    assert exc_reb.value.error_code == ERROR_COLLISION == 31
    assert isinstance(exc_reb.value.on_trigger_error, RuntimeError)
    assert scene_hook.steps == 25
    assert float(rob_hook.q[0, 0].item()) == pytest.approx(q0[0] - 0.05, abs=1e-5)

    # Part 2: replay_g2 where left_contact_sensor raises at trigger frame (C31 -> hold_stopped, error_code=31)
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl.dynamics is not None

    class _ReplaySensorFailRobot(_FakeRobot):
        def get_dofs_position(self, idx):
            if len(idx) == 6:
                return self.q
            return torch.zeros((1, len(idx)), dtype=torch.float32)

        def get_dofs_velocity(self, idx):
            val = 0.5 if len(idx) == 6 else 0.0
            return torch.full((1, len(idx)), val, dtype=torch.float32)

        def get_dofs_control_force(self, idx):
            if len(idx) == 6:
                tau = ctrl.dynamics.inverse_dynamics(  # type: ignore[union-attr]
                    self.q.detach().cpu().numpy().reshape(-1),
                    np.full(6, 0.5),
                    np.zeros(6),
                    include_friction=True,
                )
                return torch.as_tensor(tau + np.array([25.0, 0, 0, 0, 0, 0]), dtype=torch.float32).unsqueeze(0)
            return torch.zeros((1, len(idx)), dtype=torch.float32)

        def control_dofs_position(self, target, idx):
            if len(idx) == 6:
                super().control_dofs_position(target, idx)
                self.q = target.clone()

    robot = _ReplaySensorFailRobot(6, ctrl.dynamics.frictionloss)
    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=False),
    )

    sensor_reads = 0

    def _left_read():
        nonlocal sensor_reads
        sensor_reads += 1
        # Ticks 0..6 read 7 times; 8th read happens inside _on_trigger at 38th physics step (0.152 s).
        if sensor_reads == 8 or (persistent_sensor_failure and sensor_reads >= 8):
            raise RuntimeError("one simulated sensor read failure at C31")
        return torch.zeros((1, 3), dtype=torch.float32)

    unit_quat = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    dummy_adapter = SimpleNamespace(
        open_gap_mm=84.0,
        controller=SimpleNamespace(
            reference_gap_mm=torch.tensor([84.0]),
            force_lookup=lambda: SimpleNamespace(
                calibration_rpm=500.0,
                outside_calibration=False,
                force_n=35.0,
            ),
            position_mm=torch.tensor([84.0]),
            speed_percent=torch.tensor([50.0]),
            force_percent=torch.tensor([50.0]),
            requested_speed_mm_s=torch.tensor([50.0]),
            requested_speed_rpm=torch.tensor([500.0]),
        ),
        model=SimpleNamespace(
            static_force_n=lambda _lookup, _gap: 35.0,
            motor_torque_estimate_nm=lambda tau: float(tau),
        ),
        gap_mm=lambda: 84.0,
        reset=lambda _gap: None,
        send_command=lambda _cmd: None,
        apply=lambda _dt: SimpleNamespace(
            reference_gap_mm=torch.tensor([84.0]),
            torque_limit_nm=torch.tensor([5.0]),
            integral_torque_nm=torch.tensor([0.0]),
        ),
        sdk_position_counts=lambda _pos: 840,
        pad_centers=lambda: (
            torch.tensor([[0.4, -0.04, 0.9]], dtype=torch.float32),
            torch.tensor([[0.4, 0.04, 0.9]], dtype=torch.float32),
        ),
    )
    ctx = SimpleNamespace(
        robot=robot,
        scene=SimpleNamespace(step=lambda: None),
        ik_link=SimpleNamespace(
            get_pos=lambda: torch.tensor([[0.4, float(np.sin(robot.q[0, 0].item())), 0.9]], dtype=torch.float32),
            get_quat=lambda: unit_quat,
        ),
        left_finger=SimpleNamespace(get_quat=lambda: unit_quat),
        right_finger=SimpleNamespace(get_quat=lambda: unit_quat),
        left_contact_sensor=SimpleNamespace(read=_left_read),
        right_contact_sensor=SimpleNamespace(read=lambda: torch.zeros((1, 3), dtype=torch.float32)),
        obj=SimpleNamespace(
            get_pos=lambda: torch.tensor([[0.45, -0.12, 0.85]], dtype=torch.float32),
            get_vel=lambda: torch.zeros((1, 3), dtype=torch.float32),
        ),
        arm_dof_idx=list(range(6)),
        gripper_dof_idx=[6],
        all_gripper_dof_idx=[6],
        gripper=SimpleNamespace(
            family="g2",
            open_gap_m=0.084,
            closed_gap_m=0.0,
            open_pos=0.0,
            close_pos=1.0,
            has_actuated_joints=True,
            all_joint_names=(),
        ),
        home_qpos=np.zeros(7, dtype=np.float64),
        place_pos_base=(0.0, 0.0, 0.0),
        obj_pos_base=(0.45, -0.12, 0.85),
        obj_size=(0.04, 0.04, 0.04),
        home_pos_base=(0.4, 0.0, 0.9),
        base_to_world=lambda p: list(p),
        world_to_base=lambda p: np.asarray(p, dtype=np.float64),
        arm_controller=ctrl,
        arm_collision_monitor=mon,
        arm_servo=None,
        arm_feedforward=False,
        sim_rate_hz=250.0,
    )
    seg50 = Segment(
        kind="movej",
        duration=1.0,
        v_max=1.0,
        a_max=5.0,
        label="test",
        q_start=np.zeros(6, dtype=np.float64),
        q_end=np.array([0.1, 0.0, 0.0, 0.0, 0.0, 0.0]),
        q_samples=np.linspace(0.004, 0.2, 50)[:, None] * np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]),
        samples_count=50,
    )
    prog50 = Program(segments=[seg50], rate=50.0, robot_key="xarm6_1305")
    expected_trigger_q1 = 0.028 + (3.0 / 5.0) * 0.004

    report_path = tmp_path / f"sensor_fail_{persistent_sensor_failure}.json"
    rep = _replay_calibrated(
        prog50,
        ctx,
        adapter=dummy_adapter,
        settings=G2SimulationConfig(),
        open_mm=84.0,
        physics_profile="g2_calibrated",
        physics_summary={},
        grip_deadline_fn=lambda *_a: 1.0,
        release_deadline_fn=lambda *_a: 1.0,
        csv_path=tmp_path / f"sensor_fail_{persistent_sensor_failure}.csv",
        sim_report_path=report_path,
    )
    assert rep.completed is False
    assert rep.error_code == ERROR_COLLISION == 31
    assert ctrl.has_latched_collision is True
    assert ctrl.state == STATE_STOP
    # Last command sent by hold_stopped() matches trigger-frame joint angles (38 substeps = 7*5 + 3 commands + 1 hold)
    assert len(robot.commands) == 39
    assert float(robot.commands[-1][0]) == pytest.approx(expected_trigger_q1, abs=1e-6)
    assert rep.collision_event is not None
    assert rep.collision_event["triggered"] is True
    assert rep.collision_event["error_code"] == ERROR_COLLISION == 31
    assert rep.collision_event["time_s"] == pytest.approx(0.152)
    assert rep.phases[0].ticks == 8
    assert rep.phases[0].duration == pytest.approx(0.152)
    assert rep.phases[0].link6_mm[1] == pytest.approx(math.sin(expected_trigger_q1) * 1000.0, abs=1e-2)
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["error_code"] == 31
    assert saved["collision_event"]["triggered"] is True


def test_reset_observe_step_and_new_monitor_cannot_rebound_same_event() -> None:
    ctrl = ArmController.from_robot("xarm6_1305", dynamics_profile="raw", check_torque_limits=False)
    assert ctrl.dynamics is not None
    q0 = np.array([0.0, -0.4, -0.4, 0.0, 0.5, 0.0], dtype=np.float64)
    qd = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl.reset_state(q0, qd)
    tau_nom = ctrl.dynamics.inverse_dynamics(q0, qd, np.zeros(6), include_friction=True)

    class _PosTrackRobot(_FakeRobot):
        def control_dofs_position(self, target, _idx):
            super().control_dofs_position(target, _idx)
            self.q = target.clone()

    robot = _PosTrackRobot(6, ctrl.dynamics.frictionloss)
    robot.q = torch.as_tensor(q0, dtype=torch.float32).unsqueeze(0)
    robot.qd = torch.as_tensor(qd, dtype=torch.float32).unsqueeze(0)
    scene = SimpleNamespace(steps=0, step=lambda: setattr(scene, "steps", scene.steps + 1))
    mon = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.10),
    )

    tau_hit = tau_nom.copy()
    tau_hit[0] += 25.0
    robot.tau = torch.as_tensor(tau_hit, dtype=torch.float32).unsqueeze(0)
    hit1 = None
    for _ in range(45):
        res = mon.observe_step(dt_s=0.004)
        if res.triggered:
            hit1 = res
            break
    assert hit1 is not None
    assert ctrl.latched_collision_rebounded is False

    # First rebound executes 25 steps (-0.05 rad)
    mon.execute_rebound(scene, dt_s=0.004, result=hit1)
    assert scene.steps == 25
    assert ctrl.latched_collision_rebounded is True
    assert float(robot.q[0, 0].item()) == pytest.approx(q0[0] - 0.05, abs=1e-5)

    # Without clean_error(): monitor.reset() -> observe_step() -> execute_rebound() MUST do 0 steps
    scene.steps = 0
    mon.reset()
    repeat_res = mon.observe_step(dt_s=0.004)
    assert repeat_res is hit1
    mon.execute_rebound(scene, dt_s=0.004)
    mon.execute_rebound(scene, dt_s=0.004, result=hit1)
    assert scene.steps == 0
    assert float(robot.q[0, 0].item()) == pytest.approx(q0[0] - 0.05, abs=1e-5)

    # Without clean_error(): a freshly constructed second ArmCollisionMonitor MUST also do 0 steps
    mon2 = ArmCollisionMonitor(
        robot,
        list(range(6)),
        ctrl,
        ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=True, rebound_angle_rad=0.05, rebound_duration_s=0.10),
    )
    mon2.observe_step(dt_s=0.004)
    mon2.execute_rebound(scene, dt_s=0.004)
    mon2.execute_rebound(scene, dt_s=0.004, result=hit1)
    assert scene.steps == 0
    assert float(robot.q[0, 0].item()) == pytest.approx(q0[0] - 0.05, abs=1e-5)

    # After clean_error(), a genuinely new collision CAN rebound once
    assert ctrl.clean_error() == ERROR_NONE
    assert ctrl.latched_collision_rebounded is False
    mon.reset()
    hit2 = None
    for _ in range(45):
        res = mon.observe_step(dt_s=0.004)
        if res.triggered:
            hit2 = res
            break
    assert hit2 is not None
    assert hit2 is not hit1
    mon.execute_rebound(scene, dt_s=0.004)
    assert scene.steps == 25
    assert float(robot.q[0, 0].item()) == pytest.approx(q0[0] - 0.10, abs=1e-5)

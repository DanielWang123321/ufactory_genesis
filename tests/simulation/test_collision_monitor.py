"""Unit and closed-loop Genesis physics tests for ArmCollisionMonitor (C31)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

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
    with pytest.raises(ValueError):
        ArmCollisionMonitorConfig(velocity_gate="invalid")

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
            mon.observe_and_raise(scene, dt_s=0.02, target_qd_rad_s=qd, phase="movej", tick=tick)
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
    return scene, robot, dof_idx, servo, ctrl


@pytest.mark.gpu
@pytest.mark.parametrize("dynamics_profile", ["compensated", "raw"])
def test_genesis_freespace_movej_has_zero_false_c31_triggers(dynamics_profile: str) -> None:
    gs = pytest.importorskip("genesis")
    dt_s = 0.02
    q0 = np.array([0.0, -0.5, -0.3, 0.0, 0.8, 0.0], dtype=np.float64)
    q1 = np.array([0.45, -0.2, -0.55, 0.25, 0.55, -0.3], dtype=np.float64)
    q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(q0, q1, rate=1.0 / dt_s, v_max=0.6, a_max=3.0)

    with GenesisRuntimeManager.for_backend("gpu"):
        scene, robot, dof_idx, servo, ctrl = _setup_genesis_arm(
            gs,
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile=dynamics_profile,
            q_init=q0,
            dt_s=dt_s,
            substeps=8,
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
            res = monitor.observe_step(dt_s=dt_s, target_qd_rad_s=qd_traj[k])
            assert not res.triggered, f"unexpected C31 at step {k} ({dynamics_profile}): {res.message}"

        # Settle hold after motion
        zero_qd = np.zeros(6, dtype=np.float64)
        for _ in range(25):
            step_arm_servo(robot, dof_idx, q1, dt_s=dt_s, arm_servo=servo, target_qd=zero_qd, arm_controller=ctrl)
            scene.step()
            res = monitor.observe_step(dt_s=dt_s, target_qd_rad_s=zero_qd)
            assert not res.triggered
        assert ctrl.error_code == ERROR_NONE
        assert ctrl.state == STATE_READY


@pytest.mark.gpu
def test_genesis_rigid_obstacle_collision_rebound_low_speed_press_and_sensitivity_zero() -> None:
    gs = pytest.importorskip("genesis")
    dt_s = 0.02
    # Sweep joint1 from 0.0 -> +0.8 rad with extended arm; link6 sweeps across y > 0.14 m.
    q_start = np.array([0.0, 0.35, -0.55, 0.0, 0.2, 0.0], dtype=np.float64)
    ctrl_probe = ArmController.from_robot("xarm6_1305", urdf_path=robot_urdf("xarm6"))
    q_hit = q_start.copy()
    q_hit[0] = 0.45
    ee_hit = ctrl_probe.chain.forward_matrix(q_hit, include_tcp=False)[:3, 3]
    obstacle_pos = (float(ee_hit[0]), float(ee_hit[1]), float(ee_hit[2]))

    with GenesisRuntimeManager.for_backend("gpu"):
        # 1. Normal speed into rigid obstacle at sensitivity=3 -> triggers C31 & rebound unloads contact
        scene, robot, dof_idx, servo, ctrl = _setup_genesis_arm(
            gs,
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile="raw",
            q_init=q_start,
            dt_s=dt_s,
            substeps=8,
            obstacle_pos=obstacle_pos,
            obstacle_size=(0.12, 0.08, 0.25),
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
        q_target = q_start.copy()
        q_target[0] = 0.85
        q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(
            q_start, q_target, rate=1.0 / dt_s, v_max=0.6, a_max=4.0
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
            res = monitor.observe_step(dt_s=dt_s, target_qd_rad_s=qd_traj[k])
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

        # 2. Sensitivity 0 (disabled) on same obstacle impact -> never triggers C31
        robot.set_dofs_position(q_start.astype(np.float32), dof_idx)
        robot.set_dofs_velocity(np.zeros(6, dtype=np.float32), dof_idx)
        reset_arm_servo(servo, q_start, arm_controller=ctrl, seed_gravity_integral=True)
        ctrl.clean_error()
        monitor_off = ArmCollisionMonitor(robot, dof_idx, ctrl, ArmCollisionMonitorConfig(sensitivity=0))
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
            res = monitor_off.observe_step(dt_s=dt_s, target_qd_rad_s=qd_traj[k])
            assert not res.triggered
        assert ctrl.error_code == ERROR_NONE

        # 3. Ultra-low-speed pressing (0.005 rad/s) from just outside contact:
        #    builds >10 Nm contact residual yet C31 credit stays 0 due to <=0.01 rad/s gate
        q_near = q_start.copy()
        q_near[0] = q_before_rebound - 0.001
        robot.set_dofs_position(q_near.astype(np.float32), dof_idx)
        robot.set_dofs_velocity(np.zeros(6, dtype=np.float32), dof_idx)
        reset_arm_servo(servo, q_near, arm_controller=ctrl, seed_gravity_integral=True)
        for _ in range(5):
            step_arm_servo(
                robot,
                dof_idx,
                q_near,
                dt_s=dt_s,
                arm_servo=servo,
                target_qd=np.zeros(6, dtype=np.float64),
                arm_controller=ctrl,
            )
            scene.step()
        ctrl.clean_error()
        monitor_press = ArmCollisionMonitor(robot, dof_idx, ctrl, ArmCollisionMonitorConfig(sensitivity=3))
        press_speed = 0.005
        press_qd = np.array([press_speed, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        q_cmd = q_near.copy()
        max_tau_diff_j0 = 0.0
        for _ in range(160):
            q_cmd[0] += press_speed * dt_s
            step_arm_servo(
                robot,
                dof_idx,
                q_cmd,
                dt_s=dt_s,
                arm_servo=servo,
                target_qd=press_qd,
                arm_controller=ctrl,
            )
            scene.step()
            res = monitor_press.observe_step(dt_s=dt_s, target_qd_rad_s=press_qd)
            max_tau_diff_j0 = max(max_tau_diff_j0, float(res.tau_diff_nm[0]))
            assert not res.triggered
            assert float(res.credits[0]) == 0.0
        assert max_tau_diff_j0 > 10.0
        assert ctrl.error_code == ERROR_NONE


@pytest.mark.gpu
def test_genesis_unmodeled_payload_mismatch_triggers_c31(tmp_path: Path) -> None:
    gs = pytest.importorskip("genesis")
    dt_s = 0.02
    urdf_heavy = _build_xarm6_unmodeled_payload_urdf(tmp_path, mass_kg=4.0)
    q0 = np.array([0.0, 0.7, -0.7, 0.0, 0.0, 0.0], dtype=np.float64)
    q1 = np.array([0.0, 1.0, -0.7, 0.0, 0.0, 0.0], dtype=np.float64)
    q_traj, qd_traj, _qdd_traj, n_steps, _dur = joint_lspb_trajectory(q0, q1, rate=1.0 / dt_s, v_max=0.5, a_max=3.0)

    with GenesisRuntimeManager.for_backend("gpu"):
        scene, robot, dof_idx, servo, _ctrl_full = _setup_genesis_arm(
            gs,
            urdf_path=urdf_heavy,
            dynamics_profile="raw",
            q_init=q0,
            dt_s=dt_s,
            substeps=8,
        )
        # Controller assumes bare arm (0 kg payload) while Genesis arm carries unmodeled 4 kg payload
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
            res = monitor.observe_step(dt_s=dt_s, target_qd_rad_s=qd_traj[k])
            if res.triggered:
                triggered = True
                break
        assert triggered
        assert ctrl_unmodeled.error_code == ERROR_COLLISION == 31
        assert ctrl_unmodeled.state == STATE_STOP

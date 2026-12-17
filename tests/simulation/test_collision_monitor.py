"""Unit and closed-loop Genesis physics tests for ArmCollisionMonitor (C31)."""

from __future__ import annotations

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
            res = monitor.observe_step(dt_s=dt_s)
            assert not res.triggered, f"unexpected C31 at step {k} ({dynamics_profile}): {res.message}"

        # Settle hold after motion
        zero_qd = np.zeros(6, dtype=np.float64)
        for _ in range(25):
            step_arm_servo(robot, dof_idx, q1, dt_s=dt_s, arm_servo=servo, target_qd=zero_qd, arm_controller=ctrl)
            scene.step()
            res = monitor.observe_step(dt_s=dt_s)
            assert not res.triggered
        assert ctrl.error_code == ERROR_NONE
        assert ctrl.state == STATE_READY


@pytest.mark.gpu
def test_genesis_rigid_obstacle_collision_rebound_low_speed_press_and_sensitivity_zero() -> None:
    gs = pytest.importorskip("genesis")
    dt_s = 0.02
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

    with GenesisRuntimeManager.for_backend("gpu"):
        # 1. Normal speed into sliding heavy obstacle at sensitivity=3 -> triggers C31 on joint0 & rebound unloads contact
        scene, robot, dof_idx, servo, ctrl = _setup_genesis_arm(
            gs,
            urdf_path=robot_urdf("xarm6"),
            dynamics_profile="raw",
            q_init=q_start,
            dt_s=dt_s,
            substeps=8,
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
            substeps=8,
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
            substeps=8,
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
        for _ in range(5):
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
        for _ in range(160):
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
    from ufactory.simulation import ArmCollisionMonitorConfig

    cfg = load_runtime_config("xarm7", overrides={"motion.rate_hz": 100.0, "motion.allow_approx_motion": True})
    urdf_init, _, _ = _model_and_hashes(cfg, None, None)

    with GenesisRuntimeManager(cfg.simulation):
        ctrl0 = build_arm_controller(cfg, urdf_init)
        ctx0 = _build_ik_scene(cfg, calibration=None, calibrated_g2=True, arm_controller=ctrl0, collision_sensitivity=0)
        kin0, _ = _backends(cfg, Path(ctx0.robot_urdf_path), calibrated_g2=True)
        ctx0.arm_controller = kin0
        q0 = _arm_q_from_scene(ctx0)

        ctrl3 = build_arm_controller(cfg, urdf_init)
        ctx3 = _build_ik_scene(cfg, calibration=None, calibrated_g2=True, arm_controller=ctrl3, collision_sensitivity=0)
        kin3, _ = _backends(cfg, Path(ctx3.robot_urdf_path), calibrated_g2=True)
        ctx3.arm_controller = kin3
        ctx3.arm_collision_monitor = ArmCollisionMonitor(
            ctx3.robot,
            ctx3.arm_dof_idx,
            kin3,
            ArmCollisionMonitorConfig(sensitivity=3, rebound_enabled=False),
        )
        q3 = _arm_q_from_scene(ctx3)

        np.testing.assert_allclose(q0, q3, atol=1e-12)
        assert ctx0.arm_controller.servo_rate_hz == pytest.approx(100.0)
        assert ctx3.arm_controller.servo_rate_hz == pytest.approx(100.0)
        assert ctx0.arm_controller.is_approx_motion is True
        assert ctx3.arm_controller.is_approx_motion is True
        assert ctx3.arm_controller.dynamics is not None
        assert ctx3.arm_controller.dynamics.dynamics_profile == cfg.arm.dynamics_profile

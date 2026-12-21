"""Unit and Genesis GPU tests for the batched Torch motor servo drive (JointServoDrive)."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ufactory.config import load_runtime_config  # noqa: E402
from ufactory.control import ArmController  # noqa: E402
from ufactory.dynamics.probe import make_rigid_options  # noqa: E402
from ufactory.robots import robot_urdf  # noqa: E402
from ufactory.robots.runtime import get_robot_runtime_profile  # noqa: E402
from ufactory.simulation import (  # noqa: E402
    JOINT_SERVO_LAG_PRESETS,
    JointServoConfig,
    JointServoDrive,
    reset_arm_servo,
    step_arm_servo,
)

CANONICAL_ROBOTS = ("lite6", "xarm5_1305", "xarm6_1305", "xarm7_1305", "uf850")


def test_presets_and_config_validation() -> None:
    assert set(JOINT_SERVO_LAG_PRESETS.keys()) == set(CANONICAL_ROBOTS)
    assert JOINT_SERVO_LAG_PRESETS["lite6"].delay_ms == (32.0, 36.0, 36.0, 20.0, 36.0, 20.0)
    assert JOINT_SERVO_LAG_PRESETS["xarm6_1305"].lpf_tau_ms == (54.0, 56.0, 56.0, 62.0, 62.0, 62.0)
    assert JOINT_SERVO_LAG_PRESETS["uf850"].delay_ms[:3] == (20.0, 20.0, 20.0)
    for rkey in CANONICAL_ROBOTS:
        rt = get_robot_runtime_profile(rkey)
        spec = JOINT_SERVO_LAG_PRESETS[rkey]
        assert len(spec.delay_ms) == rt.model.dof
        assert len(spec.lpf_tau_ms) == rt.model.dof
        assert all(d > 0.0 for d in spec.delay_ms)
        assert all(tau > 0.0 for tau in spec.lpf_tau_ms)

        drv = JointServoDrive.from_runtime_profile(rt, enable_delay=True, enable_integral=True)
        assert drv.dof == rt.model.dof

    # Alias key resolves preset via get_profile_key_for_robot_name
    drv_alias = JointServoDrive.from_runtime_profile(
        get_robot_runtime_profile("xarm6"),
        enable_delay=True,
    )
    assert drv_alias.dof == 6

    with pytest.raises(ValueError):
        JointServoConfig(kp=(), kv=(), effort_limits=())
    with pytest.raises(ValueError):
        JointServoConfig(kp=(0.0,), kv=(1.0,), effort_limits=(10.0,))
    with pytest.raises(ValueError):
        JointServoConfig(kp=(10.0,), kv=(-1.0,), effort_limits=(10.0,))
    with pytest.raises(ValueError):
        JointServoConfig(kp=(10.0, 10.0), kv=(1.0,), effort_limits=(10.0, 10.0))
    with pytest.raises(ValueError):
        JointServoConfig(kp=(10.0,), kv=(1.0,), effort_limits=(10.0,), integral_time_s=0.0)
    with pytest.raises(ValueError):
        JointServoConfig(kp=(10.0,), kv=(1.0,), effort_limits=(10.0,), delay_ms=(-0.5,))
    with pytest.raises(ValueError):
        JointServoConfig(kp=(10.0,), kv=(1.0,), effort_limits=(10.0,), lpf_tau_ms=(1.0, 2.0))
    with pytest.raises(ValueError):
        JointServoConfig(kp=(10.0,), kv=(1.0,), effort_limits=(10.0,), velocity_limit_rad_s=(0.0,))
    with pytest.raises(ValueError):
        JointServoDrive.from_runtime_profile(get_robot_runtime_profile("xarm6"), integral_limit_ratio=-0.1)
    with pytest.raises(ValueError):
        JointServoDrive(JointServoConfig(kp=(10.0,), kv=(1.0,), effort_limits=(10.0,)), num_envs=0)


def test_fractional_delay_and_first_order_lpf() -> None:
    # Fractional delay: 6 ms at dt=4 ms = 1.5 samples linear interpolation
    cfg_delay = JointServoConfig(
        kp=(100.0,),
        kv=(10.0,),
        effort_limits=(50.0,),
        integral_time_s=None,
        delay_ms=(6.0,),
        lpf_tau_ms=(0.0,),
    )
    drv = JointServoDrive(cfg_delay, dtype=torch.float64)
    drv.reset(initial_q=[0.0])

    dt = 0.004
    zero_x = torch.zeros((1, 1), dtype=torch.float64)
    out0 = drv.step([1.0], zero_x, zero_x, dt_s=dt)
    out1 = drv.step([1.0], zero_x, zero_x, dt_s=dt)
    out2 = drv.step([1.0], zero_x, zero_x, dt_s=dt)
    assert out0.filtered_target_q_rad.item() == pytest.approx(0.0)
    assert out1.filtered_target_q_rad.item() == pytest.approx(0.5)
    assert out2.filtered_target_q_rad.item() == pytest.approx(1.0)
    assert out2.filtered_target_qd_rad_s.item() == pytest.approx(0.5 / dt)

    with pytest.raises(ValueError):
        drv.step([1.0], zero_x, zero_x, dt_s=0.0)

    # First-order LPF: alpha = dt / (tau + dt) = 0.2
    cfg_lpf = JointServoConfig(
        kp=(100.0,),
        kv=(10.0,),
        effort_limits=(50.0,),
        integral_time_s=None,
        delay_ms=(0.0,),
        lpf_tau_ms=(16.0,),
    )
    drv_lpf = JointServoDrive(cfg_lpf, dtype=torch.float64)
    drv_lpf.reset(initial_q=[0.0])
    alpha = dt / (0.016 + dt)
    for k in range(1, 6):
        out = drv_lpf.step([1.0], zero_x, zero_x, dt_s=dt)
        expected = 1.0 - (1.0 - alpha) ** k
        assert out.filtered_target_q_rad.item() == pytest.approx(expected, abs=1e-12)


def test_cascaded_ppi_eliminates_constant_load_droop() -> None:
    dt = 0.002
    kp, kv = 500.0, 50.0
    inertia, damping, tau_ext = 1.0, 2.0, -25.0
    q_target = 0.5

    def simulate(enable_integral: bool) -> float:
        cfg = JointServoConfig(
            kp=(kp,),
            kv=(kv,),
            effort_limits=(100.0,),
            integral_time_s=(0.05 if enable_integral else None),
            integral_limit_nm=(100.0,),
        )
        drv = JointServoDrive(cfg, dtype=torch.float64)
        drv.reset(initial_q=[0.0])
        q, qd = 0.0, 0.0
        for _ in range(800):
            out = drv.step([q_target], [q], [qd], dt_s=dt, target_qd=[0.0])
            q_ref = float(out.position_ref_rad.item())
            qd_ref = float(out.velocity_ref_rad_s.item())
            tau_motor = np.clip(kp * (q_ref - q) + kv * (qd_ref - qd), -100.0, 100.0)
            qdd = (tau_motor + tau_ext - damping * qd) / inertia
            qd += qdd * dt
            q += qd * dt
        return q

    q_pd = simulate(enable_integral=False)
    q_ppi = simulate(enable_integral=True)
    assert abs(q_pd - q_target) == pytest.approx(abs(tau_ext) / kp, abs=2e-3)
    assert abs(q_ppi - q_target) < 1e-4


def test_conditional_anti_windup() -> None:
    cfg = JointServoConfig(
        kp=(100.0,),
        kv=(10.0,),
        effort_limits=(10.0,),
        integral_time_s=0.02,
        integral_limit_nm=(10.0,),
        velocity_limit_rad_s=(20.0,),
    )
    drv = JointServoDrive(cfg, dtype=torch.float64)
    drv.reset(initial_q=[0.0], initial_tau_i=[8.0])

    # Saturated positive total torque with positive v_err -> integral freezes at 8.0 Nm
    out_sat = drv.step([1.0], [0.0], [0.0], dt_s=0.004)
    assert out_sat.integral_torque_nm.item() == pytest.approx(8.0)

    # Now supply large positive tau_ff (+15.0) while actual_qd exceeds v_ref (v_err < 0):
    # |cand_tot| > 10.0 yet v_err * cand_tot < 0, so conditional anti-windup allows unwinding.
    out_unwind = drv.step([0.1], [0.0], [2.0], dt_s=0.004, feedforward_torque_nm=[15.0])
    assert out_unwind.integral_torque_nm.item() < 8.0


def test_batched_partial_reset_and_delay_reseeding() -> None:
    num_envs = 64
    rt = get_robot_runtime_profile("xarm6_1305")
    drv = JointServoDrive.from_runtime_profile(
        rt,
        enable_delay=True,
        enable_integral=True,
        integral_time_s=0.05,
        num_envs=num_envs,
        device="cpu",
        dtype=torch.float64,
    )

    # Empty reset masks/indices are no-ops
    drv.reset(torch.zeros(num_envs, dtype=torch.bool))
    drv.reset([])

    q_init = torch.linspace(-0.4, 0.4, num_envs, dtype=torch.float64).unsqueeze(1).expand(num_envs, 6).clone()
    drv.reset(initial_q=q_init)
    act_qd = torch.zeros((num_envs, 6), dtype=torch.float64)

    for k in range(15):
        q_cmd = q_init + 0.05 * math.sin(k * 0.2)
        drv.step(q_cmd, q_init - 0.02, act_qd, dt_s=0.004)

    before_i = drv.integral_torque_nm.clone()
    assert torch.all(before_i.abs() > 0.0)

    # Partial reset even envs with explicit initial_q; odd envs keep their state
    even_idx = torch.arange(0, num_envs, 2, dtype=torch.long)
    q_even = torch.full((len(even_idx), 6), 0.25, dtype=torch.float64)
    drv.reset(even_idx, initial_q=q_even)
    assert torch.allclose(drv.integral_torque_nm[even_idx], torch.zeros_like(q_even))
    assert torch.allclose(drv.integral_torque_nm[1::2], before_i[1::2])

    # Partial reset odd envs WITHOUT initial_q (must re-seed delay/LPF from next cmd_q)
    odd_mask = torch.zeros(num_envs, dtype=torch.bool)
    odd_mask[1::2] = True
    drv.reset(odd_mask, initial_q=None)
    assert torch.allclose(drv.integral_torque_nm[1::2], torch.zeros((num_envs // 2, 6), dtype=torch.float64))

    next_cmd = torch.zeros((num_envs, 6), dtype=torch.float64)
    next_cmd[even_idx] = 0.25
    next_cmd[odd_mask] = -0.35
    out_after = drv.step(next_cmd, next_cmd, act_qd, dt_s=0.004)
    assert torch.allclose(out_after.filtered_target_q_rad[even_idx], torch.full_like(q_even, 0.25))
    assert torch.allclose(out_after.filtered_target_q_rad[odd_mask], torch.full_like(q_even, -0.35))


def test_degenerate_bias_and_apply_batch_shapes() -> None:
    cfg = JointServoConfig(kp=(100.0, 200.0), kv=(10.0, 20.0), effort_limits=(50.0, 50.0), integral_time_s=None)
    drv_single = JointServoDrive(cfg, num_envs=1, dtype=torch.float64)
    out_s = drv_single.step(
        [0.5, -0.2],
        [0.4, -0.3],
        [0.0, 0.0],
        dt_s=0.02,
        target_qd=[0.1, -0.1],
        feedforward_torque_nm=[10.0, -40.0],
    )
    assert torch.allclose(
        out_s.position_ref_rad[0],
        torch.tensor([0.5 + 10.0 / 100.0, -0.2 - 40.0 / 200.0], dtype=torch.float64),
    )
    assert torch.allclose(out_s.velocity_ref_rad_s[0], torch.tensor([0.1, -0.1], dtype=torch.float64))

    seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []

    def capture(n_envs: int):
        return SimpleNamespace(
            n_envs=n_envs,
            control_dofs_position_velocity=lambda p, v, _idx: seen.append((tuple(p.shape), tuple(v.shape))),
        )

    drv_single.apply(capture(0), [0, 1], out_s)
    assert seen[-1] == ((2,), (2,))

    drv_batch = JointServoDrive(cfg, num_envs=4, dtype=torch.float64)
    out_b = drv_batch.step(
        torch.zeros((4, 2), dtype=torch.float64),
        torch.zeros((4, 2), dtype=torch.float64),
        torch.zeros((4, 2), dtype=torch.float64),
        dt_s=0.02,
    )
    drv_batch.apply(capture(4), [0, 1], out_b)
    assert seen[-1] == ((4, 2), (4, 2))


def test_resolved_runtime_config_and_shared_helpers() -> None:
    cfg = load_runtime_config("xarm6", task="packaging_showcase")

    drv = JointServoDrive.from_runtime_profile(cfg, enable_delay=False, dtype=torch.float64)
    expected_kp = torch.tensor(cfg.arm.kp, dtype=torch.float64)
    assert torch.allclose(drv.kp, expected_kp)

    recorded: dict[str, object] = {}

    class _FakeEntity:
        n_envs = 1

        def set_dofs_kp(self, values, _idx):
            recorded["kp"] = np.asarray(values, dtype=np.float64)

        def set_dofs_kv(self, values, _idx):
            recorded["kv"] = np.asarray(values, dtype=np.float64)

        def set_dofs_force_range(self, lo, hi, _idx):
            recorded["lo"] = np.asarray(lo, dtype=np.float64)
            recorded["hi"] = np.asarray(hi, dtype=np.float64)

        def set_dofs_armature(self, values, _idx):
            recorded["armature"] = np.asarray(values, dtype=np.float64)

        def set_dofs_damping(self, values, _idx):
            recorded["damping"] = np.asarray(values, dtype=np.float64)

        def set_dofs_frictionloss(self, values, _idx):
            recorded["frictionloss"] = np.asarray(values, dtype=np.float64)

        def get_dofs_position(self, _idx):
            return self._q

        def get_dofs_velocity(self, _idx):
            return torch.zeros((1, 6), dtype=torch.float64)

        def control_dofs_position(self, target, _idx):
            recorded["pd_target"] = target

        def control_dofs_position_velocity(self, pos, vel, _idx):
            recorded["servo_cmd"] = (pos.clone(), vel.clone())

    from ufactory.dynamics.calibration import resolve_arm_joint_dynamics

    entity = _FakeEntity()
    JointServoDrive.configure_entity(entity, list(range(6)), runtime_profile=cfg)
    _profile_name, dyn_values = resolve_arm_joint_dynamics(cfg)
    assert dyn_values is not None
    np.testing.assert_allclose(recorded["kp"], np.asarray(cfg.arm.kp), rtol=1e-5)
    np.testing.assert_allclose(recorded["kv"], np.asarray(cfg.arm.kv), rtol=1e-5)
    np.testing.assert_allclose(recorded["lo"], np.asarray(cfg.arm.force_lower_nm), rtol=1e-5)
    np.testing.assert_allclose(recorded["hi"], np.asarray(cfg.arm.force_upper_nm), rtol=1e-5)
    np.testing.assert_allclose(recorded["armature"], np.asarray(dyn_values.armature), rtol=1e-5)
    np.testing.assert_allclose(recorded["damping"], np.asarray(dyn_values.damping), rtol=1e-5)
    np.testing.assert_allclose(recorded["frictionloss"], np.asarray(dyn_values.frictionloss), rtol=1e-5)

    ctrl = ArmController.from_robot("xarm6_1305", check_torque_limits=False)
    q0 = np.array([0.0, -0.4, -0.5, 0.0, 0.3, 0.0], dtype=np.float64)
    entity._q = torch.as_tensor(q0, dtype=torch.float64).unsqueeze(0)

    reset_arm_servo(drv, q0, arm_controller=ctrl, seed_gravity_integral=True)
    tau_g = ctrl.compute_gravity(q0)
    np.testing.assert_allclose(drv.integral_torque_nm[0].numpy(), tau_g, atol=1e-10)

    out = step_arm_servo(
        entity,
        list(range(6)),
        q0,
        dt_s=0.02,
        arm_servo=drv,
        target_qd=np.zeros(6),
        arm_controller=ctrl,
        enable_feedforward=True,
    )
    assert out is not None and "servo_cmd" in recorded
    np.testing.assert_allclose(out.feedforward_torque_nm[0].numpy(), tau_g, atol=1e-10)

    reset_arm_servo(drv, q0, arm_controller=None)
    assert torch.allclose(drv.integral_torque_nm, torch.zeros((1, 6), dtype=torch.float64))

    assert step_arm_servo(entity, list(range(6)), q0, dt_s=0.02, arm_servo=None) is None
    np.testing.assert_allclose(recorded["pd_target"], q0)


def test_joint_servo_partial_reset_reseed_flags_without_sync() -> None:
    cfg = get_robot_runtime_profile("xarm6_1305")
    drv = JointServoDrive.from_runtime_profile(
        cfg,
        enable_delay=True,
        enable_integral=True,
        num_envs=3,
        device="cpu",
        dtype=torch.float32,
    )
    assert drv._all_lpf_seeded is False
    assert drv._any_buf_needs_seed is True

    q0 = torch.tensor([[0.1, -0.4, -0.5, 0.0, 0.3, 0.0]], dtype=torch.float32).expand(3, -1).clone()
    drv.reset(initial_q=q0)
    assert drv._all_lpf_seeded is True
    assert drv._any_buf_needs_seed is False

    # Step once to build delay buffers and step state.
    drv.step(q0 + 0.05, q0, torch.zeros_like(q0), dt_s=0.02)
    assert drv._delay_q_buf is not None
    assert drv._all_lpf_seeded is True
    assert drv._any_buf_needs_seed is False

    # Partial unseeded reset must re-arm both LPF and delay buffer seeding flags.
    drv.reset(torch.tensor([1]), initial_q=None)
    assert drv._all_lpf_seeded is False
    assert drv._any_buf_needs_seed is True

    q_cmd = torch.tensor(
        [
            [0.2, -0.4, -0.5, 0.0, 0.3, 0.0],
            [0.9, -0.1, -0.2, 0.3, 0.4, 0.5],
            [0.2, -0.4, -0.5, 0.0, 0.3, 0.0],
        ],
        dtype=torch.float32,
    )
    drv.step(q_cmd, q_cmd, torch.zeros_like(q_cmd), dt_s=0.02)
    assert drv._all_lpf_seeded is True
    assert drv._any_buf_needs_seed is False
    # Env 1 delay history must be freshly seeded to q_cmd[1], not stale q0[1].
    torch.testing.assert_close(drv._delay_q_buf[1], q_cmd[1].unsqueeze(0).expand_as(drv._delay_q_buf[1]))


def test_velocity_clamp_heterogeneous_delay_wraparound_target_qd_and_dynamic_dt() -> None:
    # 1. Velocity clamp caps v_ref before Velocity-PI integration
    cfg_clamp = JointServoConfig(
        kp=(100.0,),
        kv=(10.0,),
        effort_limits=(100.0,),
        integral_time_s=0.1,
        velocity_limit_rad_s=(1.0,),
    )
    drv_clamp = JointServoDrive(cfg_clamp, dtype=torch.float64)
    drv_clamp.reset(initial_q=[0.0])
    out_clamp = drv_clamp.step([2.0], [0.0], [0.0], dt_s=0.01)
    assert out_clamp.integral_torque_nm.item() == pytest.approx((10.0 / 0.1) * 1.0 * 0.01, abs=1e-12)

    # 2. Heterogeneous pure delay + ring-buffer wrap-around + delayed target_qd
    cfg_het = JointServoConfig(
        kp=(100.0, 100.0),
        kv=(10.0, 10.0),
        effort_limits=(100.0, 100.0),
        integral_time_s=None,
        delay_ms=(4.0, 12.0),
        lpf_tau_ms=(0.0, 0.0),
    )
    drv_het = JointServoDrive(cfg_het, dtype=torch.float64)
    drv_het.reset(initial_q=[0.0, 0.0])
    zeros = torch.zeros((1, 2), dtype=torch.float64)
    q_hist: list[list[float]] = []
    qd_hist: list[list[float]] = []
    for k in range(12):
        q_k = [0.1 * k, -0.2 * k]
        qd_k = [1.0 + k, -2.0 - k]
        q_hist.append(q_k)
        qd_hist.append(qd_k)
        out = drv_het.step(q_k, zeros, zeros, dt_s=0.004, target_qd=qd_k)
        if k >= 4:
            assert out.filtered_target_q_rad[0, 0].item() == pytest.approx(q_hist[k - 1][0], abs=1e-12)
            assert out.filtered_target_q_rad[0, 1].item() == pytest.approx(q_hist[k - 3][1], abs=1e-12)
            assert out.filtered_target_qd_rad_s[0, 0].item() == pytest.approx(qd_hist[k - 1][0], abs=1e-12)
            assert out.filtered_target_qd_rad_s[0, 1].item() == pytest.approx(qd_hist[k - 3][1], abs=1e-12)

    # 3. Dynamic dt_s change rebuilds ring buffer cleanly with fractional interpolation
    out_dyn = drv_het.step([1.0, 1.0], zeros, zeros, dt_s=0.005, target_qd=[0.0, 0.0])
    assert drv_het._buf_dt_s == pytest.approx(0.005)
    assert torch.isfinite(out_dyn.filtered_target_q_rad).all()
    assert torch.isfinite(out_dyn.filtered_target_qd_rad_s).all()


def _build_xarm6_with_3kg_payload_urdf(tmp_path: Path) -> Path:
    src = Path(robot_urdf("xarm6")).resolve()
    root = ET.parse(src).getroot()
    for mesh in root.findall(".//mesh"):
        fn = mesh.get("filename")
        if fn and not Path(fn).is_absolute():
            mesh.set("filename", str((src.parent / fn).resolve()))

    mass = 3.0
    r = 0.055
    h = 0.042
    ixx = mass * (3.0 * r * r + h * h) / 12.0
    izz = 0.5 * mass * r * r

    payload_link = ET.SubElement(root, "link", {"name": "payload_3kg"})
    inertial = ET.SubElement(payload_link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0 0 0.021", "rpy": "0 0 0"})
    ET.SubElement(inertial, "mass", {"value": f"{mass}"})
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
    ET.SubElement(joint, "child", {"link": "payload_3kg"})

    out = tmp_path / "xarm6_with_3kg.urdf"
    ET.ElementTree(root).write(out, encoding="unicode")
    return out


@pytest.mark.gpu
def test_xarm6_3kg_extended_hold_without_droop(tmp_path: Path) -> None:
    gs = pytest.importorskip("genesis")

    urdf_path = _build_xarm6_with_3kg_payload_urdf(tmp_path)
    runtime = get_robot_runtime_profile("xarm6_1305")
    ctrl = ArmController.from_robot("xarm6_1305", check_torque_limits=False)
    ctrl.set_tcp_load(3.0, [0.0, 0.0, 21.0])

    seed = np.array([0.0, 0.35, -0.7, 0.0, 0.35, 0.0], dtype=np.float64)
    err_code, q_sol = ctrl.get_inverse_kinematics(
        [600.0, 0.0, 200.0, math.pi, 0.0, 0.0],
        input_is_radian=True,
        return_is_radian=True,
        seed_q=seed,
    )
    assert err_code == 0
    q_target = np.asarray(q_sol, dtype=np.float64)
    ee_target_m = ctrl.chain.forward_matrix(q_target, include_tcp=False)[:3, 3]

    def run_mode(mode: str) -> tuple[float, float]:
        from ufactory.simulation import GenesisRuntimeManager

        with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
            scene = gs.Scene(
                sim_options=gs.options.SimOptions(dt=0.02, substeps=8),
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
            scene.build()
            dof_idx = [robot.get_joint(name).dofs_idx_local[0] for name in runtime.arm.joint_names]
            JointServoDrive.configure_entity(
                robot,
                dof_idx,
                runtime_profile=runtime,
                dynamics_profile="raw",
            )
            ee_link = robot.get_link(runtime.arm.ee_link)

            robot.set_dofs_position(q_target.astype(np.float32), dof_idx)
            robot.set_dofs_velocity(np.zeros(6, dtype=np.float32), dof_idx)

            servo: JointServoDrive | None = None
            if mode == "servo_ppi":
                servo = JointServoDrive.from_runtime_profile(
                    runtime,
                    enable_delay=False,
                    enable_integral=True,
                    integral_time_s=0.05,
                    num_envs=1,
                    device=gs.device,
                    dtype=torch.float32,
                )
                servo.reset(initial_q=q_target)
            elif mode == "ctrl_ff_servo_ppi":
                servo = JointServoDrive.from_runtime_profile(
                    runtime,
                    enable_delay=False,
                    enable_integral=True,
                    integral_time_s=0.08,
                    num_envs=1,
                    device=gs.device,
                    dtype=torch.float32,
                )
                servo.reset(initial_q=q_target)

            ee_errors_mm: list[float] = []
            for _ in range(100):
                if servo is None:
                    robot.control_dofs_position(q_target.astype(np.float32), dof_idx)
                else:
                    q_meas_t = robot.get_dofs_position(dof_idx)
                    qd_meas_t = robot.get_dofs_velocity(dof_idx)
                    q_meas = q_meas_t.detach().cpu().numpy().reshape(6).astype(np.float64)
                    tau_ff = ctrl.compute_gravity(q_meas) if mode == "ctrl_ff_servo_ppi" else None
                    out = servo.step(
                        q_target,
                        q_meas_t.reshape(1, 6),
                        qd_meas_t.reshape(1, 6),
                        dt_s=0.02,
                        target_qd=np.zeros(6, dtype=np.float32),
                        feedforward_torque_nm=tau_ff,
                    )
                    servo.apply(robot, dof_idx, out)
                scene.step()
                ee_pos = ee_link.get_pos().detach().cpu().numpy().reshape(3).astype(np.float64)
                ee_errors_mm.append(float(np.linalg.norm(ee_pos - ee_target_m) * 1000.0))

            return ee_errors_mm[-1], max(ee_errors_mm)

    final_pd, _ = run_mode("pure_pd")
    final_ppi, max_dip_ppi = run_mode("servo_ppi")
    final_ff, max_dip_ff = run_mode("ctrl_ff_servo_ppi")

    assert final_pd > 10.0, f"Expected pure PD droop > 10 mm, got {final_pd:.2f} mm"
    assert final_ppi < 0.5, f"Expected P-PI final error < 0.5 mm, got {final_ppi:.3f} mm"
    assert final_ff < 0.5, f"Expected feedforward+P-PI final error < 0.5 mm, got {final_ff:.3f} mm"
    assert max_dip_ff < 2.0, f"Expected feedforward+P-PI max transient dip < 2.0 mm, got {max_dip_ff:.3f} mm"
    assert max_dip_ff < max_dip_ppi
    print(
        f"[xarm6_3kg_hold] pure_pd={final_pd:.2f}mm "
        f"ppi=({final_ppi:.3f}mm, max_dip={max_dip_ppi:.2f}mm) "
        f"ff+ppi=({final_ff:.3f}mm, max_dip={max_dip_ff:.3f}mm)"
    )

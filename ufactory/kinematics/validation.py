"""Reusable FK/IK validation helpers for UFACTORY Genesis models."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from ufactory.kinematics.calibration import (
    get_robot_sn,
    has_per_unit_kinematics_calibration,
    log_kinematics_sn_status,
    prepare_robot_model_for_verification,
    resolve_kinematics_suffix,
    validate_kinematics_calibration_request,
)
from ufactory.kinematics.tcp_offset import pose_flange_to_tcp, pose_tcp_to_flange, read_tcp_offset
from ufactory.robots.paths import robot_urdf
from ufactory.robots.registry import get_robot_profile, joint_names
from ufactory.robots.runtime import RobotRuntimeProfile, get_robot_runtime_profile

PASS_POS_MM = 1.0
PASS_RPY_DEG = 0.5
IK_SAMPLE_SPAN_RAD = 0.8
IK_SEED_NOISE_RAD = 0.15
FK_TOLERANCE_MM = 5.0
PD_STEP_RAD = 0.05
PD_SETTLE_STEPS = 100  # 1.0 s at dt = 0.01 s
PD_TOLERANCE_RAD = 0.01


def sample_ik_case(
    rng: np.random.Generator, lower: Sequence[float], upper: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Random ``(q_target, q_seed)`` inside the joint limits (target also within ±IK_SAMPLE_SPAN_RAD).

    Controller FK accepts out-of-limit angles, so an unclamped target can be a pose no in-limit
    IK solution reaches (e.g. xArm5 J3 > 0.192 rad).
    """
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    q_target = rng.uniform(np.maximum(lower, -IK_SAMPLE_SPAN_RAD), np.minimum(upper, IK_SAMPLE_SPAN_RAD))
    noise = rng.uniform(-IK_SEED_NOISE_RAD, IK_SEED_NOISE_RAD, q_target.size)
    return q_target, np.clip(q_target + noise, lower, upper)


def quat_to_rpy(quat: Sequence[float]) -> tuple[float, float, float]:
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def angle_diff_deg(a: float, b: float) -> float:
    diff = (a - b + math.pi) % (2.0 * math.pi) - math.pi
    return abs(diff) * 180.0 / math.pi


def validation_configs(runtime: RobotRuntimeProfile) -> list[tuple[str, np.ndarray]]:
    dof = runtime.model.dof
    configs = [("home", np.asarray(runtime.arm.home_qpos, dtype=np.float64))]
    configs.append(("default", np.asarray(runtime.arm.default_qpos, dtype=np.float64)))
    if dof >= 5:
        configs.append(
            ("A", np.asarray([0.5, -0.3, 0.0, 0.0, 0.3, *([0.0] * max(0, dof - 5))], dtype=np.float64)[:dof])
        )
    if dof >= 6:
        configs.append(
            ("B", np.asarray([0.0, -0.5, -0.1, 0.5, 0.5, 0.0, *([0.0] * max(0, dof - 6))], dtype=np.float64)[:dof])
        )
    return configs


def build_genesis_robot(urdf_path: str, *, backend: str = "cpu", show_viewer: bool = False):
    """Build a fixed-base Genesis robot scene under the caller's ``GenesisRuntimeManager``."""
    del backend
    import genesis as gs

    from ufactory.simulation import GenesisRuntimeManager, make_rigid_options

    GenesisRuntimeManager.active()

    scene = gs.Scene(show_viewer=show_viewer, rigid_options=make_rigid_options(gs))
    robot = scene.add_entity(gs.morphs.URDF(file=urdf_path, fixed=True, requires_jac_and_IK=True))
    scene.build()
    return scene, robot


@contextmanager
def genesis_robot_session(
    urdf_path: str,
    *,
    backend: str = "cpu",
    show_viewer: bool = False,
) -> Iterator[tuple[object, object]]:
    """Own ``GenesisRuntimeManager`` for the lifetime of a kinematics validation robot scene."""
    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager.for_backend(backend, show_viewer=show_viewer):
        yield build_genesis_robot(urdf_path, backend=backend, show_viewer=show_viewer)


def _resolve_arm_dof_idx(robot, runtime: RobotRuntimeProfile) -> list[int]:
    jnames = joint_names(runtime.model)
    joint_map = {j.name.split("/")[-1]: j for j in getattr(robot, "joints", ())}
    if joint_map and all(name in joint_map for name in jnames):
        return [int(joint_map[name].dofs_idx_local[0]) for name in jnames]
    return list(range(int(runtime.model.dof)))


def genesis_fk(
    robot,
    q: np.ndarray,
    ee_link_idx: int,
    *,
    arm_dof_idx: Sequence[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    import genesis as gs
    import torch

    from ufactory.kinematics.genesis import normalize_init_qpos
    from ufactory.simulation import forward_kinematics

    dof_idx = list(range(int(np.asarray(q).size))) if arm_dof_idx is None else list(arm_dof_idx)
    q_t = normalize_init_qpos(robot, q, dof_idx).to(dtype=torch.float32, device=gs.device)
    links_pos, links_quat = forward_kinematics(robot, q_t)
    if links_pos.ndim == 2:
        return links_pos[ee_link_idx].cpu().numpy(), links_quat[ee_link_idx].cpu().numpy()
    return links_pos[0, ee_link_idx].cpu().numpy(), links_quat[0, ee_link_idx].cpu().numpy()


def _connect_sdk(ip: str, robot_key: str):
    from xarm.wrapper import XArmAPI

    from ufactory.hardware.xarm import verify_controller_robot

    arm = XArmAPI(ip, is_radian=True)
    connect = getattr(arm, "connect", None)
    if connect is not None:
        connect()
    try:
        verify_controller_robot(arm, robot_key)
    except RuntimeError:
        arm.disconnect()
        raise
    return arm


def _prepare_sdk_and_urdf(args, runtime: RobotRuntimeProfile) -> tuple[object, str, str | None, np.ndarray]:
    """Connect and read identity/TCP offset only: FK/IK validation never enables, re-modes or restarts the arm."""
    arm = _connect_sdk(args.ip, runtime.model.key)
    try:
        return _prepare_connected_sdk_and_urdf(arm, args, runtime)
    except BaseException:
        arm.disconnect()
        raise


def _prepare_connected_sdk_and_urdf(
    arm, args, runtime: RobotRuntimeProfile
) -> tuple[object, str, str | None, np.ndarray]:
    sn = get_robot_sn(arm)
    cli_suffix = args.kinematics_suffix
    resolved_suffix = resolve_kinematics_suffix(
        kinematics_suffix=cli_suffix,
        kinematics_yaml=args.kinematics_yaml,
        sn=sn,
        robot_name=runtime.model.robot_name,
        kinematics_yaml_dir=args.kinematics_yaml_dir,
    )
    if resolved_suffix and not cli_suffix and args.kinematics_yaml is None:
        if has_per_unit_kinematics_calibration(sn, runtime.model.robot_name):
            print(f"kinematics_suffix: {resolved_suffix} (auto from SN {sn})")
        else:
            print(f"kinematics_suffix: {resolved_suffix} (auto from existing user YAML for SN {sn})")
    args.kinematics_suffix = resolved_suffix
    validate_kinematics_calibration_request(
        sn,
        runtime.model.robot_name,
        kinematics_yaml=args.kinematics_yaml,
        kinematics_suffix=args.kinematics_suffix,
        allow_sn_override=getattr(args, "force_kinematics", False),
        kinematics_yaml_dir=args.kinematics_yaml_dir,
    )
    log_kinematics_sn_status(
        sn,
        runtime.model.robot_name,
        kinematics_yaml=args.kinematics_yaml,
        kinematics_suffix=args.kinematics_suffix,
        allow_sn_override=getattr(args, "force_kinematics", False),
        kinematics_yaml_dir=args.kinematics_yaml_dir,
    )
    tcp_offset = read_tcp_offset(arm)
    print(f"tcp_offset     : {tcp_offset.tolist()}  (xyz mm, rpy rad; applied in FK/IK checks)")

    robot_model_arg = args.robot_model or args.urdf
    urdf_path, kinematics_yaml_path = prepare_robot_model_for_verification(
        robot_model_arg,
        args.kinematics_yaml,
        args.kinematics_suffix,
        args.kinematics_yaml_dir,
        default_base_urdf=robot_urdf(runtime.model.key),
        robot_name=runtime.model.robot_name,
        joint_count=runtime.model.dof,
    )
    return arm, urdf_path, kinematics_yaml_path, tcp_offset


def run_fk_validation(args) -> int:
    runtime = get_robot_runtime_profile(args.robot)
    arm, urdf_path, kinematics_yaml_path, tcp_offset = _prepare_sdk_and_urdf(args, runtime)
    try:
        return _run_fk_checks(arm, args, runtime, urdf_path, kinematics_yaml_path, tcp_offset)
    finally:
        arm.disconnect()


def _run_fk_checks(arm, args, runtime: RobotRuntimeProfile, urdf_path, kinematics_yaml_path, tcp_offset) -> int:
    print(f"Robot: {runtime.model.key}")
    print(f"URDF : {Path(urdf_path).resolve()}")
    if kinematics_yaml_path:
        print(f"Calib: {kinematics_yaml_path}")

    failed = 0
    with genesis_robot_session(urdf_path, backend=args.backend, show_viewer=args.visual) as (_, robot):
        ee_link = next(l for l in robot.links if l.name.split("/")[-1] == runtime.arm.ee_link)
        arm_dof_idx = _resolve_arm_dof_idx(robot, runtime)

        for name, q in validation_configs(runtime):
            code, pose = arm.get_forward_kinematics(q.tolist(), input_is_radian=True, return_is_radian=True)
            if code != 0:
                raise RuntimeError(f"SDK FK failed for {name}: code={code}")
            sdk_pose = np.asarray(pose[:6], dtype=np.float64)
            g_pos, g_quat = genesis_fk(robot, q, int(ee_link.idx_local), arm_dof_idx=arm_dof_idx)
            g_pos_mm = np.asarray(g_pos, dtype=np.float64) * 1000.0
            g_rpy = np.asarray(quat_to_rpy(g_quat), dtype=np.float64)
            flange_pose = np.concatenate([g_pos_mm, g_rpy])
            genesis_tcp = pose_flange_to_tcp(flange_pose, tcp_offset)
            pos_mm = float(np.linalg.norm(genesis_tcp[:3] - sdk_pose[:3]))
            rpy_deg = max(angle_diff_deg(a, b) for a, b in zip(genesis_tcp[3:6], sdk_pose[3:6], strict=True))
            ok = pos_mm < PASS_POS_MM and rpy_deg < PASS_RPY_DEG
            print(f"{'PASS' if ok else 'FAIL'} {name}: pos={pos_mm:.2f}mm rpy={rpy_deg:.2f}deg")
            failed += 0 if ok else 1

    if failed:
        return 1
    print("All FK checks passed")
    return 0


def run_ik_validation(args) -> int:
    runtime = get_robot_runtime_profile(args.robot)
    arm, urdf_path, kinematics_yaml_path, tcp_offset = _prepare_sdk_and_urdf(args, runtime)
    try:
        return _run_ik_checks(arm, args, runtime, urdf_path, kinematics_yaml_path, tcp_offset)
    finally:
        arm.disconnect()


def _run_ik_checks(arm, args, runtime: RobotRuntimeProfile, urdf_path, kinematics_yaml_path, tcp_offset) -> int:
    print(f"Robot: {runtime.model.key}")
    print(f"URDF : {Path(urdf_path).resolve()}")
    if kinematics_yaml_path:
        print(f"Calib: {kinematics_yaml_path}")

    failed = 0
    skipped = 0
    with genesis_robot_session(urdf_path, backend=args.backend, show_viewer=args.visual) as (_, robot):
        import genesis as gs
        import torch

        from ufactory.kinematics.genesis import normalize_init_qpos

        ee_link = next(l for l in robot.links if l.name.split("/")[-1] == runtime.arm.ee_link)
        arm_dof_idx = _resolve_arm_dof_idx(robot, runtime)
        lower, upper = (
            np.asarray(t.cpu().numpy(), dtype=np.float64).reshape(-1)
            for t in robot.get_dofs_limit(dofs_idx_local=arm_dof_idx)
        )
        rng = np.random.default_rng(args.seed)

        for i in range(args.samples):
            q_target, q_seed = sample_ik_case(rng, lower, upper)
            code, pose = arm.get_forward_kinematics(q_target.tolist(), input_is_radian=True, return_is_radian=True)
            if code != 0:
                print(f"SKIP ik_{i}: SDK FK code={code}")
                skipped += 1
                continue
            target_tcp = np.asarray(pose[:6], dtype=np.float64)
            flange_pose = pose_tcp_to_flange(target_tcp, tcp_offset)
            target_pos = flange_pose[:3] / 1000.0
            target_quat = np.asarray(rpy_to_quat(*flange_pose[3:6]), dtype=np.float64)
            init_q = normalize_init_qpos(robot, q_seed, arm_dof_idx)
            result = robot.inverse_kinematics(
                link=ee_link,
                pos=torch.tensor(target_pos, dtype=gs.tc_float, device=gs.device),
                quat=torch.tensor(target_quat, dtype=gs.tc_float, device=gs.device),
                init_qpos=init_q,
                dofs_idx_local=arm_dof_idx,
                respect_joint_limit=True,
                return_error=True,
                max_solver_iters=args.max_iters,
            )
            if result is None:
                print(f"FAIL ik_{i}: no solution")
                failed += 1
                continue
            q_sol = result[0] if isinstance(result, tuple) else result
            q_vec = q_sol[0] if getattr(q_sol, "ndim", 1) == 2 else q_sol
            q_np = q_vec[arm_dof_idx].detach().cpu().numpy().astype(np.float64).reshape(-1)
            code2, pose2 = arm.get_forward_kinematics(q_np.tolist(), input_is_radian=True, return_is_radian=True)
            if code2 != 0:
                print(f"FAIL ik_{i}: SDK FK(solution) code={code2}")
                failed += 1
                continue
            pose2_tcp = np.asarray(pose2[:6], dtype=np.float64)
            pos_mm = float(np.linalg.norm(pose2_tcp[:3] - target_tcp[:3]))
            rpy_deg = max(angle_diff_deg(a, b) for a, b in zip(pose2_tcp[3:6], target_tcp[3:6], strict=True))
            ok = pos_mm < PASS_POS_MM and rpy_deg < PASS_RPY_DEG
            print(f"{'PASS' if ok else 'FAIL'} ik_{i}: pos={pos_mm:.2f}mm rpy={rpy_deg:.2f}deg")
            failed += 0 if ok else 1

    evaluated = args.samples - skipped
    print(f"IK samples: evaluated={evaluated} skipped={skipped} failed={failed}")
    if evaluated == 0:
        print("FAIL: no IK sample was evaluated")
        return 1
    if failed:
        return 1
    print("IK checks passed")
    return 0


def _resolve_entity_name(entity, requested_name: str, kind: str) -> str:
    available = {item.name for item in entity.joints} if kind == "joint" else {item.name for item in entity.links}
    if requested_name in available:
        return requested_name
    fallback = requested_name.split("/")[-1]
    if fallback in available:
        return fallback
    raise KeyError(f"{kind} not found: {requested_name}")


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "cpu"):
        value = value.cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def run_robot_verification(profile_key: str, urdf_path: str, visual: bool, *, backend: str = "gpu") -> list[str]:
    """Run the Genesis URDF load, FK and PD-tracking checks; return failure messages (empty when all pass)."""
    profile = get_robot_profile(profile_key)
    jnames = joint_names(profile)
    ee = profile.ee_link
    failures: list[str] = []

    def check(ok: bool, passed: str, failed: str) -> bool:
        print(f"PASS: {passed}" if ok else f"FAIL: {failed}")
        if not ok:
            failures.append(failed)
        return ok

    from ufactory.simulation import GenesisRuntimeManager, JointServoDrive, forward_kinematics, make_rigid_options

    with GenesisRuntimeManager.for_backend(backend, show_viewer=visual):
        import genesis as gs
        import torch

        scene = gs.Scene(
            show_viewer=visual,
            sim_options=gs.options.SimOptions(dt=0.01),
            rigid_options=make_rigid_options(gs),
        )
        robot = scene.add_entity(
            gs.morphs.URDF(file=urdf_path, fixed=True, requires_jac_and_IK=True),
        )
        scene.build()

        if not check(
            robot.n_dofs == profile.dof,
            f"loaded {profile.key} ({robot.n_dofs} DOF, {robot.n_links} links)",
            f"expected {profile.dof} DOF, got {robot.n_dofs}",
        ):
            return failures

        joint_map = {_resolve_entity_name(robot, j.name, "joint"): j for j in robot.joints}
        arm_idx = [joint_map[n].dofs_idx_local[0] for n in jnames]
        JointServoDrive.configure_entity(robot, arm_idx, runtime_profile=get_robot_runtime_profile(profile.key))
        q = np.linspace(-0.2, 0.2, profile.dof)
        robot.set_dofs_position(q, arm_idx)

        ee_link_name = _resolve_entity_name(robot, ee, "link")
        ee_link = next(link for link in robot.links if _resolve_entity_name(robot, link.name, "link") == ee_link_name)
        q_t = torch.tensor(q, dtype=torch.float32, device=gs.device)
        links_pos, _ = forward_kinematics(robot, q_t)
        idx = int(ee_link.idx_local)
        fk_pos = links_pos[idx].cpu().numpy() if links_pos.ndim == 2 else links_pos[0, idx].cpu().numpy()
        err_mm = float(np.linalg.norm(fk_pos - _to_numpy(ee_link.get_pos()).reshape(3)) * 1000)
        check(
            err_mm < FK_TOLERANCE_MM,
            f"FK EE error {err_mm:.3f} mm",
            f"FK EE error {err_mm:.3f} mm >= {FK_TOLERANCE_MM} mm",
        )

        target = q + PD_STEP_RAD
        robot.control_dofs_position(target, arm_idx)
        for _ in range(PD_SETTLE_STEPS):
            scene.step()
        reached = _to_numpy(robot.get_dofs_position(arm_idx)).reshape(-1)
        track_err = float(np.max(np.abs(reached - target)))
        check(
            track_err < PD_TOLERANCE_RAD,
            f"PD tracking max error {track_err:.4f} rad after a {PD_STEP_RAD} rad step",
            f"PD tracking max error {track_err:.4f} rad >= {PD_TOLERANCE_RAD} rad after a {PD_STEP_RAD} rad step",
        )
    return failures

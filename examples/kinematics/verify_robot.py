"""Generic Genesis verification for supported UFACTORY arms."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import torch

import genesis as gs
from ufactory.kinematics.calibration import prepare_robot_model_for_verification
from ufactory.robots.paths import robot_urdf
from ufactory.robots.registry import get_robot_profile, joint_names, robot_cli_choices
from ufactory.robots.runtime import get_robot_runtime_profile
from ufactory.simulation import JointServoDrive, forward_kinematics, make_rigid_options
from ufactory.simulation.compat import require_genesis_runtime

FK_TOLERANCE_MM = 5.0
PD_STEP_RAD = 0.05
PD_SETTLE_STEPS = 100  # 1.0 s at dt = 0.01 s
PD_TOLERANCE_RAD = 0.01


def resolve_entity_name(entity, requested_name: str, kind: str) -> str:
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


def run_tests(profile_key: str, urdf_path: str, vis: bool, *, backend: str = "gpu") -> list[str]:
    """Run the load, FK and PD-tracking checks; return the failure messages (empty when all pass)."""
    from ufactory.simulation import genesis_backend_constant

    profile = get_robot_profile(profile_key)
    jnames = joint_names(profile)
    ee = profile.ee_link
    failures: list[str] = []

    def check(ok: bool, passed: str, failed: str) -> bool:
        print(f"PASS: {passed}" if ok else f"FAIL: {failed}")
        if not ok:
            failures.append(failed)
        return ok

    require_genesis_runtime(gs)
    gs.init(backend=genesis_backend_constant(gs, backend))
    scene = gs.Scene(
        show_viewer=vis,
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

    joint_map = {resolve_entity_name(robot, j.name, "joint"): j for j in robot.joints}
    arm_idx = [joint_map[n].dofs_idx_local[0] for n in jnames]
    JointServoDrive.configure_entity(robot, arm_idx, runtime_profile=get_robot_runtime_profile(profile.key))
    q = np.linspace(-0.2, 0.2, profile.dof)
    robot.set_dofs_position(q, arm_idx)

    ee_link_name = resolve_entity_name(robot, ee, "link")
    ee_link = next(l for l in robot.links if resolve_entity_name(robot, l.name, "link") == ee_link_name)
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify robot URDF in Genesis")
    parser.add_argument("--robot", required=True, choices=robot_cli_choices())
    parser.add_argument("--urdf", default=None)
    parser.add_argument("--kinematics-suffix", default=None)
    parser.add_argument("--kinematics-yaml", default=None)
    parser.add_argument("-v", "--vis", action="store_true")
    parser.add_argument(
        "--backend",
        choices=("cpu", "gpu"),
        default="gpu",
        help="Genesis backend (use cpu without a supported GPU)",
    )
    args = parser.parse_args(argv)

    profile = get_robot_profile(args.robot)
    default_urdf = args.urdf or robot_urdf(args.robot)
    urdf_path, _ = prepare_robot_model_for_verification(
        default_urdf,
        args.kinematics_yaml,
        args.kinematics_suffix,
        robot_name=profile.robot_name,
        joint_count=profile.dof,
    )
    failures = run_tests(profile.key, urdf_path, args.vis, backend=args.backend)
    if failures:
        print(f"\n{len(failures)} check(s) failed for {profile.key}")
        return 1
    print(f"\nAll checks passed for {profile.key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

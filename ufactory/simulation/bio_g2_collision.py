"""Offline MuJoCo collision audit and safety backend for Bio G2 trajectories."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ufactory.safety.adapters.mujoco import EnvironmentObstacle, MujocoCollisionBackend
from ufactory.safety.interfaces import CollisionResult
from ufactory.simulation.bio_g2_model import LEFT_JOINT, RIGHT_JOINT, gap_to_q
from ufactory.simulation.bio_g2_workstation import (
    NEST_SIZE_M,
    PICK_XY,
    PLACE_XY,
    ROBOT_BASE_POS,
    TABLE_TOP_Z,
    BioG2TaskFrames,
)
from ufactory.types import FloatArray


def _build_workstation_backend(frames: BioG2TaskFrames) -> MujocoCollisionBackend:
    """Build a MuJoCo collision backend for the Bio G2 workstation (table + pick/place nests)."""
    obstacles = (
        EnvironmentObstacle("table", (0.65, 0.70, TABLE_TOP_Z), (0.25, 0.0, -TABLE_TOP_Z / 2.0)),
        EnvironmentObstacle("pick_nest", NEST_SIZE_M, (*PICK_XY, NEST_SIZE_M[2] / 2.0)),
        EnvironmentObstacle("place_nest", NEST_SIZE_M, (*PLACE_XY, NEST_SIZE_M[2] / 2.0)),
    )
    backend = MujocoCollisionBackend(
        frames.urdf_path,
        joint_names=frames.robot_params.arm.joint_names,
        ee_link=frames.robot_params.arm.ee_link,
        obstacles=obstacles,
        passive_joint_positions={RIGHT_JOINT: gap_to_q(150.0)},
        tool_root_link=None,
    )
    backend.filter_pairs(lambda p: not (p.environment and p.link_b == "table" and p.link_a == "link_base"))
    return backend


class BioG2WorkstationCollisionBackend:
    """MuJoCo workstation collision backend for :class:`SafetyChecker`."""

    def __init__(self, frames: BioG2TaskFrames) -> None:
        self.frames = frames
        self._backend = _build_workstation_backend(frames)

    @property
    def collision_pair_count(self) -> int:
        return self._backend.collision_pair_count

    def check(self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
        return self._backend.check(q_rad, stage=stage, gripper_drive=gripper_drive)

    def check_all(
        self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None
    ) -> tuple[CollisionResult, ...]:
        return self._backend.check_all(q_rad, stage=stage, gripper_drive=gripper_drive)

    def check_all_within_margin(
        self,
        q_rad: FloatArray,
        *,
        stage: str,
        margin_m: float,
        gripper_drive: float | None = None,
    ) -> tuple[CollisionResult, ...]:
        return self._backend.check_all_within_margin(q_rad, stage=stage, margin_m=margin_m, gripper_drive=gripper_drive)


def audit_collisions(
    frames: BioG2TaskFrames, joint_trajectory: dict[str, Any], *, exhaustive: bool = False
) -> dict[str, Any]:
    """Check initial, commanded, and measured states with both finger joints expanded.

    The simulation retains its mimic equality. This independent model expands it so
    each collision geometry follows its own finger; commanded states use q_left=-q_right.
    Adjacent links and geometries on the same rigid body are omitted. Only the
    mounted base is omitted from table checks; all moving links and nests are checked.
    Robot collision meshes are convex hulls and are checked as convex shapes, so a
    penetration, including one between two robot links, gives a negative distance.
    """
    backend = _build_workstation_backend(frames)
    pairs = backend.active_pairs
    pair_indices = np.asarray([(p.geom_a_id, p.geom_b_id) for p in pairs], dtype=np.intp)
    pair_rbound_sum = (
        backend.model.geom_rbound[pair_indices[:, 0]] + backend.model.geom_rbound[pair_indices[:, 1]]
        if len(pairs)
        else np.empty((0,), dtype=np.float64)
    )
    left_idx = backend.joint_qpos_index(LEFT_JOINT)
    flange_body_id = int(
        backend.mujoco.mj_name2id(backend.model, backend.mujoco.mjtObj.mjOBJ_BODY, frames.robot_params.arm.ee_link)
    )
    gripper_body_id = int(
        backend.mujoco.mj_name2id(backend.model, backend.mujoco.mjtObj.mjOBJ_BODY, "bio_gripper_g2_base_link")
    )

    samples = []
    if joint_trajectory["initial_arm_q_rad"] is not None:
        samples.append(("initial", -1, "initial", joint_trajectory["initial_arm_q_rad"], gap_to_q(150), -gap_to_q(150)))
    for row in joint_trajectory["executed"]:
        right, left = row["right_finger_m"], row["left_finger_m"]
        for kind in ("target", "actual"):
            arm = [row[f"{kind}_{name}_rad"] for name in frames.robot_params.arm.joint_names]
            samples.append((kind, row["target_index"], row["phase"], arm, right, -right if kind == "target" else left))

    if not samples:
        raise ValueError("joint_trajectory contains no auditable samples")

    minima = {"self": float("inf"), "table": float("inf"), "nest": float("inf")}
    collisions = []
    max_tcp_error_mm = 0.0
    distance_queries = 0
    for kind, index, phase, arm, right, left in samples:
        left_val = float(left)
        if not math.isfinite(left_val):
            raise ValueError(f"non-finite left finger position at {kind} sample {index}: {left!r}")
        q_full = backend.full_q(np.asarray(arm, dtype=np.float64), gripper_drive=float(right))
        q_full[left_idx] = left_val
        if not np.all(np.isfinite(q_full)):
            raise ValueError(f"non-finite joint configuration at {kind} sample {index}")
        backend.set_qpos_and_kinematics(q_full)

        if len(pairs):
            centers_dist = np.linalg.norm(
                backend.data.geom_xpos[pair_indices[:, 0]] - backend.data.geom_xpos[pair_indices[:, 1]],
                axis=1,
            )
            bounds = np.maximum(0.0, centers_dist - pair_rbound_sum)
        else:
            bounds = np.empty((0,), dtype=np.float64)

        flange_mat = np.eye(4, dtype=np.float64)
        flange_mat[:3, :3] = np.asarray(backend.data.xmat[flange_body_id], dtype=np.float64).reshape(3, 3)
        flange_mat[:3, 3] = np.asarray(backend.data.xpos[flange_body_id], dtype=np.float64)
        predicted = flange_mat @ frames.flange_to_gripper
        max_tcp_error_mm = max(
            max_tcp_error_mm,
            float(np.linalg.norm(predicted[:3, 3] - backend.data.xpos[gripper_body_id]) * 1000.0),
        )
        for pair_idx, pair in enumerate(pairs):
            category = "self" if not pair.environment else ("table" if pair.link_b == "table" else "nest")
            if not exhaustive and bounds[pair_idx] > 1e-12 and bounds[pair_idx] * 1000 >= minima[category]:
                continue
            distance = backend.pair_distance(pair)
            if not math.isfinite(distance):
                raise RuntimeError(
                    f"MuJoCo returned non-finite distance for {pair.geometry_a}/{pair.geometry_b} at {kind} sample {index}"
                )
            distance_queries += 1
            minima[category] = min(minima[category], distance * 1000)
            if distance < -1e-6:
                collisions.append(
                    {
                        "kind": kind,
                        "target_index": index,
                        "phase": phase,
                        "category": category,
                        "first": pair.geometry_a,
                        "second": pair.geometry_b,
                        "distance_mm": distance * 1000,
                    }
                )
    return {
        "passed": not collisions,
        "sample_count": len(samples),
        "mimic_expanded": True,
        "base_frame_world_xyz_m": list(ROBOT_BASE_POS),
        "penetration_tolerance_mm": 0.001,
        "min_distance_mm": minima,
        "collision_count": len(collisions),
        "collisions": collisions[:30],
        "max_mounting_fk_error_mm": max_tcp_error_mm,
        "exact_distance_queries": distance_queries,
        "total_pair_samples": len(pairs) * len(samples),
    }

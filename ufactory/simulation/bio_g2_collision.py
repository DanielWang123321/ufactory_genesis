"""Offline MuJoCo collision audit and safety backend for Bio G2 trajectories."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

from ufactory.safety.adapters.mujoco import (
    build_urdf_kinematic_graph,
    load_mujoco,
    name_spec_body_geoms,
    should_skip_robot_pair,
)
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


class _WorkstationCollisionModel:
    """Expanded-mimic convex MuJoCo model for robot, table, and nests."""

    def __init__(self, frames: BioG2TaskFrames) -> None:
        mujoco = load_mujoco()
        self.mujoco = mujoco
        self.frames = frames

        urdf_root = ET.parse(frames.urdf_path).getroot()
        graph = build_urdf_kinematic_graph(urdf_root)

        spec = mujoco.MjSpec.from_file(str(frames.urdf_path))
        spec.compiler.fusestatic = False
        robot_geoms = name_spec_body_geoms(spec, disable_bitmask=False)

        obstacle_specs = (
            ("table", (0.65, 0.70, TABLE_TOP_Z), (0.25, 0.0, -TABLE_TOP_Z / 2.0)),
            ("pick_nest", NEST_SIZE_M, (*PICK_XY, NEST_SIZE_M[2] / 2.0)),
            ("place_nest", NEST_SIZE_M, (*PLACE_XY, NEST_SIZE_M[2] / 2.0)),
        )
        for name, size, center in obstacle_specs:
            geom = spec.worldbody.add_geom()
            geom.name = name
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = [size[0] * 0.5, size[1] * 0.5, size[2] * 0.5]
            geom.pos = list(center)

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        robot_entries = [
            (int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_name)), geom_name, link_name)
            for geom_name, link_name in robot_geoms
        ]
        obstacle_entries = [
            (int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)), name, name)
            for name, _, _ in obstacle_specs
        ]

        self._geom_names: dict[int, str] = {}
        self._link_names: dict[int, str] = {}
        self._robot_geom_ids: set[int] = set()
        for gid, gname, lname in (*robot_entries, *obstacle_entries):
            self._geom_names[gid] = gname
            self._link_names[gid] = lname
        self._robot_geom_ids = {gid for gid, _, _ in robot_entries}

        pairs: list[tuple[int, int]] = []
        for idx_a, (gid_a, _, link_a) in enumerate(robot_entries):
            for gid_b, _, link_b in robot_entries[idx_a + 1 :]:
                if should_skip_robot_pair(graph, link_a, link_b):
                    continue
                pairs.append((gid_a, gid_b))
        for gid_obs, obs_name, _ in obstacle_entries:
            for gid_r, _, link_r in robot_entries:
                if obs_name == "table" and link_r == "link_base":
                    continue
                pairs.append((gid_r, gid_obs))

        self.pairs: list[tuple[int, int]] = pairs
        self.pair_indices = np.asarray(pairs, dtype=np.intp)
        self.pair_rbound_sum = (
            self.model.geom_rbound[self.pair_indices[:, 0]] + self.model.geom_rbound[self.pair_indices[:, 1]]
            if len(pairs)
            else np.empty((0,), dtype=np.float64)
        )

        self.arm_joint_names = frames.runtime.arm.joint_names
        self.arm_indices = [self._joint_qpos(name) for name in self.arm_joint_names]
        self.right_idx = self._joint_qpos(RIGHT_JOINT)
        self.left_idx = self._joint_qpos(LEFT_JOINT)

        self.flange_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, frames.runtime.arm.ee_link))
        self.gripper_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "bio_gripper_g2_base_link"))
        self._fromto = np.zeros(6, dtype=np.float64)

    def _joint_qpos(self, joint_name: str) -> int:
        jid = int(self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_JOINT, joint_name))
        if jid < 0:
            raise RuntimeError(f"Bio G2 collision audit missing joint {joint_name!r}")
        return int(self.model.jnt_qposadr[jid])

    def link_name(self, geom_id: int) -> str:
        return self._link_names[geom_id]

    def geom_name(self, geom_id: int) -> str:
        return self._geom_names[geom_id]

    def update(self, arm_q: Any, right: float, left: float) -> np.ndarray:
        self.data.qpos[:] = self.model.qpos0
        for idx, value in zip(self.arm_indices, arm_q, strict=True):
            self.data.qpos[idx] = float(value)
        self.data.qpos[self.right_idx] = float(right)
        self.data.qpos[self.left_idx] = float(left)
        self.mujoco.mj_kinematics(self.model, self.data)
        if not len(self.pairs):
            return np.empty((0,), dtype=np.float64)
        a = self.pair_indices[:, 0]
        b = self.pair_indices[:, 1]
        centers_dist = np.linalg.norm(self.data.geom_xpos[a] - self.data.geom_xpos[b], axis=1)
        return np.maximum(0.0, centers_dist - self.pair_rbound_sum)

    def body_transform(self, body_id: int) -> np.ndarray:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = np.asarray(self.data.xmat[body_id], dtype=np.float64).reshape(3, 3)
        mat[:3, 3] = np.asarray(self.data.xpos[body_id], dtype=np.float64)
        return mat

    def pair_distance(self, pair_idx: int) -> float:
        first, second = self.pairs[pair_idx]
        return float(
            self.mujoco.mj_geomDistance(
                self.model,
                self.data,
                first,
                second,
                1e6,
                self._fromto,
            )
        )

    def pair_result(self, pair_idx: int, distance_m: float) -> CollisionResult:
        first, second = self.pairs[pair_idx]
        return CollisionResult(
            colliding=bool(distance_m < 0.0),
            min_distance_m=float(distance_m),
            link_a=self.link_name(first),
            link_b=self.link_name(second),
            environment=first not in self._robot_geom_ids or second not in self._robot_geom_ids,
            geometry_a=self.geom_name(first),
            geometry_b=self.geom_name(second),
        )


class BioG2WorkstationCollisionBackend:
    """MuJoCo workstation collision backend for :class:`SafetyGate`."""

    def __init__(self, frames: BioG2TaskFrames) -> None:
        self.frames = frames
        self._ws = _WorkstationCollisionModel(frames)

    @property
    def collision_pair_count(self) -> int:
        return len(self._ws.pairs)

    def _prepare(self, q_rad: FloatArray, gripper_drive: float | None) -> np.ndarray:
        arm = np.asarray(q_rad, dtype=np.float64).reshape(-1)
        if arm.shape != (len(self._ws.arm_joint_names),) or not np.all(np.isfinite(arm)):
            raise ValueError(f"joint vector must contain {len(self._ws.arm_joint_names)} finite values")
        right = gap_to_q(150.0) if gripper_drive is None else float(gripper_drive)
        if not math.isfinite(right):
            raise ValueError("gripper_drive must be finite")
        return self._ws.update(arm, right, -right)

    def check(self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
        results = self.check_all(q_rad, stage=stage, gripper_drive=gripper_drive)
        if not results:
            return CollisionResult(False, float(np.finfo(np.float64).max))
        return min(results, key=lambda result: result.min_distance_m)

    def check_all(
        self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None
    ) -> tuple[CollisionResult, ...]:
        del stage
        self._prepare(q_rad, gripper_drive)
        return tuple(
            self._ws.pair_result(pair_idx, self._ws.pair_distance(pair_idx)) for pair_idx in range(len(self._ws.pairs))
        )

    def check_all_within_margin(
        self,
        q_rad: FloatArray,
        *,
        stage: str,
        margin_m: float,
        gripper_drive: float | None = None,
    ) -> tuple[CollisionResult, ...]:
        del stage
        margin = float(margin_m)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("collision margin must be finite and non-negative")
        bounds = self._prepare(q_rad, gripper_drive)
        results: list[CollisionResult] = []
        for pair_idx in range(len(self._ws.pairs)):
            if bounds[pair_idx] > margin + 1e-12:
                continue
            distance = self._ws.pair_distance(pair_idx)
            if not math.isfinite(distance):
                raise RuntimeError("MuJoCo returned a non-finite candidate distance")
            if distance <= margin or distance < 0.0:
                results.append(self._ws.pair_result(pair_idx, distance))
        return tuple(results)


def audit_collisions(frames: BioG2TaskFrames, joint_artifact: dict, *, exhaustive: bool = False) -> dict:
    """Check initial, commanded, and measured states with both finger joints expanded.

    The simulation retains its mimic equality. This independent model expands it so
    each collision geometry follows its own finger; commanded states use q_left=-q_right.
    Adjacent links and geometries on the same rigid body are omitted. Only the
    mounted base is omitted from table checks; all moving links and nests are checked.
    Robot collision meshes are convex hulls and are checked as convex shapes, so a
    penetration, including one between two robot links, gives a negative distance.
    """
    ws = _WorkstationCollisionModel(frames)
    samples = []
    if joint_artifact["initial_arm_q_rad"] is not None:
        samples.append(("initial", -1, "initial", joint_artifact["initial_arm_q_rad"], gap_to_q(150), -gap_to_q(150)))
    for row in joint_artifact["executed"]:
        right, left = row["right_finger_m"], row["left_finger_m"]
        for kind in ("target", "actual"):
            arm = [row[f"{kind}_{name}_rad"] for name in frames.runtime.arm.joint_names]
            samples.append((kind, row["target_index"], row["phase"], arm, right, -right if kind == "target" else left))

    minima = {"self": float("inf"), "table": float("inf"), "nest": float("inf")}
    collisions = []
    max_tcp_error_mm = 0.0
    distance_queries = 0
    for kind, index, phase, arm, right, left in samples:
        bounds = ws.update(arm, right, left)
        # Independent FK also verifies the mounting transform used for world TCP conversion.
        predicted = ws.body_transform(ws.flange_body_id) @ frames.flange_to_gripper
        max_tcp_error_mm = max(
            max_tcp_error_mm,
            float(np.linalg.norm(predicted[:3, 3] - ws.data.xpos[ws.gripper_body_id]) * 1000.0),
        )
        for pair_idx, (first, second_id) in enumerate(ws.pairs):
            second = ws.geom_name(second_id)
            category = "self" if second_id in ws._robot_geom_ids else "table" if second == "table" else "nest"
            # Disjoint bounding spheres cannot penetrate. Their separation is also a
            # lower bound on shape distance, so a pair farther than the current
            # category minimum cannot change it. Every overlapping pair is queried.
            if not exhaustive and bounds[pair_idx] > 1e-12 and bounds[pair_idx] * 1000 >= minima[category]:
                continue
            distance = ws.pair_distance(pair_idx)
            distance_queries += 1
            minima[category] = min(minima[category], distance * 1000)
            if distance < -1e-6:
                collisions.append(
                    {
                        "kind": kind,
                        "target_index": index,
                        "phase": phase,
                        "category": category,
                        "first": ws.geom_name(first),
                        "second": second,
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
        "total_pair_samples": len(ws.pairs) * len(samples),
    }

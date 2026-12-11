"""Offline Pinocchio/Coal collision audit and safety backend for Bio G2 trajectories."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np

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
    """Expanded-mimic convex Pinocchio + Coal model for robot, table, and nests."""

    def __init__(self, frames: BioG2TaskFrames) -> None:
        try:
            import coal
            import pinocchio as pin
        except ImportError as exc:
            raise RuntimeError(
                "Pinocchio 4 and Coal are required for Bio G2 safety preflight; install with "
                'pip install -e ".[sim,real]"'
            ) from exc

        self.frames = frames
        self.pin = pin
        self.coal = coal
        self.model = pin.buildModelFromUrdf(str(frames.urdf_path), mimic=False)
        self.data = self.model.createData()
        self.geometry = pin.buildGeomFromUrdf(
            self.model,
            str(frames.urdf_path),
            pin.GeometryType.COLLISION,
            package_dirs=[str(frames.urdf_path.parent)],
        )
        # Coal returns 0, not a penetration depth, for two intersecting triangle meshes, so robot-robot distances
        # never went negative. Every robot collision mesh is a convex hull, so its convex representation is exact
        # and gives signed distances.
        for obj in self.geometry.geometryObjects:
            obj.geometry.buildConvexRepresentation(False)
            obj.geometry = obj.geometry.convex

        root = ET.parse(frames.urdf_path).getroot()
        adjacent = {
            frozenset((parent.get("link", ""), child.get("link", "")))
            for joint in root.findall("joint")
            if (parent := joint.find("parent")) is not None and (child := joint.find("child")) is not None
        }
        self.robot_count = len(self.geometry.geometryObjects)
        # Select the pairs up front: removing from ``collisionPairs`` while iterating over it skips the pair
        # after each removal, which left joint neighbours in the audit.
        for first in range(self.robot_count):
            for second in range(first + 1, self.robot_count):
                same_body = (
                    self.geometry.geometryObjects[first].parentJoint
                    == self.geometry.geometryObjects[second].parentJoint
                )
                if not same_body and frozenset((self.link_name(first), self.link_name(second))) not in adjacent:
                    self.geometry.addCollisionPair(pin.CollisionPair(first, second))
        for name, size, center in (
            ("table", (0.65, 0.70, TABLE_TOP_Z), (0.25, 0, -TABLE_TOP_Z / 2)),
            ("pick_nest", NEST_SIZE_M, (*PICK_XY, NEST_SIZE_M[2] / 2)),
            ("place_nest", NEST_SIZE_M, (*PLACE_XY, NEST_SIZE_M[2] / 2)),
        ):
            idx = self.geometry.addGeometryObject(
                pin.GeometryObject(name, 0, 0, pin.SE3(np.eye(3), np.array(center)), coal.Box(*size))
            )
            for robot_idx in range(self.robot_count):
                if name == "table" and self.link_name(robot_idx) == "link_base":
                    continue
                self.geometry.addCollisionPair(pin.CollisionPair(robot_idx, idx))

        self.geom_data = self.geometry.createData()
        corners_list = []
        for obj in self.geometry.geometryObjects:
            obj.geometry.computeLocalAABB()
            bounds = np.array([obj.geometry.aabb_local.min_, obj.geometry.aabb_local.max_])
            corners_list.append([bounds[[i, j, k], [0, 1, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        self.local_corners = np.asarray(corners_list, dtype=np.float64)
        self.pairs = list(self.geometry.collisionPairs)
        self.pair_indices = np.array([[pair.first, pair.second] for pair in self.pairs], dtype=np.intp)
        self.arm_joint_names = frames.runtime.arm.joint_names
        self.arm_indices = [int(self.model.joints[self.model.getJointId(name)].idx_q) for name in self.arm_joint_names]
        self.right_idx = int(self.model.joints[self.model.getJointId(RIGHT_JOINT)].idx_q)
        self.left_idx = int(self.model.joints[self.model.getJointId(LEFT_JOINT)].idx_q)
        for finger in (RIGHT_JOINT, LEFT_JOINT):
            if self.model.joints[self.model.getJointId(finger)].nq != 1:
                raise RuntimeError("Collision audit requires independently expanded finger joints")
        self.flange_id = self.model.getFrameId(frames.runtime.arm.ee_link)
        self.gripper_id = self.model.getFrameId("bio_gripper_g2_base_link")

    def link_name(self, index: int) -> str:
        obj = self.geometry.geometryObjects[index]
        if index >= self.robot_count:
            return str(obj.name)
        return str(self.model.frames[int(obj.parentFrame)].name)

    def geom_name(self, index: int) -> str:
        return str(self.geometry.geometryObjects[index].name)

    def update(self, arm_q: Any, right: float, left: float) -> np.ndarray:
        q = self.pin.neutral(self.model)
        for idx, value in zip(self.arm_indices, arm_q, strict=True):
            q[idx] = float(value)
        q[self.right_idx], q[self.left_idx] = float(right), float(left)
        self.pin.forwardKinematics(self.model, self.data, q)
        self.pin.updateFramePlacements(self.model, self.data)
        self.pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geom_data)
        transforms = np.array([placement.homogeneous for placement in self.geom_data.oMg])
        corners = np.einsum("gij,gkj->gki", transforms[:, :3, :3], self.local_corners) + transforms[:, None, :3, 3]
        lower, upper = corners.min(axis=1), corners.max(axis=1)
        a, b = self.pair_indices.T
        return np.linalg.norm(np.maximum(0, np.maximum(lower[a] - upper[b], lower[b] - upper[a])), axis=1)

    def pair_distance(self, pair_idx: int) -> float:
        return float(self.pin.computeDistance(self.geometry, self.geom_data, pair_idx).min_distance)

    def pair_result(self, pair_idx: int, distance_m: float) -> CollisionResult:
        pair = self.pairs[pair_idx]
        first = int(pair.first)
        second = int(pair.second)
        return CollisionResult(
            colliding=bool(distance_m < 0.0),
            min_distance_m=float(distance_m),
            link_a=self.link_name(first),
            link_b=self.link_name(second),
            environment=first >= self.robot_count or second >= self.robot_count,
            geometry_a=self.geom_name(first),
            geometry_b=self.geom_name(second),
        )


class BioG2WorkstationCollisionBackend:
    """Pinocchio/Coal workstation collision backend for :class:`SafetyGate`."""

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
                raise RuntimeError("Coal returned a non-finite candidate distance")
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
        predicted = ws.data.oMf[ws.flange_id].homogeneous @ frames.flange_to_gripper
        max_tcp_error_mm = max(
            max_tcp_error_mm, float(np.linalg.norm(predicted[:3, 3] - ws.data.oMf[ws.gripper_id].translation) * 1000)
        )
        for pair_idx, pair in enumerate(ws.pairs):
            second = ws.geom_name(int(pair.second))
            category = "self" if pair.second < ws.robot_count else "table" if second == "table" else "nest"
            # Disjoint world AABBs cannot penetrate. Their separation is also a
            # lower bound on mesh distance, so a pair farther than the current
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
                        "first": ws.geom_name(int(pair.first)),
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

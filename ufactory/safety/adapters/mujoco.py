"""MuJoCo implementation of collision safety ports and URDF kinematic helpers."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ufactory.safety.interfaces import CollisionResult
from ufactory.types import FloatArray

_TOUCH_TOLERANCE_M = 1e-8
_BROADPHASE_MARGIN_PAD_M = 1e-6


@dataclass(frozen=True)
class EnvironmentObstacle:
    """A static axis-aligned box in the robot base frame."""

    name: str
    size_m: tuple[float, float, float]
    center_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        values = (*self.size_m, *self.center_m)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("obstacle dimensions and position must be finite")
        if any(value <= 0.0 for value in self.size_m):
            raise ValueError("obstacle dimensions must be positive")


@dataclass(frozen=True)
class UrdfKinematicGraph:
    """URDF link adjacency and nearest movable-ancestor joints."""

    adjacent_links: frozenset[frozenset[str]]
    movable_joint_of_link: dict[str, str]
    parent_movable_joint: dict[str, str | None]


@dataclass(frozen=True)
class CollisionPairSpec:
    """Immutable metadata for one registered collision pair."""

    model_pair_index: int
    geom_a_id: int
    geom_b_id: int
    link_a: str
    link_b: str
    environment: bool
    geometry_a: str
    geometry_b: str


def urdf_subtree_links(urdf_root: ET.Element, root_link: str) -> frozenset[str]:
    """``root_link`` and every URDF link below it."""
    children: dict[str, list[str]] = {}
    for joint in urdf_root.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is not None and child is not None:
            children.setdefault(parent.get("link", ""), []).append(child.get("link", ""))
    links: set[str] = set()
    stack = [root_link]
    while stack:
        link = stack.pop()
        if link not in links:
            links.add(link)
            stack.extend(children.get(link, ()))
    return frozenset(links)


def build_urdf_kinematic_graph(urdf_root: ET.Element) -> UrdfKinematicGraph:
    """Extract direct link adjacency and movable ancestor joints."""
    adjacent: set[frozenset[str]] = set()
    parent_joint_of_link: dict[str, str] = {}
    joint_parent_link: dict[str, str] = {}
    joint_type: dict[str, str] = {}

    for joint in urdf_root.findall("joint"):
        name = joint.get("name") or ""
        jtype = joint.get("type") or ""
        parent, child = joint.find("parent"), joint.find("child")
        if parent is not None and child is not None:
            parent_name = parent.get("link", "")
            child_name = child.get("link", "")
            adjacent.add(frozenset((parent_name, child_name)))
            if name:
                parent_joint_of_link[child_name] = name
                joint_parent_link[name] = parent_name
                joint_type[name] = jtype

    movable_of_link: dict[str, str] = {}

    def _resolve_movable(link_name: str) -> str:
        cached = movable_of_link.get(link_name)
        if cached is not None:
            return cached
        jname = parent_joint_of_link.get(link_name)
        if jname is None:
            resolved = "__root__"
        elif joint_type.get(jname) != "fixed":
            resolved = jname
        else:
            resolved = _resolve_movable(joint_parent_link[jname])
        movable_of_link[link_name] = resolved
        return resolved

    for link in urdf_root.findall("link"):
        lname = link.get("name") or ""
        if lname:
            _resolve_movable(lname)
    for link_name in list(parent_joint_of_link):
        _resolve_movable(link_name)

    parent_movable: dict[str, str | None] = {"__root__": None}
    for jname, jtype in joint_type.items():
        if jtype != "fixed":
            parent_movable[jname] = _resolve_movable(joint_parent_link[jname])

    return UrdfKinematicGraph(
        adjacent_links=frozenset(adjacent),
        movable_joint_of_link=movable_of_link,
        parent_movable_joint=parent_movable,
    )


def should_skip_robot_pair(
    graph: UrdfKinematicGraph,
    link_a: str,
    link_b: str,
    *,
    tool_links: frozenset[str] = frozenset(),
) -> bool:
    """Return True when two robot links share a rigid body, joint hinge, or flange subtree."""
    if link_a == link_b or frozenset((link_a, link_b)) in graph.adjacent_links:
        return True
    if tool_links and link_a in tool_links and link_b in tool_links:
        return True
    mov_a = graph.movable_joint_of_link.get(link_a, link_a)
    mov_b = graph.movable_joint_of_link.get(link_b, link_b)
    return (
        mov_a == mov_b
        or graph.parent_movable_joint.get(mov_a) == mov_b
        or graph.parent_movable_joint.get(mov_b) == mov_a
    )


def name_spec_body_geoms(spec: Any, *, disable_bitmask: bool = True) -> list[tuple[str, str]]:
    """Assign ``<link>_<idx>`` geom names across an ``MjSpec``."""
    geoms: list[tuple[str, str]] = []
    for body in spec.bodies:
        body_name = str(body.name)
        for idx, geom in enumerate(body.geoms):
            geom_name = f"{body_name}_{idx}"
            geom.name = geom_name
            if disable_bitmask:
                geom.contype = 0
                geom.conaffinity = 0
            geoms.append((geom_name, body_name))
    return geoms


def load_mujoco() -> Any:
    """Import ``mujoco`` lazily or raise a clear installation error."""
    try:
        import mujoco
    except ImportError as exc:
        raise RuntimeError(
            "MuJoCo is required for trajectory collision checks; install with `pip install ufactory-genesis`"
        ) from exc
    return mujoco


class MujocoCollisionBackend:
    """Full-sample self/environment collision and minimum-distance checks via MuJoCo.

    ``tool_root_link`` (the arm flange link) skips every pair whose two links both lie in the URDF subtree rooted at
    it: the flange link, camera stand, cameras, and end effector. That subtree is fixed to the flange, so the relative
    poses inside it depend only on the gripper drive, never on the arm trajectory; whether those parts clear each
    other over the full stroke is an asset property, verified by ``tests/robots/test_tool_internal_clearance.py``.
    Pairs between the subtree and the arm or the environment remain checked.
    """

    def __init__(
        self,
        urdf_path: str | Path,
        *,
        joint_names: tuple[str, ...],
        ee_link: str,
        obstacles: Iterable[EnvironmentObstacle] = (),
        passive_joint_positions: dict[str, float] | None = None,
        tool_root_link: str | None = None,
    ) -> None:
        mujoco = load_mujoco()
        self.mujoco = mujoco
        self.urdf_path = Path(urdf_path).expanduser().resolve()
        if not self.urdf_path.is_file():
            raise FileNotFoundError(self.urdf_path)

        self.joint_names = tuple(joint_names)
        self.ee_link = str(ee_link)
        urdf_root = ET.parse(self.urdf_path).getroot()
        self._graph = build_urdf_kinematic_graph(urdf_root)

        self.tool_links: frozenset[str] = frozenset()
        if tool_root_link is not None:
            if urdf_root.find(f"./link[@name='{tool_root_link}']") is None:
                raise ValueError(f"tool root link {tool_root_link!r} missing from URDF")
            self.tool_links = urdf_subtree_links(urdf_root, tool_root_link)

        spec = mujoco.MjSpec.from_file(str(self.urdf_path))
        spec.compiler.fusestatic = False
        robot_geoms = name_spec_body_geoms(spec, disable_bitmask=True)

        obstacle_list = tuple(obstacles)
        obstacle_names: list[str] = []
        robot_geom_names = {name for name, _ in robot_geoms}
        for obstacle in obstacle_list:
            if obstacle.name in obstacle_names or obstacle.name in robot_geom_names:
                raise ValueError(f"duplicate obstacle/geometry name: {obstacle.name!r}")
            geom = spec.worldbody.add_geom()
            geom.name = obstacle.name
            geom.type = mujoco.mjtGeom.mjGEOM_BOX
            geom.size = [obstacle.size_m[0] * 0.5, obstacle.size_m[1] * 0.5, obstacle.size_m[2] * 0.5]
            geom.pos = list(obstacle.center_m)
            geom.contype = 0
            geom.conaffinity = 0
            obstacle_names.append(obstacle.name)

        planned_pairs: list[tuple[str, str, str, str, bool]] = []
        for idx_a, (geom_a, link_a) in enumerate(robot_geoms):
            for geom_b, link_b in robot_geoms[idx_a + 1 :]:
                if should_skip_robot_pair(self._graph, link_a, link_b, tool_links=self.tool_links):
                    continue
                pair = spec.add_pair()
                pair.geomname1 = geom_a
                pair.geomname2 = geom_b
                pair.condim = 1
                pair.margin = 0.0
                pair.gap = 0.0
                planned_pairs.append((geom_a, geom_b, link_a, link_b, False))
            for obs_name in obstacle_names:
                pair = spec.add_pair()
                pair.geomname1 = geom_a
                pair.geomname2 = obs_name
                pair.condim = 1
                pair.margin = 0.0
                pair.gap = 0.0
                planned_pairs.append((geom_a, obs_name, link_a, obs_name, True))

        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)

        if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, self.ee_link) < 0:
            raise ValueError(f"URDF does not contain end-effector frame {self.ee_link!r}")

        self.q_indices: list[int] = [self._resolve_1dof_qpos(name, label="arm joint") for name in self.joint_names]
        self.neutral = np.asarray(self.model.qpos0, dtype=np.float64).copy()

        self.passive_q_indices: dict[str, int] = {}
        for name, value in (passive_joint_positions or {}).items():
            q_idx = self._resolve_1dof_qpos(name, label="passive joint")
            self.passive_q_indices[name] = q_idx
            self.neutral[q_idx] = float(value)

        self._mimic_map: tuple[tuple[int, int, float, float], ...] = self._resolve_mimic_qpos()
        self._apply_mimics(self.neutral)

        self._obstacle_geom_ids: dict[str, int] = {}
        for obs_name in obstacle_names:
            gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, obs_name))
            if gid < 0:
                raise RuntimeError(f"compiled MuJoCo model missing obstacle {obs_name!r}")
            self._obstacle_geom_ids[obs_name] = gid

        all_pairs: list[CollisionPairSpec] = []
        for model_pair_idx, (geom_a, geom_b, link_a, link_b, env) in enumerate(planned_pairs):
            ga_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_a))
            gb_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom_b))
            all_pairs.append(
                CollisionPairSpec(
                    model_pair_index=model_pair_idx,
                    geom_a_id=ga_id,
                    geom_b_id=gb_id,
                    link_a=link_a,
                    link_b=link_b,
                    environment=env,
                    geometry_a=geom_a,
                    geometry_b=geom_b,
                )
            )
        self._all_pairs: tuple[CollisionPairSpec, ...] = tuple(all_pairs)
        self._active_pairs: tuple[CollisionPairSpec, ...] = self._all_pairs
        self._pair_lookup: dict[frozenset[int], int] = {}
        self._rebuild_pair_lookup()
        self._fromto = np.zeros(6, dtype=np.float64)

    def _resolve_1dof_qpos(self, joint_name: str, *, label: str) -> int:
        mujoco = self.mujoco
        joint_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint_name))
        if joint_id < 0:
            raise ValueError(f"URDF is missing configured {label} {joint_name!r}")
        jtype = int(self.model.jnt_type[joint_id])
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            raise ValueError(f"configured {label} {joint_name!r} must have nq=1")
        return int(self.model.jnt_qposadr[joint_id])

    def _resolve_mimic_qpos(self) -> tuple[tuple[int, int, float, float], ...]:
        """Extract joint mimic couplings compiled natively by MuJoCo from URDF ``<mimic>``."""
        mujoco = self.mujoco
        eq_joint = int(mujoco.mjtEq.mjEQ_JOINT)
        mappings: list[tuple[int, int, float, float]] = []
        for eq_idx in range(int(self.model.neq)):
            if int(self.model.eq_type[eq_idx]) != eq_joint:
                continue
            child_id = int(self.model.eq_obj1id[eq_idx])
            parent_id = int(self.model.eq_obj2id[eq_idx])
            if child_id < 0 or parent_id < 0:
                continue
            offset = float(self.model.eq_data[eq_idx, 0])
            multiplier = float(self.model.eq_data[eq_idx, 1])
            mappings.append(
                (
                    int(self.model.jnt_qposadr[child_id]),
                    int(self.model.jnt_qposadr[parent_id]),
                    multiplier,
                    offset,
                )
            )
        return tuple(mappings)

    def _apply_mimics(self, q: np.ndarray) -> None:
        for child_idx, parent_idx, multiplier, offset in self._mimic_map:
            q[child_idx] = multiplier * q[parent_idx] + offset

    def _rebuild_pair_lookup(self) -> None:
        self._pair_lookup = {
            frozenset((pair.geom_a_id, pair.geom_b_id)): active_idx
            for active_idx, pair in enumerate(self._active_pairs)
        }

    @property
    def collision_pair_count(self) -> int:
        return len(self._active_pairs)

    @property
    def active_pairs(self) -> tuple[CollisionPairSpec, ...]:
        return self._active_pairs

    def filter_pairs(self, predicate: Callable[[CollisionPairSpec], bool]) -> None:
        """Restrict active collision queries to pairs matching ``predicate``."""
        self._active_pairs = tuple(pair for pair in self._active_pairs if predicate(pair))
        self._rebuild_pair_lookup()

    def joint_qpos_index(self, joint_name: str) -> int:
        """Return the ``qpos`` index of ``joint_name`` in the compiled MuJoCo model."""
        return self._resolve_1dof_qpos(joint_name, label="joint")

    def full_q(self, q_rad: FloatArray, *, gripper_drive: float | None = None) -> np.ndarray:
        """Expand arm joint vector + optional gripper drive into the full MuJoCo ``qpos`` vector."""
        values = np.asarray(q_rad, dtype=np.float64).reshape(-1)
        if values.shape != (len(self.q_indices),) or not np.all(np.isfinite(values)):
            raise ValueError(f"joint vector must contain {len(self.q_indices)} finite values")
        q = self.neutral.copy()
        q[self.q_indices] = values
        if gripper_drive is not None:
            drive = float(gripper_drive)
            if not math.isfinite(drive):
                raise ValueError("gripper_drive must be finite")
            if len(self.passive_q_indices) != 1:
                raise ValueError("gripper_drive requires exactly one configured passive drive joint")
            q[next(iter(self.passive_q_indices.values()))] = drive
        self._apply_mimics(q)
        return q

    def set_qpos_and_kinematics(self, qpos: FloatArray) -> None:
        """Write a full MuJoCo ``qpos`` vector directly and update forward kinematics."""
        arr = np.asarray(qpos, dtype=np.float64).reshape(-1)
        if arr.shape != (int(self.model.nq),) or not np.all(np.isfinite(arr)):
            raise ValueError(f"qpos must contain {int(self.model.nq)} finite values")
        self.data.qpos[:] = arr
        self.mujoco.mj_kinematics(self.model, self.data)

    def pair_distance(self, pair: CollisionPairSpec, *, distmax: float = 1e6) -> float:
        """Query exact signed distance for ``pair`` at the current ``data`` kinematics state."""
        return float(
            self.mujoco.mj_geomDistance(
                self.model,
                self.data,
                pair.geom_a_id,
                pair.geom_b_id,
                float(distmax),
                self._fromto,
            )
        )

    def _run_kinematics(self, q_rad: FloatArray, *, gripper_drive: float | None = None) -> None:
        self.set_qpos_and_kinematics(self.full_q(q_rad, gripper_drive=gripper_drive))

    def body_pose_in_base(
        self,
        body_name: str,
        q_rad: FloatArray,
        *,
        gripper_drive: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(position_m, rotation_3x3)`` of ``body_name`` in the world/base frame."""
        body_id = int(self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_BODY, body_name))
        if body_id < 0:
            raise ValueError(f"body {body_name!r} missing from MuJoCo model")
        self._run_kinematics(q_rad, gripper_drive=gripper_drive)
        return (
            np.asarray(self.data.xpos[body_id], dtype=np.float64).copy(),
            np.asarray(self.data.xmat[body_id], dtype=np.float64).reshape(3, 3).copy(),
        )

    def geom_center_in_base(
        self,
        geom_name: str,
        q_rad: FloatArray,
        *,
        gripper_drive: float | None = None,
    ) -> np.ndarray:
        """Return the world-frame center of ``geom_name`` for ``q_rad``."""
        geom_id = int(self.mujoco.mj_name2id(self.model, self.mujoco.mjtObj.mjOBJ_GEOM, geom_name))
        if geom_id < 0:
            raise ValueError(f"geometry {geom_name!r} missing from MuJoCo model")
        self._run_kinematics(q_rad, gripper_drive=gripper_drive)
        return np.asarray(self.data.geom_xpos[geom_id], dtype=np.float64).copy()

    def obstacle_center(self, name: str) -> np.ndarray:
        """Return the current world-frame center of registered obstacle ``name``."""
        geom_id = self._obstacle_geom_ids.get(name)
        if geom_id is None:
            raise ValueError(f"environment obstacle {name!r} not found")
        return np.asarray(self.model.geom_pos[geom_id], dtype=np.float64).copy()

    def set_obstacle_center(self, name: str, center_m: FloatArray | Iterable[float]) -> None:
        """Move registered static obstacle ``name`` to ``center_m`` in place."""
        geom_id = self._obstacle_geom_ids.get(name)
        if geom_id is None:
            raise ValueError(f"environment obstacle {name!r} not found")
        vec = np.asarray(tuple(center_m), dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(vec)):
            raise ValueError("obstacle center must be finite")
        self.model.geom_pos[geom_id] = vec

    @staticmethod
    def _to_result(pair: CollisionPairSpec, distance_m: float) -> CollisionResult:
        return CollisionResult(
            colliding=bool(distance_m <= _TOUCH_TOLERANCE_M),
            min_distance_m=float(distance_m),
            link_a=pair.link_a,
            link_b=pair.link_b,
            environment=pair.environment,
            geometry_a=pair.geometry_a,
            geometry_b=pair.geometry_b,
        )

    def check(self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
        results = self.check_all(q_rad, stage=stage, gripper_drive=gripper_drive)
        if not results:
            return CollisionResult(False, float(np.finfo(np.float64).max))
        return min(results, key=lambda result: result.min_distance_m)

    def check_all(
        self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None
    ) -> tuple[CollisionResult, ...]:
        del stage  # stage is interpreted by trajectory safety check, not this adapter.
        self._run_kinematics(q_rad, gripper_drive=gripper_drive)
        distmax = 1e6
        results: list[CollisionResult] = []
        for pair in self._active_pairs:
            dist = float(
                self.mujoco.mj_geomDistance(
                    self.model,
                    self.data,
                    pair.geom_a_id,
                    pair.geom_b_id,
                    distmax,
                    self._fromto,
                )
            )
            if not math.isfinite(dist):
                raise RuntimeError("MuJoCo returned a non-finite pair distance")
            results.append(self._to_result(pair, dist))
        return tuple(results)

    def check_all_within_margin(
        self,
        q_rad: FloatArray,
        *,
        stage: str,
        margin_m: float,
        gripper_drive: float | None = None,
    ) -> tuple[CollisionResult, ...]:
        """Return only geometry pairs at or inside ``margin_m`` using broad-phase pruning."""
        del stage  # stage is interpreted by trajectory safety check, not this adapter.
        margin = float(margin_m)
        if not math.isfinite(margin) or margin < 0.0:
            raise ValueError("collision margin must be finite and non-negative")

        self._run_kinematics(q_rad, gripper_drive=gripper_drive)
        if not self._active_pairs:
            return ()

        previous_margins = np.asarray(self.model.pair_margin, dtype=np.float64).copy()
        try:
            self.model.pair_margin[:] = margin + _BROADPHASE_MARGIN_PAD_M
            self.mujoco.mj_collision(self.model, self.data)

            candidate_indices: set[int] = set()
            ncon = int(self.data.ncon)
            for idx in range(ncon):
                contact = self.data.contact[idx]
                active_idx = self._pair_lookup.get(frozenset((int(contact.geom1), int(contact.geom2))))
                if active_idx is not None:
                    candidate_indices.add(active_idx)

            distmax = margin + 1e-3
            results: list[CollisionResult] = []
            for active_idx in sorted(candidate_indices):
                pair = self._active_pairs[active_idx]
                dist = float(
                    self.mujoco.mj_geomDistance(
                        self.model,
                        self.data,
                        pair.geom_a_id,
                        pair.geom_b_id,
                        distmax,
                        self._fromto,
                    )
                )
                if not math.isfinite(dist):
                    raise RuntimeError("MuJoCo returned a non-finite candidate distance")
                if dist <= margin or dist <= _TOUCH_TOLERANCE_M:
                    results.append(self._to_result(pair, dist))
            return tuple(results)
        finally:
            self.model.pair_margin[:] = previous_margins


class StageAwareObjectCollisionBackend:
    """Relocate the pick-place cube obstacle after the object has been moved.

    Trajectory checks keep a single static ``object`` box. After place, the real cube is
    at the target, but a spawn-only model falsely flags the return-to-home path
    (especially the legacy y+ place layout). Stages listed in
    ``relocated_stages`` use ``place_center_m``; all others use ``spawn_center_m``.

    Scope boundary: this static stage switch checks clearance against the resting
    object at spawn/place and does **not** model the swept volume of a carried
    payload attached to the end effector during transit. Transit payload clearance
    must be verified with a tool-attached payload envelope or dynamic simulation.
    """

    def __init__(
        self,
        backend: MujocoCollisionBackend,
        *,
        object_name: str = "object",
        spawn_center_m: tuple[float, float, float],
        place_center_m: tuple[float, float, float],
        relocated_stages: tuple[str, ...] = (
            "place-descend",
            "place-settle",
            "release",
            "retreat",
            "return-home",
        ),
    ) -> None:
        self._backend = backend
        self._object_name = str(object_name)
        self._spawn = np.asarray(spawn_center_m, dtype=np.float64).reshape(3)
        self._place = np.asarray(place_center_m, dtype=np.float64).reshape(3)
        self._relocated_stages = frozenset(str(stage) for stage in relocated_stages)
        # Validate obstacle presence up front and seed at spawn.
        self._backend.obstacle_center(self._object_name)
        self._current = "spawn"
        self._backend.set_obstacle_center(self._object_name, self._spawn)

    @property
    def collision_pair_count(self) -> int:
        return self._backend.collision_pair_count

    def _apply_stage(self, stage: str) -> None:
        key = "place" if stage in self._relocated_stages else "spawn"
        if key == self._current:
            return
        self._backend.set_obstacle_center(self._object_name, self._place if key == "place" else self._spawn)
        self._current = key

    def check(self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
        results = self.check_all(q_rad, stage=stage, gripper_drive=gripper_drive)
        if not results:
            return CollisionResult(False, float(np.finfo(np.float64).max))
        return min(results, key=lambda result: result.min_distance_m)

    def check_all(
        self, q_rad: FloatArray, *, stage: str, gripper_drive: float | None = None
    ) -> tuple[CollisionResult, ...]:
        self._apply_stage(stage)
        return self._backend.check_all(q_rad, stage=stage, gripper_drive=gripper_drive)

    def check_all_within_margin(
        self,
        q_rad: FloatArray,
        *,
        stage: str,
        margin_m: float,
        gripper_drive: float | None = None,
    ) -> tuple[CollisionResult, ...]:
        self._apply_stage(stage)
        return self._backend.check_all_within_margin(
            q_rad,
            stage=stage,
            margin_m=margin_m,
            gripper_drive=gripper_drive,
        )

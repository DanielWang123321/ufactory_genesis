"""Parts fixed to the flange never collide with each other over the full gripper stroke, except by design.

Safety preflight skips every pair inside the flange subtree (flange link, camera stand, cameras, end effector;
``MujocoCollisionBackend(tool_root_link=...)``): their relative poses depend only on the gripper drive, never on
the arm trajectory. This test is the check that replaces it: for every end-effector / accessory combination it sweeps
the single independent drive joint over its full URDF range and allows only the designed contacts.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from ufactory.robots.assembly import accessories, compose_robot_urdf  # noqa: E402
from ufactory.robots.registry import get_robot_profile  # noqa: E402
from ufactory.safety.adapters.mujoco import build_urdf_kinematic_graph, urdf_subtree_links  # noqa: E402

# One robot per tool flange: parts and their mounts are shared by every robot on the same flange.
FLANGE_ROBOTS = ("xarm6_1305", "lite6")
END_EFFECTORS = (
    "gripper_g2",
    "vacuum_gripper",
    "robotiq_2f_85",
    "robotiq_2f_140",
    "lite6_gripper",
    "lite6_vacuum_gripper",
)
# Bio Gripper G2 uses BioG2WorkstationCollisionBackend (ufactory/simulation/bio_g2_collision.py).
SAMPLES = 11
MOUNT_OVERLAP_TOL_M = -2e-6
TOUCH_TOL_M = 1e-6

# Combos whose flange subtree contains only link6 and one directly adjacent tool/stand body.
SINGLE_MOUNT_COMBOS = frozenset(
    {
        ("xarm6_1305", "vacuum_gripper", None),
        ("lite6", "lite6_vacuum_gripper", None),
        ("xarm6_1305", None, "camera_stand"),
        ("lite6", None, "camera_stand"),
    }
)


def _four_bar(prefix: str) -> tuple[frozenset[str], ...]:
    return (
        # Loop closure: the finger pin sits in the inner knuckle at every opening.
        frozenset((f"{prefix}left_finger", f"{prefix}left_inner_knuckle")),
        frozenset((f"{prefix}right_finger", f"{prefix}right_inner_knuckle")),
    )


# Contacts present over the whole stroke (joint pins), and finger contacts allowed only at the closed end.
PIN_CONTACTS: dict[str, tuple[frozenset[str], ...]] = {
    "gripper_g2": _four_bar(""),
    "robotiq_2f_85": _four_bar("robotiq_2f_85_"),
    "robotiq_2f_140": _four_bar("robotiq_2f_140_"),
}
CLOSED_FINGER_CONTACT: dict[str, frozenset[str]] = {
    "gripper_g2": frozenset(("left_finger", "right_finger")),
    "robotiq_2f_85": frozenset(("robotiq_2f_85_left_finger", "robotiq_2f_85_right_finger")),
    "robotiq_2f_140": frozenset(("robotiq_2f_140_left_finger", "robotiq_2f_140_right_finger")),
    "lite6_gripper": frozenset(("uflite_finger1", "uflite_finger2")),
}
# Mating adapter-to-gripper base pairs mounted as sibling children of link6 (or ft_sensor_ai1500_output).
# MuJoCo convex-hulls the concave adapter bore, so the gripper base spigot shows a fixed negative depth.
MOUNT_BORE_CONTACTS: dict[str, dict[frozenset[str], float]] = {
    "robotiq_2f_85": {frozenset(("robotiq_mounting", "robotiq_2f_85_base_link")): -0.006241},
    "robotiq_2f_140": {frozenset(("robotiq_mounting", "robotiq_2f_140_base_link")): -0.006258},
}
EXPECTED_CLOSED_SAMPLES: dict[str, list[int]] = {
    "gripper_g2": [SAMPLES - 1],
    "robotiq_2f_85": [SAMPLES - 1],
    "robotiq_2f_140": [SAMPLES - 1],
    "lite6_gripper": [0],
}


def _combinations() -> list[tuple[str, str | None, str | None]]:
    combos = []
    for robot in FLANGE_ROBOTS:
        profile = get_robot_profile(robot)
        for end_effector in (None, *(e for e in END_EFFECTORS if profile.supports(e))):
            for accessory in (None, *accessories()):
                if end_effector is None and accessory is None:
                    continue
                if accessory is not None and not profile.supports_accessory(accessory, end_effector):
                    continue
                combos.append((robot, end_effector, accessory))
    return combos


def _sweep(
    robot: str, end_effector: str | None, accessory: str | None
) -> tuple[dict[frozenset[str], list[int]], int, dict[frozenset[str], float], list[int]]:
    """Check every non-adjacent link pair in the flange subtree with ``fusestatic=False`` and ``mj_geomDistance``."""
    profile = get_robot_profile(robot)
    urdf = Path(compose_robot_urdf(robot, end_effector, accessory=accessory, visual="stl"))
    root = ET.parse(urdf).getroot()
    arm_joints = tuple(f"joint{i}" for i in range(1, profile.dof + 1))
    drives = [
        joint
        for joint in root.findall("joint")
        if joint.get("type") in {"revolute", "prismatic"}
        and joint.find("mimic") is None
        and joint.get("name") not in arm_joints
    ]
    assert len(drives) <= 1, f"{end_effector}: expected at most one independent drive joint"
    values: list[float | None] = [None]
    drive_name: str | None = None
    if drives:
        drive_name = str(drives[0].get("name"))
        limit = drives[0].find("limit")
        assert limit is not None
        lower, upper = float(limit.get("lower")), float(limit.get("upper"))
        values = list(np.linspace(lower, upper, SAMPLES))

    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.compiler.fusestatic = False
    model = spec.compile()
    data = mujoco.MjData(model)
    graph = build_urdf_kinematic_graph(root)
    tool = urdf_subtree_links(root, profile.ee_link)
    adjacent = {
        frozenset((str(parent.get("link")), str(child.get("link"))))
        for joint in root.findall("joint")
        if (parent := joint.find("parent")) is not None and (child := joint.find("child")) is not None
    }
    by_link: dict[str, list[int]] = {}
    for gid in range(model.ngeom):
        body_name = str(model.body(model.geom_bodyid[gid]).name)
        if body_name in tool:
            by_link.setdefault(body_name, []).append(gid)
    links = sorted(by_link)
    pairs = [(la, lb) for i, la in enumerate(links) for lb in links[i + 1 :] if frozenset((la, lb)) not in adjacent]
    mimic_ids = []
    for child, parent, mult, offset in graph.mimic_joints:
        cid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, child))
        pid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, parent))
        if cid >= 0 and pid >= 0:
            mimic_ids.append((int(model.jnt_qposadr[cid]), int(model.jnt_qposadr[pid]), mult, offset))
    drive_adr = (
        int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, drive_name)])
        if drive_name is not None
        else None
    )

    fromto = np.zeros(6, dtype=np.float64)
    collisions: dict[frozenset[str], list[int]] = {}
    min_pair_dist: dict[frozenset[str], float] = {}
    fingers = CLOSED_FINGER_CONTACT.get(end_effector or "")
    finger_touches: list[int] = []
    for index, drive in enumerate(values):
        data.qpos[:] = model.qpos0
        if drive_adr is not None and drive is not None:
            data.qpos[drive_adr] = float(drive)
        for cadr, padr, mult, offset in mimic_ids:
            data.qpos[cadr] = mult * data.qpos[padr] + offset
        mujoco.mj_kinematics(model, data)
        for la, lb in pairs:
            key = frozenset((la, lb))
            min_dist = float("inf")
            for ga in by_link[la]:
                for gb in by_link[lb]:
                    d = float(mujoco.mj_geomDistance(model, data, ga, gb, 1.0, fromto))
                    if d < min_dist:
                        min_dist = d
            if min_dist < min_pair_dist.get(key, float("inf")):
                min_pair_dist[key] = min_dist
            if min_dist < MOUNT_OVERLAP_TOL_M:
                collisions.setdefault(key, []).append(index)
            if fingers is not None and key == fingers and min_dist <= TOUCH_TOL_M:
                finger_touches.append(index)
    return collisions, len(pairs), min_pair_dist, finger_touches


@pytest.mark.parametrize(("robot", "end_effector", "accessory"), _combinations())
def test_flange_subtree_parts_only_touch_by_design(robot: str, end_effector: str | None, accessory: str | None) -> None:
    collisions, checked, min_pair_dist, finger_touches = _sweep(robot, end_effector, accessory)
    if (robot, end_effector, accessory) in SINGLE_MOUNT_COMBOS:
        assert checked == 0, f"{robot} + {end_effector} + {accessory}: expected only directly adjacent flange pair"
        return
    assert checked > 0, f"{robot} + {end_effector} + {accessory}: expected non-empty flange subtree pairs"
    pins = set(PIN_CONTACTS.get(end_effector or "", ()))
    for pair in pins:
        assert collisions.get(pair) == list(range(SAMPLES)), f"loop-closure pin {sorted(pair)} should always touch"
    bore_seats = MOUNT_BORE_CONTACTS.get(end_effector or "", {})
    for pair, expected_depth in bore_seats.items():
        assert collisions.get(pair) == list(range(SAMPLES)), f"adapter bore seat {sorted(pair)} missing"
        assert min_pair_dist[pair] == pytest.approx(expected_depth, abs=2e-4), (
            f"adapter bore seat {sorted(pair)} depth drifted: {min_pair_dist[pair]:.6f} m"
        )
    fingers = CLOSED_FINGER_CONTACT.get(end_effector or "")
    if fingers is not None:
        assert finger_touches == EXPECTED_CLOSED_SAMPLES[str(end_effector)], f"finger contact {finger_touches}"
    allowed = pins | set(bore_seats) | ({fingers} if fingers is not None else set())
    unexpected = {tuple(sorted(pair)): samples for pair, samples in collisions.items() if pair not in allowed}
    assert not unexpected, f"{robot} + {end_effector} + {accessory}: unexpected contacts {unexpected}"


def test_camera_parts_are_checked_with_fusestatic_disabled() -> None:
    # With spec.compiler.fusestatic = False, stand and camera pairs are checked directly via mj_geomDistance.
    collisions, checked, _min_pair_dist, _finger_touches = _sweep("xarm6_1305", None, "d435")
    assert checked > 0
    assert collisions == {}

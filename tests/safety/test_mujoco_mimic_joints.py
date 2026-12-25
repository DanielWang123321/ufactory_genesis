"""MuJoCo URDF mimic joint expansion, including URDFs where <mimic> precedes its parent."""

from __future__ import annotations

import numpy as np
import pytest
from _urdf_mimic import resolve_urdf_mimic_qpos

from ufactory.robots.assembly import compose_robot_urdf
from ufactory.safety.adapters.mujoco import MujocoCollisionBackend


@pytest.mark.parametrize(
    ("robot", "ee", "drive_joint"),
    [
        ("xarm6_1305", "gripper_g2", "drive_joint"),
        ("xarm6_1305", "bio_gripper_g2", "bio_gripper_g2_right_finger_joint"),
        ("xarm6_1305", "robotiq_2f_85", "robotiq_2f_85_drive_joint"),
        ("xarm6_1305", "robotiq_2f_140", "robotiq_2f_140_drive_joint"),
        ("lite6", "lite6_gripper", "finger_joint1"),
    ],
)
def test_mujoco_native_eq_joint_matches_urdf_mimic_xml(robot: str, ee: str, drive_joint: str) -> None:
    mujoco = pytest.importorskip("mujoco")

    urdf = compose_robot_urdf(robot, ee)
    backend = MujocoCollisionBackend(
        urdf,
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        ee_link="link6",
        passive_joint_positions={drive_joint: 0.0},
    )
    expected = sorted(resolve_urdf_mimic_qpos(mujoco, backend.model, urdf))
    actual = sorted(backend._mimic_map)
    assert expected, f"{robot}+{ee} should declare URDF <mimic> joints"
    assert len(actual) == len(expected)
    for (ac, ap, am, ao), (ec, ep, em, eo) in zip(actual, expected, strict=True):
        assert (ac, ap) == (ec, ep)
        assert am == pytest.approx(em, abs=1e-12)
        assert ao == pytest.approx(eo, abs=1e-12)


def test_bio_g2_mimic_expansion_and_symmetric_fingers() -> None:
    pytest.importorskip("mujoco")

    bio_urdf = compose_robot_urdf("xarm6_1305", "bio_gripper_g2")
    backend = MujocoCollisionBackend(
        bio_urdf,
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        ee_link="link6",
        passive_joint_positions={"bio_gripper_g2_right_finger_joint": 0.0395},
    )
    left_idx = backend.joint_qpos_index("bio_gripper_g2_left_finger_joint")
    right_idx = backend.joint_qpos_index("bio_gripper_g2_right_finger_joint")

    q0 = np.zeros(6, dtype=np.float64)
    q_open = backend.full_q(q0)
    assert q_open[right_idx] == pytest.approx(0.0395, abs=1e-9)
    assert q_open[left_idx] == pytest.approx(-0.0395, abs=1e-9)

    q_closed = backend.full_q(q0, gripper_drive=0.0)
    assert q_closed[right_idx] == pytest.approx(0.0, abs=1e-9)
    assert q_closed[left_idx] == pytest.approx(0.0, abs=1e-9)

    # Verify the two finger frames are symmetric across the bio_gripper_g2_base_link Y midplane.
    for drive, expected_half_y in ((0.0395, 0.0395), (0.0, 0.0)):
        base_pos, base_rot = backend.body_pose_in_base("bio_gripper_g2_base_link", q0, gripper_drive=drive)
        left_world, _ = backend.body_pose_in_base("bio_gripper_g2_left_finger", q0, gripper_drive=drive)
        right_world, _ = backend.body_pose_in_base("bio_gripper_g2_right_finger", q0, gripper_drive=drive)
        left_pos = base_rot.T @ (left_world - base_pos)
        right_pos = base_rot.T @ (right_world - base_pos)
        assert left_pos[1] == pytest.approx(-expected_half_y, abs=1e-6)
        assert right_pos[1] == pytest.approx(expected_half_y, abs=1e-6)


def test_default_g2_expands_all_mimic_joints() -> None:
    pytest.importorskip("mujoco")

    g2_urdf = compose_robot_urdf("xarm6_1305", "gripper_g2")
    backend = MujocoCollisionBackend(
        g2_urdf,
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        ee_link="link6",
        passive_joint_positions={"drive_joint": 0.057210812728026743},
    )
    drive_idx = backend.joint_qpos_index("drive_joint")
    q_full = backend.full_q(np.zeros(6), gripper_drive=0.4)
    assert q_full[drive_idx] == pytest.approx(0.4, abs=1e-9)
    for mimic_name in (
        "left_finger_joint",
        "left_inner_knuckle_joint",
        "right_outer_knuckle_joint",
        "right_finger_joint",
        "right_inner_knuckle_joint",
    ):
        idx = backend.joint_qpos_index(mimic_name)
        assert q_full[idx] == pytest.approx(0.4, abs=1e-9), mimic_name


@pytest.mark.parametrize("gripper", ["robotiq_2f_85", "robotiq_2f_140"])
def test_robotiq_expands_all_mimic_joints(gripper: str) -> None:
    pytest.importorskip("mujoco")

    urdf = compose_robot_urdf("xarm6_1305", gripper)
    drive_name = f"{gripper}_drive_joint"
    backend = MujocoCollisionBackend(
        urdf,
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        ee_link="link6",
        passive_joint_positions={drive_name: 0.05},
    )
    drive_val = 0.4
    q_full = backend.full_q(np.zeros(6), gripper_drive=drive_val)
    assert q_full[backend.joint_qpos_index(drive_name)] == pytest.approx(drive_val, abs=1e-9)
    expected_multipliers = {
        f"{gripper}_left_inner_knuckle_joint": 1.0,
        f"{gripper}_left_finger_joint": 1.0,
        f"{gripper}_right_outer_knuckle_joint": 1.0,
        f"{gripper}_right_inner_knuckle_joint": 1.0,
        f"{gripper}_right_finger_joint": 1.0,
    }
    for mimic_name, mult in expected_multipliers.items():
        idx = backend.joint_qpos_index(mimic_name)
        assert q_full[idx] == pytest.approx(drive_val * mult, abs=1e-9), mimic_name

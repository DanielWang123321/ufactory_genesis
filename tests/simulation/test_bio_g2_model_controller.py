"""Fast regressions for Bio Gripper G2 units, geometry, virtual work, and controller transitions."""

from __future__ import annotations

import copy
import functools
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from ufactory.cli import pick_place as pick_place_cli
from ufactory.robots.paths import bio_gripper_g2_movable_visual_urdf, bio_gripper_g2_urdf
from ufactory.simulation.bio_g2_controller import BioGripperG2Controller, GripperController
from ufactory.simulation.bio_g2_model import (
    BASE_INERTIA_SCALE,
    DEFAULT_SPEED_MM_S,
    MAX_SPEED_MM_S,
    MIN_SPEED_MM_S,
    SPEEDS_MM_S,
    BioGripperG2Model,
    bio_g2_physics_summary,
    bio_g2_speed_mm_s_from_percent,
    bio_g2_speed_percent_from_mm_s,
    drive_limit_n,
    finger_force_n,
    gap_to_q,
    q_to_gap,
)
from ufactory.simulation.bio_g2_model import (
    LEFT_JOINT as LEFT,
)
from ufactory.simulation.bio_g2_model import (
    RIGHT_JOINT as RIGHT,
)
from ufactory.trajectory.bio_g2_replay import (
    COMBO_MODEL_PATH,
    DOWN_QUAT_WXYZ,
    PLACE_XY,
    base_link_xyz_to_grasp_xyz,
    build_xarm6_combo_model,
    default_phases,
    grasp_xyz_to_base_link_xyz,
)

MODEL_PATH = Path(bio_gripper_g2_urdf())


class FakeAdapter:
    def __init__(self):
        self.q, self.v, self.resets, self.calls = gap_to_q(150), 0.0, 0, []

    def state(self):
        return self.q, self.v, -self.q, -self.v

    def set_force_limit(self, limit):
        self.calls.append(("limit", limit))

    def servo(self, q, v):
        self.calls.append(("servo", q, v))

    def initialize(self, q):
        self.q, self.v = q, 0.0
        self.resets += 1


@pytest.mark.parametrize("gap", [71, 80, 110, 140, 150])
def test_units_and_virtual_work(gap):
    q = gap_to_q(gap)
    assert q_to_gap(q, -q) == pytest.approx(gap)
    assert q_to_gap(q) == pytest.approx(gap)
    for force in (1, 25, 50, 75, 100):
        dq = 0.001
        assert drive_limit_n(force) * dq == pytest.approx(finger_force_n(force) * 2 * dq)
    assert SPEEDS_MM_S == (500 / 12, 1000 / 12, 2000 / 12, 3000 / 12, 4000 / 12)


@pytest.mark.parametrize(
    ("force_percent", "expected_single_n"),
    [(1, 4.0), (25, 8.0), (50, 12.0), (75, 16.0), (100, 20.0)],
)
def test_force_curve_matches_official_five_point_calibration(force_percent, expected_single_n):
    assert finger_force_n(force_percent) == pytest.approx(expected_single_n)
    assert drive_limit_n(force_percent) == pytest.approx(2.0 * expected_single_n)


def test_speed_percent_and_mm_s_conversions():
    assert bio_g2_speed_mm_s_from_percent(0) == 0.0
    assert bio_g2_speed_mm_s_from_percent(10) == pytest.approx(MIN_SPEED_MM_S)
    assert bio_g2_speed_mm_s_from_percent(50) == pytest.approx(DEFAULT_SPEED_MM_S)
    assert bio_g2_speed_mm_s_from_percent(100) == pytest.approx(MAX_SPEED_MM_S)
    assert bio_g2_speed_percent_from_mm_s(0.0) == 0.0
    assert bio_g2_speed_percent_from_mm_s(DEFAULT_SPEED_MM_S) == pytest.approx(50.0)
    assert bio_g2_speed_percent_from_mm_s(MAX_SPEED_MM_S) == pytest.approx(100.0)


def test_mass_inertia_and_mimic():
    model = BioGripperG2Model.load()
    summary = bio_g2_physics_summary()
    assert model.total_mass_kg == pytest.approx(0.79, abs=1e-12)
    assert summary["total_mass_kg"] == pytest.approx(0.79, abs=1e-12)
    robot = ET.parse(MODEL_PATH).getroot()
    masses = [float(n.get("value")) for n in robot.findall("link/inertial/mass")]
    assert sum(masses) == pytest.approx(0.79, abs=1e-12)
    assert all(m > 0 for m in masses)
    assert BASE_INERTIA_SCALE == pytest.approx(1.9719005072482427)
    for node in robot.findall("link/inertial/inertia"):
        a = {k: float(v) for k, v in node.attrib.items()}
        matrix = [
            [a["ixx"], a["ixy"], a["ixz"]],
            [a["ixy"], a["iyy"], a["iyz"]],
            [a["ixz"], a["iyz"], a["izz"]],
        ]
        assert np.linalg.eigvalsh(matrix).min() > 0
    mimic = robot.find(f"joint[@name='{LEFT}']/mimic")
    assert mimic is not None
    assert mimic.get("joint") == RIGHT and float(mimic.get("multiplier")) == -1.0


FINGER_JOINT_XYZ = np.array([0.059, 0.0, 0.027])


@functools.lru_cache(maxsize=None)
def _link_meshes(link_name):
    """G2 visual (GLB + visual origin) and collision hulls of one link, in the link frame."""
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("DracoPy")
    urdf = Path(bio_gripper_g2_movable_visual_urdf())
    link = ET.parse(urdf).getroot().find(f"link[@name='{link_name}']")

    def load(node):
        return trimesh.load((urdf.parent / node.find("geometry/mesh").get("filename")).resolve(), force="mesh")

    visual = load(link.find("visual"))
    visual.apply_translation(np.fromstring(link.find("visual/origin").get("xyz"), sep=" "))
    return visual, [load(node) for node in link.findall("collision")]


def _outside_m(hulls, points):
    """Lower bound of the distance outside the union of convex hulls (<= 0 inside)."""
    worst = np.full(len(points), np.inf)
    for hull in hulls:
        offsets = np.einsum("fk,fk->f", hull.face_normals, hull.triangles[:, 0])
        worst = np.minimum(worst, (points @ hull.face_normals.T - offsets).max(axis=1))
    return worst


@pytest.mark.parametrize("side", ["left", "right"])
def test_finger_collision_hulls_follow_the_g2_visual(side):
    name = f"bio_gripper_g2_{side}_finger"
    for path in (MODEL_PATH, Path(bio_gripper_g2_movable_visual_urdf())):
        link = ET.parse(path).getroot().find(f"link[@name='{name}']")
        assert [node.get("name") for node in link.findall("collision")] == [f"{name}_convex_{i}" for i in range(5)]
    visual, hulls = _link_meshes(name)
    assert all(hull.is_convex and hull.is_watertight for hull in hulls)
    vertices = visual.vertices
    finger = vertices[:, 0] >= -0.025
    assert _outside_m(hulls, vertices[finger]).max() < 1e-6
    tips = [vertices[:, 0].max(), max(hull.bounds[1, 0] for hull in hulls)]
    assert tips[1] == pytest.approx(tips[0], abs=1e-9)
    # The slider has no hull: it stays inside the base hull over the full stroke.
    _, (base,) = _link_meshes("bio_gripper_g2_base_link")
    direction = np.array([0.0, -1.0 if side == "left" else 1.0, 0.0])
    for q in (0.0, gap_to_q(150)):
        assert _outside_m([base], vertices[~finger] + FINGER_JOINT_XYZ + q * direction).max() < 1e-6


@pytest.mark.parametrize("gap", [71, 80, 110, 140, 150])
def test_gripping_face_ray_intersections(gap):
    for side in ("left", "right"):
        sign = -1.0 if side == "left" else 1.0
        visual, hulls = _link_meshes(f"bio_gripper_g2_{side}_finger")
        shift = FINGER_JOINT_XYZ + [0.0, sign * gap_to_q(gap), 0.0]
        expected_y = sign * gap / 2000
        assert (sign * (hulls[0].vertices[:, 1] + shift[1])).min() >= gap / 2000 - 1e-8
        # Collision face: the exact closed-gap plane. Visual face: within the 0.36 deg GLB yaw residual.
        for mesh, tolerance in ((hulls[0], 1e-8), (visual, 3.5e-4)):
            tri = mesh.triangles + shift
            a = tri[:, 0][:, [0, 2]]
            u, v = tri[:, 1][:, [0, 2]] - a, tri[:, 2][:, [0, 2]] - a
            det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            valid = abs(det) > 1e-14
            divisor = np.where(valid, det, 1)
            for x in (0.095, 0.1155, 0.128):
                b = np.array([x, 0.05]) - a
                c = (b[:, 0] * v[:, 1] - b[:, 1] * v[:, 0]) / divisor
                d = (u[:, 0] * b[:, 1] - u[:, 1] * b[:, 0]) / divisor
                hit = valid & (c >= -1e-8) & (d >= -1e-8) & (c + d <= 1 + 1e-8)
                y = tri[:, 0, 1] + c * (tri[:, 1, 1] - tri[:, 0, 1]) + d * (tri[:, 2, 1] - tri[:, 0, 1])
                assert hit.any()
                inner_y = y[hit].max() if side == "left" else y[hit].min()
                assert inner_y == pytest.approx(expected_y, abs=tolerance)


@pytest.mark.parametrize("field", ["position_mm", "speed_mm_s", "force_percent"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -1, 0, 10000])
def test_invalid_commands_are_atomic(field, value):
    adapter = FakeAdapter()
    controller = GripperController(adapter)
    controller.command(110)
    before = copy.deepcopy({k: v for k, v in vars(controller).items() if k != "adapter"})
    calls = copy.deepcopy(adapter.calls)
    arguments = dict(position_mm=110, speed_mm_s=500 / 3, force_percent=50)
    arguments[field] = value
    with pytest.raises(ValueError):
        controller.command(**arguments)
    assert {k: v for k, v in vars(controller).items() if k != "adapter"} == before
    assert adapter.calls == calls


def test_rate_limit_pause_force_reversal_and_reset():
    adapter = FakeAdapter()
    controller = BioGripperG2Controller(adapter)
    controller.command(71, speed_mm_s=500 / 12, force_percent=100)
    old_q = controller.reference_q_m
    controller.apply(0.02)
    assert old_q - controller.reference_q_m == pytest.approx((500 / 12) * 0.02 / 1000)
    controller.integral_n = -30
    controller.pause()
    reference = controller.reference_q_m
    controller.command(150, force_percent=1)
    assert controller.paused
    assert abs(controller.integral_n) <= 8
    assert adapter.calls[-2] == ("limit", 8.0)
    for _ in range(5):
        controller.apply(0.02)
    assert controller.reference_q_m == reference and adapter.resets == 0
    controller.resume()
    assert controller.integral_n == 0
    controller.apply(0.02)
    assert adapter.resets == 0
    for gap in (71, 110, 150, 110):
        controller.reset(gap)
        assert q_to_gap(adapter.q) == pytest.approx(gap)
        assert controller.integral_n == 0 and not controller.paused
    assert adapter.resets == 4

    # Test speed_percent=0 pauses and speed_percent=50 resumes at 2000 rpm (166.67 mm/s)
    controller.command(71, speed_percent=0, force_percent=50)
    assert controller.paused
    controller.command(71, speed_percent=50, force_percent=50)
    assert not controller.paused
    assert controller.speed_mm_s == pytest.approx(DEFAULT_SPEED_MM_S)


def test_conditional_integral_does_not_wind_up_at_saturation():
    adapter = FakeAdapter()
    controller = GripperController(adapter)
    controller.command(71, force_percent=1)
    for _ in range(200):
        controller.apply(0.02)
    before = controller.integral_n
    for _ in range(100):
        controller.apply(0.02)
    assert controller.integral_n == before
    assert abs(controller.integral_n) <= 8
    assert adapter.resets == 0


@pytest.mark.parametrize("dt", [0, -1, float("nan"), float("inf")])
def test_invalid_dt_is_atomic(dt):
    adapter = FakeAdapter()
    controller = GripperController(adapter)
    before = copy.deepcopy({k: v for k, v in vars(controller).items() if k != "adapter"})
    calls = copy.deepcopy(adapter.calls)
    with pytest.raises(ValueError):
        controller.apply(dt)
    assert {k: v for k, v in vars(controller).items() if k != "adapter"} == before
    assert calls == adapter.calls


def test_xarm6_combo_model_preserves_gripper_mass_and_mimic():
    model_info = build_xarm6_combo_model()
    phases = {p.name: p for p in default_phases()}
    phase_names = [p.name for p in default_phases()]
    assert phase_names[phase_names.index("release") : phase_names.index("return_home") + 1] == [
        "release",
        "retreat_up",
        "return_home",
    ]
    assert phases["retreat_up"].start_grasp_xyz[:2] == PLACE_XY
    assert phases["retreat_up"].end_grasp_xyz[:2] == PLACE_XY
    assert phases["retreat_up"].end_grasp_xyz[2] > phases["retreat_up"].start_grasp_xyz[2]
    assert model_info["visual_format"] == "glb"
    assert model_info["gripper_mass_kg"] == pytest.approx(0.79, abs=1e-12)
    assert model_info["total_mass_kg"] == pytest.approx(model_info["arm_mass_kg"] + 0.79, abs=1e-12)
    root = ET.parse(COMBO_MODEL_PATH).getroot()
    visual_meshes = root.findall("link/visual/geometry/mesh")
    assert len(visual_meshes) == 10
    for mesh_node in visual_meshes:
        filename = mesh_node.get("filename") or ""
        assert filename.endswith(".glb"), filename
        assert (COMBO_MODEL_PATH.parent / filename).resolve().is_file(), filename
    gripper_links = [
        n
        for n in root.findall("link")
        if (n.get("name") or "").startswith("bio_gripper_g2_") and n.find("inertial/mass") is not None
    ]
    assert len(gripper_links) == 3
    gripper_mass = sum(float(n.find("inertial/mass").get("value")) for n in gripper_links)
    assert gripper_mass == pytest.approx(0.79, abs=1e-12)
    mimic = root.find(f"joint[@name='{LEFT}']/mimic")
    assert mimic is not None and mimic.get("joint") == RIGHT and float(mimic.get("multiplier")) == -1.0

    target_grasp = np.array([0.38, -0.12, 0.438], dtype=np.float64)
    base_xyz = grasp_xyz_to_base_link_xyz(target_grasp)
    recovered = base_link_xyz_to_grasp_xyz(base_xyz, DOWN_QUAT_WXYZ)
    assert np.allclose(recovered, target_grasp, atol=1e-12)

    for bad_args in (
        ["--speed-mm-s", "10"],
        ["--force-percent", "0"],
    ):
        with pytest.raises(SystemExit) as exc_info:
            pick_place_cli.main(["--robot", "xarm6", "--gripper", "bio_gripper_g2", "--mode", "sim", *bad_args])
        assert exc_info.value.code == 2


def test_symmetric_split_drive_adapter_and_modal_controller_feedback():
    from types import SimpleNamespace

    from ufactory.simulation.bio_g2_adapter import (
        BIO_G2_MIMIC_SOL_PARAMS,
        BioG2GenesisAdapter,
        configure_bio_g2_mimic_constraints,
    )
    from ufactory.simulation.bio_g2_controller import ServoParameters

    calls = []
    robot = SimpleNamespace(
        joints=[
            SimpleNamespace(name=RIGHT, dofs_idx_local=[6]),
            SimpleNamespace(name=LEFT, dofs_idx_local=[7]),
        ],
        equalities=[
            SimpleNamespace(
                name="mimic_bio_gripper_g2_left_finger_joint_to_bio_gripper_g2_right_finger_joint",
                set_sol_params=lambda p: calls.append(("eq", list(p))),
            )
        ],
        set_dofs_kp=lambda v, idx: calls.append(("kp", list(v), list(idx))),
        set_dofs_kv=lambda v, idx: calls.append(("kv", list(v), list(idx))),
        set_dofs_damping=lambda v, idx: calls.append(("damping", list(v), list(idx))),
        set_dofs_frictionloss=lambda v, idx: calls.append(("frictionloss", list(v), list(idx))),
        set_dofs_armature=lambda v, idx: calls.append(("armature", list(v), list(idx))),
        set_dofs_force_range=lambda lo, hi, idx: calls.append(("force_range", list(lo), list(hi), list(idx))),
        control_dofs_position_velocity=lambda pos, vel, idx: calls.append(("servo", list(pos), list(vel), list(idx))),
    )
    assert configure_bio_g2_mimic_constraints(robot) == 1
    assert calls[0] == ("eq", list(BIO_G2_MIMIC_SOL_PARAMS))
    assert BIO_G2_MIMIC_SOL_PARAMS[2:4] == (0.95, 0.98)

    adapter = BioG2GenesisAdapter(robot, ServoParameters(kp_n_m=16000.0, kv_n_s_m=40.0, ki_n_m_s=4000.0))
    assert ("kp", [8000.0, 8000.0], [6, 7]) in calls
    assert ("kv", [20.0, 20.0], [6, 7]) in calls
    adapter.set_force_limit(drive_limit_n(50.0))
    assert ("force_range", [-12.0, -12.0], [12.0, 12.0], [6, 7]) in calls
    adapter.servo(0.015, -0.05)
    assert ("servo", [0.015, -0.015], [-0.05, 0.05], [6, 7]) in calls

    class AsymmetricAdapter(FakeAdapter):
        def __init__(self):
            super().__init__()
            self.qr, self.vr = 0.021, -0.02
            self.ql, self.vl = -0.019, 0.01

        def state(self):
            return self.qr, self.vr, self.ql, self.vl

    asym = AsymmetricAdapter()
    controller = BioGripperG2Controller(asym, ServoParameters(kp_n_m=16000.0, kv_n_s_m=40.0, ki_n_m_s=4000.0))
    assert controller.reference_q_m == pytest.approx(0.020)
    controller.command(71.0, speed_mm_s=100.0, force_percent=50.0)
    output = controller.apply(0.02)
    q_sym = 0.5 * (asym.qr - asym.ql)
    v_sym = 0.5 * (asym.vr - asym.vl)
    expected_force = (
        16000.0 * (controller.servo_reference_q_m - q_sym)
        + 40.0 * (controller.reference_velocity_m_s - v_sym)
        + output.integral_n
    )
    assert output.predicted_force_n == pytest.approx(max(-24.0, min(24.0, expected_force)))


@pytest.mark.parametrize("q", [(0, -0.5, 0.2, -0.3, 0.5, 0.2), (0.4, -0.8, -0.2, 0.6, 0.9, -0.4)])
def test_gravity_matches_potential_gradient_including_fixed_gripper(q):
    from ufactory.control.dynamics_chain import ArmDynamicsChain
    from ufactory.trajectory import bio_g2_replay as pick_place

    model = ArmDynamicsChain.from_urdf(pick_place.COMBO_MODEL_PATH, pick_place.ARM_JOINT_NAMES, robot_key="xarm6")
    q_arr = np.asarray(q, dtype=np.float64)
    torque, _ = model.gravity_and_potential(q_arr)
    for idx in range(len(pick_place.ARM_JOINT_NAMES)):
        q_plus = q_arr.copy()
        q_plus[idx] += 1e-6
        q_minus = q_arr.copy()
        q_minus[idx] -= 1e-6
        _, plus = model.gravity_and_potential(q_plus)
        _, minus = model.gravity_and_potential(q_minus)
        assert torque[idx] == pytest.approx((plus - minus) / 2e-6, abs=1e-7)
    assert abs(torque[1]) > 1
    assert model.total_urdf_mass_kg() == pytest.approx(13.249411)
    assert model.link_inertias[-1].mass > 0.7


def test_gravity_sign_for_analytic_pendulum(tmp_path):
    from ufactory.control.dynamics_chain import ArmDynamicsChain

    path = tmp_path / "pendulum.urdf"
    path.write_text(
        """<robot name="test"><link name="base"/><link name="bob"><inertial>
        <origin xyz="1 0 0"/><mass value="2"/></inertial></link>
        <joint name="hinge" type="revolute"><parent link="base"/><child link="bob"/>
        <axis xyz="0 1 0"/></joint></robot>"""
    )
    model = ArmDynamicsChain.from_urdf(path, ("hinge",), robot_key="pendulum")
    torque = model.gravity(np.array([0.3]))
    assert torque[0] == pytest.approx(-2 * 9.81 * np.cos(0.3))


@pytest.mark.parametrize("offset_mm", [0, 1.445, -2.0, 35.0])
@pytest.mark.parametrize("down", [False, True])
def test_signed_gaps_use_collision_planes_and_world_poses(offset_mm, down):
    pytest.importorskip("trimesh")
    from ufactory.simulation import bio_g2_microplate as microplate
    from ufactory.simulation.bio_g2_adapter import axis_rotation, collision_gripping_planes, signed_plate_gaps_mm
    from ufactory.trajectory import bio_g2_replay as pick_place

    planes = collision_gripping_planes(pick_place.COMBO_MODEL_PATH)
    rotation = axis_rotation([1, 0, 0], np.pi if down else 0)
    quat = [0.0, 1.0, 0.0, 0.0] if down else [1.0, 0.0, 0.0, 0.0]
    translation = np.array([0.38, -0.12, 0.44])
    q = (150 - 71) / 2000
    poses = [(rotation @ np.array([0.059, sign * q, 0.027]) + translation, quat) for sign in (-1, 1)]
    plate_pos = rotation @ np.array([0.128, offset_mm / 1000, 0.050]) + translation
    gaps = signed_plate_gaps_mm(planes, poses, plate_pos, quat, np.asarray(microplate.plate_size_m()))
    expected = (150 - 85.48) / 2 + np.array([offset_mm, -offset_mm])
    np.testing.assert_allclose(gaps, expected, atol=1e-5)


def test_plate_yaw_changes_projected_width_and_detects_penetration():
    from ufactory.simulation import bio_g2_microplate as microplate
    from ufactory.simulation.bio_g2_adapter import signed_plate_gaps_mm

    planes = [
        (np.array([0.0, -0.05, 0.0]), np.array([0.0, 1.0, 0.0])),
        (np.array([0.0, 0.05, 0.0]), np.array([0.0, -1.0, 0.0])),
    ]
    angle = 0.2
    size = np.asarray(microplate.plate_size_m())
    quat = [np.cos(angle / 2), 0.0, 0.0, np.sin(angle / 2)]
    poses = [(np.zeros(3), [1.0, 0.0, 0.0, 0.0])] * 2
    gaps = signed_plate_gaps_mm(planes, poses, np.zeros(3), quat, size)
    expected = (100 - (size[0] * np.sin(angle) + size[1] * np.cos(angle)) * 1000) / 2
    np.testing.assert_allclose(gaps, expected, atol=1e-12)
    assert gaps.max() < 0


@pytest.fixture(scope="module")
def plate():
    from ufactory.simulation import bio_g2_microplate as microplate

    return microplate.build_microplate()


def test_plate_dimensions_mass_inertia_and_convex_grip_faces(plate):
    trimesh = pytest.importorskip("trimesh")
    from ufactory.simulation import bio_g2_microplate as microplate

    size = np.array([0.12776, 0.08548, 0.01435])
    for filename in ("sbs_96_well.glb", "sbs_96_well_convex.stl"):
        mesh = trimesh.load(microplate.ASSET_DIR / filename, force="mesh")
        np.testing.assert_allclose(mesh.extents, size, atol=2e-8)
        np.testing.assert_allclose(mesh.bounds.mean(axis=0), 0.0, atol=1e-8)
    collision = trimesh.load(microplate.ASSET_DIR / "sbs_96_well_convex.stl", force="mesh")
    assert collision.is_convex and collision.is_watertight
    assert np.count_nonzero(np.abs(collision.face_normals[:, 1]) > 0.99) == 4
    root = ET.parse(microplate.PLATE_URDF).getroot()
    assert float(root.find("link/inertial/mass").get("value")) == 0.1
    inertia = root.find("link/inertial/inertia")
    expected = (
        0.1 / 12 * np.array([size[1] ** 2 + size[2] ** 2, size[0] ** 2 + size[2] ** 2, size[0] ** 2 + size[1] ** 2])
    )
    np.testing.assert_allclose([float(inertia.get(key)) for key in ("ixx", "iyy", "izz")], expected)
    assert plate["assumptions"]["skirt_wall_m"] == 0.00127


def test_visual_has_96_open_wells_on_9mm_pitch(plate):
    import json

    trimesh = pytest.importorskip("trimesh")
    from ufactory.simulation import bio_g2_microplate as microplate

    mesh = trimesh.load(microplate.ASSET_DIR / "sbs_96_well.glb", force="mesh")
    triangles = mesh.triangles
    triangles = triangles[np.all(np.abs(triangles[:, :, 2] - 0.01435 / 2) < 1e-8, axis=1), :, :2]

    def covered(point):
        edges = np.roll(triangles, -1, axis=1) - triangles
        delta = np.asarray(point) - triangles
        cross = edges[:, :, 0] * delta[:, :, 1] - edges[:, :, 1] * delta[:, :, 0]
        return np.any(np.all(cross >= -1e-12, axis=1) | np.all(cross <= 1e-12, axis=1))

    for row in range(8):
        for column in range(12):
            center = np.array([-0.0495 + column * 0.009, 0.0315 - row * 0.009])
            assert not covered(center)
            assert covered(center + [0.004, 0])
    assert plate["source"]["license"] == "BSD-3-Clause"
    assert len(plate["source"]["definition_sha256"]) == 64
    assert json.loads((microplate.ASSET_DIR / "SBS_96_well_plate.json").read_text())["number_of_wells"] == 96

"""Lightweight checks for public robot asset consistency."""

from __future__ import annotations

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from ufactory.robots.assembly import accessories, compose_robot_urdf, end_effectors

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_URDF_ROOT = PROJECT_ROOT / "assets" / "urdf"
_G2_PART = _URDF_ROOT / "end_effectors" / "gripper_g2" / "gripper_g2_movable_visual.urdf"
_XARM_URDF_VARIANTS = ("{}_1305.urdf", "{}_1305_visual.glb.urdf")

_REGISTERED_ARMS: dict[str, tuple[int, str, str]] = {
    "xarm5": (5, "xarm5_1305", "xarm5_1305"),
    "xarm6": (6, "xarm6_1305", "xarm6_1305"),
    "xarm7": (7, "xarm7_1305", "xarm7_1305"),
    "lite6": (6, "lite6", "lite6"),
    "uf850": (6, "uf850", "uf850"),
}

_BIO_GRIPPER_G2_LINKS = (
    "bio_gripper_g2_base_link",
    "bio_gripper_g2_left_finger",
    "bio_gripper_g2_right_finger",
)
_BIO_GRIPPER_G2_COLLISION_ORIGINS = {name: (0.0, 0.0, 0.0) for name in _BIO_GRIPPER_G2_LINKS}
_BIO_GRIPPER_G2_PARTS = (
    _URDF_ROOT / "end_effectors" / "bio_gripper_g2" / "bio_gripper_g2.urdf",
    _URDF_ROOT / "end_effectors" / "bio_gripper_g2" / "bio_gripper_g2_movable_visual.urdf",
)

# Arm links built from another arm's parts, as (source arm, source link) in URDF element order. Hardware facts:
# xArm5 is xArm6 with the J4 module replaced by a fixed aluminium key at J4 = 0, and xArm5/6/7 share the production
# base (version A) and the flange link.
_ARM_PART_SOURCES: dict[str, dict[str, tuple[tuple[str, str], ...]]] = {
    "xarm5": {
        "link_base": (("xarm6", "link_base"),),
        "link1": (("xarm6", "link1"),),
        "link2": (("xarm6", "link2"),),
        "link3": (("xarm6", "link3"), ("xarm6", "link4")),
        "link4": (("xarm6", "link5"),),
        "link5": (("xarm6", "link6"),),
    },
    "xarm7": {
        "link_base": (("xarm6", "link_base"),),
        "link7": (("xarm6", "link6"),),
    },
}

_EXPECTED_ARM_COLLISION_COUNTS: dict[str, dict[str, int]] = {
    "xarm6": {"link_base": 2, "link1": 2, "link2": 5, "link3": 5, "link4": 5, "link5": 2, "link6": 1},
    "xarm7": {"link1": 2, "link2": 5, "link3": 4, "link4": 4, "link5": 5, "link6": 2},
    "lite6": {"link_base": 3, "link1": 2, "link2": 4, "link3": 2, "link4": 4, "link5": 1, "link6": 3},
    "uf850": {"link_base": 3, "link1": 4, "link2": 7, "link3": 5, "link4": 5, "link5": 2, "link6": 1},
}

_LITE6_FINGER_BOXES = {
    "uflite_finger1": (
        ("0 0.00775 0.002", "0.02 0.0155 0.0095"),
        ("0 0.013375 0.016875", "0.02 0.00425 0.01975"),
    ),
    "uflite_finger2": (
        ("0 -0.00775 0.002", "0.02 0.0155 0.0095"),
        ("0 -0.013375 0.016875", "0.02 0.00425 0.01975"),
    ),
}


def _assembly_urdfs(
    end_effector: str | None = None,
    *,
    robot: str | None = None,
    modes: tuple[str, ...] | None = None,
) -> list[Path]:
    out: list[Path] = []
    for name, ee in end_effectors().items():
        if end_effector is not None and name != end_effector:
            continue
        for key in ee.robots:
            if robot is not None and key != robot:
                continue
            for visual in ("glb", "stl"):
                if modes is None or visual in modes:
                    out.append(Path(compose_robot_urdf(key, name, visual=visual)))
    assert out, (end_effector, robot, modes)
    return out


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _public_files() -> set[Path]:
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=PROJECT_ROOT).split(b"\0")[:-1]
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=PROJECT_ROOT
    ).split(b"\0")[:-1]
    return {PROJECT_ROOT / p.decode() for p in (*tracked, *untracked) if (PROJECT_ROOT / p.decode()).exists()}


def _g2_models() -> list[tuple[Path, ET.Element]]:
    parts = [
        (path, root)
        for path in sorted(_URDF_ROOT.rglob("*.urdf"))
        if (root := ET.parse(path).getroot()).find("./joint[@name='drive_joint']") is not None
    ]
    assert [path.name for path, _ in parts] == ["gripper_g2_movable_visual.urdf"]
    composed = [(path, ET.parse(path).getroot()) for path in _assembly_urdfs("gripper_g2")]
    assert len(composed) == 8
    return parts + composed


def _registered_arm_urdfs(robot_dir: str) -> list[Path]:
    _, mesh_prefix, key = _REGISTERED_ARMS[robot_dir]
    urdf_dir = _URDF_ROOT / "robots" / robot_dir
    tracked = [urdf_dir / f"{mesh_prefix}.urdf", urdf_dir / f"{mesh_prefix}_visual.glb.urdf"]
    assert sorted(p.name for p in urdf_dir.glob("*.urdf")) == sorted(p.name for p in tracked), robot_dir
    return tracked + _assembly_urdfs(robot=key)


def _bio_gripper_g2_collision_origin_urdfs() -> list[Path]:
    return [*_BIO_GRIPPER_G2_PARTS, *_assembly_urdfs("bio_gripper_g2")]


def _bio_gripper_g2_movable_collision_alignment_urdfs() -> list[Path]:
    return [_BIO_GRIPPER_G2_PARTS[1], *_assembly_urdfs("bio_gripper_g2", modes=("glb",))]


def _arm_link_names(dof: int) -> set[str]:
    return {"link_base", *(f"link{i}" for i in range(1, dof + 1))}


def _xyz_tuple(value: str | None) -> tuple[float, float, float]:
    parts = tuple(float(part) for part in (value or "0 0 0").split())
    if len(parts) != 3:
        raise ValueError(f"expected xyz/rpy triplet, got {value!r}")
    return parts


def _rounded_xyz(value: str | None) -> tuple[float, float, float]:
    return tuple(round(part, 6) for part in _xyz_tuple(value))


def _mesh_vertices(mesh_path: Path, trimesh_module) -> np.ndarray:
    """Load mesh vertices, including Draco-compressed GLB visuals."""
    if mesh_path.suffix.lower() == ".glb":
        try:
            import DracoPy
            from pygltflib import GLTF2
        except ImportError:
            DracoPy = None  # type: ignore[assignment]
            GLTF2 = None  # type: ignore[assignment]
        if GLTF2 is not None and DracoPy is not None:
            glb = GLTF2().load(str(mesh_path))
            if glb.extensionsUsed and "KHR_draco_mesh_compression" in glb.extensionsUsed:
                blob = glb.binary_blob() or b""
                chunks: list[np.ndarray] = []
                for mesh in glb.meshes or []:
                    for prim in mesh.primitives or []:
                        draco = (prim.extensions or {}).get("KHR_draco_mesh_compression")
                        if not draco:
                            continue
                        view = glb.bufferViews[draco["bufferView"]]
                        offset = view.byteOffset or 0
                        decoded = DracoPy.decode(blob[offset : offset + view.byteLength])
                        chunks.append(np.asarray(decoded.points, dtype=np.float64))
                if chunks:
                    return np.vstack(chunks)

    scene = trimesh_module.load(mesh_path, force="scene", process=False)
    vertices: list[np.ndarray] = []
    for node_name in scene.graph.nodes_geometry:
        transform, geometry_name = scene.graph.get(node_name)
        geometry = scene.geometry[geometry_name]
        vertices.append(np.asarray(geometry.vertices, dtype=np.float64) @ transform[:3, :3].T + transform[:3, 3])
    if vertices:
        return np.vstack(vertices)
    return np.asarray(trimesh_module.load(mesh_path, process=False).vertices, dtype=np.float64)


def _collision_mesh_filenames(urdf: Path) -> list[str]:
    root = ET.parse(urdf).getroot()
    return [
        mesh.get("filename") or ""
        for collision in root.findall(".//collision")
        if (mesh := collision.find(".//mesh")) is not None and mesh.get("filename")
    ]


def _collision_meshes_by_link(urdf: Path) -> dict[str, list[str]]:
    root = ET.parse(urdf).getroot()
    out: dict[str, list[str]] = {}
    for link in root.findall("link"):
        link_name = link.get("name") or ""
        for collision in link.findall("collision"):
            mesh = collision.find(".//mesh")
            if mesh is not None and mesh.get("filename"):
                out.setdefault(link_name, []).append(mesh.get("filename") or "")
    return out


def _collision_links(urdf: Path) -> set[str]:
    root = ET.parse(urdf).getroot()
    return {
        link.get("name") or ""
        for link in root.findall("link")
        if link.get("name") and link.find("collision") is not None
    }


def _collision_boxes_by_link(urdf: Path) -> dict[str, tuple[tuple[str, str], ...]]:
    root = ET.parse(urdf).getroot()
    out: dict[str, tuple[tuple[str, str], ...]] = {}
    for link in root.findall("link"):
        link_name = link.get("name") or ""
        boxes = [
            ((origin.get("xyz") if (origin := col.find("origin")) is not None else "0 0 0"), box.get("size") or "")
            for col in link.findall("collision")
            if (box := col.find("./geometry/box")) is not None
        ]
        if boxes:
            out[link_name] = tuple(boxes)
    return out


def _collision_origin_pose_by_link(
    urdf: Path,
) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    root = ET.parse(urdf).getroot()
    return {
        link_name: (
            _rounded_xyz(origin.get("xyz") if (origin := link.find("./collision/origin")) is not None else None),
            _rounded_xyz(origin.get("rpy") if origin is not None else None),
        )
        for link in root.findall("link")
        if (link_name := link.get("name") or "") in _BIO_GRIPPER_G2_LINKS
    }


def _resolved_collision_meshes_by_link(urdf: Path) -> dict[str, tuple[Path, ...]]:
    return {
        link: tuple((urdf.parent / fn).resolve() for fn in fns) for link, fns in _collision_meshes_by_link(urdf).items()
    }


def _non_fixed_joint_children(urdf: Path) -> set[str]:
    root = ET.parse(urdf).getroot()
    return {
        child.get("link") or ""
        for joint in root.findall("joint")
        if joint.get("type") != "fixed" and (child := joint.find("child")) is not None and child.get("link")
    }


def _non_fixed_joint_names(urdf: Path) -> set[str]:
    root = ET.parse(urdf).getroot()
    return {joint.get("name") or "" for joint in root.findall("joint") if joint.get("type") != "fixed"}


def _part_sources(robot_dir: str, link_name: str) -> tuple[tuple[str, str], ...]:
    return _ARM_PART_SOURCES.get(robot_dir, {}).get(link_name, ((robot_dir, link_name),))


def _rpy_matrix(rpy: tuple[float, float, float]) -> np.ndarray:
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _origin_matrix(elem: ET.Element) -> np.ndarray:
    origin = elem.find("origin")
    out = np.eye(4)
    out[:3, :3] = _rpy_matrix(_xyz_tuple(origin.get("rpy") if origin is not None else None))
    out[:3, 3] = _xyz_tuple(origin.get("xyz") if origin is not None else None)
    return out


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    out = np.eye(4)
    out[:3, :3] = np.eye(3) + np.sin(angle) * k + (1.0 - np.cos(angle)) * (k @ k)
    return out


def _link_poses(urdf: Path, q: dict[str, float]) -> dict[str, np.ndarray]:
    root = ET.parse(urdf).getroot()
    joints = {joint.find("child").get("link"): joint for joint in root.findall("joint")}
    poses: dict[str, np.ndarray] = {}

    def pose(link: str) -> np.ndarray:
        if link not in poses:
            joint = joints.get(link)
            if joint is None:
                poses[link] = np.eye(4)
            else:
                out = pose(joint.find("parent").get("link")) @ _origin_matrix(joint)
                if joint.get("type") != "fixed":
                    axis = np.asarray(_xyz_tuple(joint.find("axis").get("xyz")))
                    out = out @ _axis_angle_matrix(axis / np.linalg.norm(axis), q.get(joint.get("name") or "", 0.0))
                poses[link] = out
        return poses[link]

    for link in root.findall("link"):
        pose(link.get("name") or "")
    return poses


def _placed_meshes(urdf: Path, link_name: str, tag: str) -> list[tuple[np.ndarray, Path]]:
    link = ET.parse(urdf).getroot().find(f"link[@name='{link_name}']")
    assert link is not None, (urdf, link_name)
    out = []
    for elem in link.findall(tag):
        mesh = elem.find("geometry/mesh")
        assert mesh is not None, (urdf, link_name, tag)
        out.append((_origin_matrix(elem), (urdf.parent / (mesh.get("filename") or "")).resolve()))
    return out


def test_public_urdf_mesh_references_exist() -> None:
    urdfs = sorted(p for p in _public_files() if p.suffix == ".urdf" or p.name.endswith(".glb.urdf"))
    urdfs += _assembly_urdfs()
    urdfs += [
        Path(compose_robot_urdf(robot, ee, accessory=accessory, visual=visual))
        for robot in ("xarm6_1305", "uf850")
        for ee in (None, "gripper_g2", "vacuum_gripper", "robotiq_2f_85", "robotiq_2f_140")
        for accessory in accessories()
        for visual in ("glb", "stl")
    ]
    urdfs += [_URDF_ROOT / "mounts" / "robotiq_mounting" / "robotiq_mounting.urdf"]
    urdfs += [
        _URDF_ROOT / f"mounts/{plate}/{plate}.urdf"
        for plate in ("xarm_mounting_plate", "uf850_mounting_plate", "lite6_mounting_plate")
    ]
    urdfs += [
        Path(compose_robot_urdf(robot, None, mounting_plate=True, visual=visual))
        for robot in ("xarm5_1305", "xarm6_1305", "xarm7_1305", "uf850", "lite6")
        for visual in ("glb", "stl")
    ]
    missing: list[str] = []
    for urdf in urdfs:
        for mesh in ET.parse(urdf).getroot().findall(".//mesh"):
            filename = mesh.get("filename")
            if not filename or filename.startswith("package://"):
                continue
            if not (urdf.parent / filename).resolve().exists():
                missing.append(f"{_rel(urdf)} -> {filename}")
    assert missing == []


def test_standard_g2_urdfs_share_joint_limits_and_mimic_linkage() -> None:
    from ufactory.grippers.g2 import (
        G2_JOINT_NAMES,
        G2_LINKAGE_GEOMETRY,
        GRIPPER_G2_JOINT_VELOCITY_RAD_S,
        GRIPPER_G2_SIM_CLOSE_DRIVE,
        GRIPPER_G2_SIM_OPEN_DRIVE,
    )

    for path, root in _g2_models():
        for name in G2_JOINT_NAMES:
            joint = root.find(f"./joint[@name='{name}']")
            assert joint is not None, (path, name)
            limit = joint.find("limit")
            assert limit is not None, (path, name)
            assert float(limit.attrib["lower"]) == GRIPPER_G2_SIM_OPEN_DRIVE, path
            assert float(limit.attrib["upper"]) == GRIPPER_G2_SIM_CLOSE_DRIVE, path
            assert float(limit.attrib["velocity"]) == GRIPPER_G2_JOINT_VELOCITY_RAD_S, path
            if name != "drive_joint":
                mimic = joint.find("mimic")
                assert mimic is not None, (path, name)
                assert mimic.get("joint") == "drive_joint", (path, name)
                assert float(mimic.get("multiplier", "1")) == 1, (path, name)
                assert float(mimic.get("offset", "0")) == 0, (path, name)
    assert (
        GRIPPER_G2_JOINT_VELOCITY_RAD_S * G2_LINKAGE_GEOMETRY.gap_jacobian_m_per_rad(GRIPPER_G2_SIM_OPEN_DRIVE) >= 0.225
    )


def test_standard_g2_urdf_joint_origins_and_mesh_alignment() -> None:
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("DracoPy")
    pytest.importorskip("pygltflib")
    from ufactory.grippers.g2 import gripper_g2_gap_m_to_sim_drive

    expected_joint_origins = {
        "drive_joint": (0.0, 0.035, 0.0606),
        "left_finger_joint": (0.0, 0.035465, 0.042039),
        "left_inner_knuckle_joint": (0.0, 0.02, 0.075602),
        "right_outer_knuckle_joint": (0.0, -0.035, 0.0606),
        "right_finger_joint": (0.0, -0.035465, 0.042039),
        "right_inner_knuckle_joint": (0.0, -0.02, 0.075602),
        "joint_tcp": (0.0, 0.0, 0.1735),
    }
    g2_links = {
        "xarm_gripper_base_link",
        "left_outer_knuckle",
        "left_finger",
        "left_inner_knuckle",
        "right_outer_knuckle",
        "right_finger",
        "right_inner_knuckle",
    }
    for path, root in _g2_models():
        for jname, expected_xyz in expected_joint_origins.items():
            joint = root.find(f"./joint[@name='{jname}']")
            assert joint is not None, (path, jname)
            origin = joint.find("origin")
            assert origin is not None, (path, jname)
            assert _rounded_xyz(origin.get("xyz")) == expected_xyz, (path, jname)
            assert _rounded_xyz(origin.get("rpy")) == (0.0, 0.0, 0.0), (path, jname)
        for link in root.findall("link"):
            if (lname := link.get("name") or "") not in g2_links:
                continue
            for tag in ("visual", "collision"):
                for node in link.findall(tag):
                    if (orig := node.find("origin")) is not None:
                        assert _rounded_xyz(orig.get("xyz")) == (0.0, 0.0, 0.0), (path, lname, tag)
                        assert _rounded_xyz(orig.get("rpy")) == (0.0, 0.0, 0.0), (path, lname, tag)

    pkg = _URDF_ROOT / "end_effectors" / "gripper_g2" / "meshes"
    base_stl = _mesh_vertices(pkg / "visual" / "base_link.stl", trimesh)
    base_glb = _mesh_vertices(pkg / "visual" / "visual_glb" / "base.glb", trimesh)
    lf_glb = _mesh_vertices(pkg / "visual" / "visual_glb" / "left_finger.glb", trimesh)
    rf_glb = _mesh_vertices(pkg / "visual" / "visual_glb" / "right_finger.glb", trimesh)
    assert base_stl[:, 2].min() * 1000.0 == pytest.approx(-5.0, abs=0.01)
    assert base_stl[:, 2].max() * 1000.0 == pytest.approx(104.5, abs=0.01)
    assert base_glb[:, 2].min() * 1000.0 == pytest.approx(-5.0, abs=0.01)
    assert base_glb[:, 2].max() * 1000.0 == pytest.approx(104.5, abs=0.01)
    for gap_mm, expected_axial_mm in (
        (0.0, 175.86527),
        (18.0, 176.60609),
        (29.1558585, 176.32219),
        (84.0, 165.60379),
    ):
        q = gripper_g2_gap_m_to_sim_drive(gap_mm / 1000.0)
        c, s = float(np.cos(q)), float(np.sin(q))
        y_fj = 0.035465 * c - 0.042039 * s
        z_fj = 0.035465 * s + 0.042039 * c
        wl = lf_glb + np.array([0.0, 0.035 + y_fj, 0.0606 + z_fj])
        wr = rf_glb + np.array([0.0, -0.035 - y_fj, 0.0606 + z_fj])
        assert float((wl[:, 1].min() - wr[:, 1].max()) * 1000.0) == pytest.approx(gap_mm, abs=0.01)
        assert float(max(wl[:, 2].max(), wr[:, 2].max()) * 1000.0) == pytest.approx(expected_axial_mm, abs=0.01)


def test_gripper_g2_base_collides_as_ten_convex_hulls() -> None:
    trimesh = pytest.importorskip("trimesh")
    names = _collision_meshes_by_link(_G2_PART)["xarm_gripper_base_link"]
    assert [Path(name).name for name in names] == [f"base_link_col_{i:02d}.stl" for i in range(10)]
    hulls = [trimesh.load((_G2_PART.parent / name).resolve(), force="mesh") for name in names]
    for name, mesh in zip(names, hulls, strict=True):
        assert mesh.is_watertight and 1.0 - mesh.volume / mesh.convex_hull.volume <= 1e-5, name
    assert sum(mesh.volume for mesh in hulls) * 1e6 == pytest.approx(353.2, abs=0.1)
    visual = _mesh_vertices(
        _URDF_ROOT / "end_effectors" / "gripper_g2" / "meshes" / "visual" / "base_link.stl", trimesh
    )
    np.testing.assert_allclose(np.min([m.bounds[0] for m in hulls], axis=0), visual.min(axis=0), atol=1e-5)
    np.testing.assert_allclose(np.max([m.bounds[1] for m in hulls], axis=0), visual.max(axis=0), atol=1e-5)


def test_intermediate_assets_and_dev_scripts_are_not_public_files() -> None:
    forbidden_markers = (
        "visual_glb_raw",
        "visual_glb_src",
        "relocalize_metrics.json",
        "scripts/relocalize_",
        "scripts/diagnose_",
        "scripts/vendor_robot_assets.py",
        "bio_gripper_g2/meshes/visual/link",
        "bio_gripper_g2_visual_link",
        "bio_gripper_g2_visual.glb",
        "gripper_g2_static.glb",
        "gripper_g2_static_link",
        "lite6_gripper_static_link6.glb",
    )
    forbidden_script_shapes = (("scripts/generate_", "_combo_urdf.py"), ("scripts/verify_", "_assets.py"))
    public = [str(p.relative_to(PROJECT_ROOT)) for p in _public_files()]
    leaked = [
        p
        for p in public
        if any(marker in p for marker in forbidden_markers)
        or any(p.startswith(prefix) and p.endswith(suffix) for prefix, suffix in forbidden_script_shapes)
    ]
    assert leaked == []


def test_registered_arm_collision_meshes_use_visual_stl() -> None:
    bad: list[str] = []
    for robot_dir, (dof, _mesh_prefix, _key) in _REGISTERED_ARMS.items():
        arm_links = _arm_link_names(dof)
        for urdf in _registered_arm_urdfs(robot_dir):
            basename = _rel(urdf)
            root = ET.parse(urdf).getroot()
            seen_arm_links: set[str] = set()
            all_col_basenames: list[str] = []
            for link in root.findall("link"):
                link_name = link.get("name") or ""
                arm_filenames: list[str] = []
                for collision in link.findall("collision"):
                    mesh = collision.find(".//mesh")
                    if mesh is None:
                        continue
                    filename = mesh.get("filename") or ""
                    all_col_basenames.append(Path(filename).name)
                    if filename.endswith(".obj"):
                        bad.append(f"{basename}: collision still uses OBJ {filename}")
                    elif "/collision/" in filename and not filename.endswith(".stl"):
                        bad.append(f"{basename}: collision mesh not STL {filename}")
                    if link_name in arm_links:
                        arm_filenames.append(str((urdf.parent / filename).resolve()))
                if link_name not in arm_links:
                    continue
                if arm_filenames:
                    seen_arm_links.add(link_name)
                expected = [
                    str(
                        _URDF_ROOT
                        / "robots"
                        / src_dir
                        / f"meshes/{_REGISTERED_ARMS[src_dir][1]}/collision/{src_dir}_{src_link}_col_{idx:02d}.stl"
                    )
                    for src_dir, src_link in _part_sources(robot_dir, link_name)
                    for idx in range(_EXPECTED_ARM_COLLISION_COUNTS[src_dir][src_link])
                ]
                if arm_filenames != expected:
                    bad.append(f"{basename}: {link_name} collision should be {expected}, got {arm_filenames}")
            duplicates = sorted({name for name in all_col_basenames if all_col_basenames.count(name) > 1})
            if duplicates:
                bad.append(f"{basename}: duplicate collision mesh basename(s) {duplicates}")
            missing_arm = sorted(arm_links - seen_arm_links)
            if missing_arm:
                bad.append(f"{basename}: missing arm collision links {missing_arm}")
    assert bad == []


@pytest.mark.parametrize("variant", _XARM_URDF_VARIANTS)
def test_xarm5_is_xarm6_with_j4_locked(variant: str) -> None:
    """xArm5 link frames and placed meshes equal xArm6's at J4 = 0 (xArm5 J4/J5 are xArm6 J5/J6)."""
    xarm5 = _URDF_ROOT / "robots" / "xarm5" / variant.format("xarm5")
    xarm6 = _URDF_ROOT / "robots" / "xarm6" / variant.format("xarm6")
    frames = {link: _part_sources("xarm5", link)[0][1] for link in _arm_link_names(5)}
    for q in np.random.default_rng(0).uniform(-np.pi, np.pi, size=(8, 5)):
        poses5 = _link_poses(xarm5, {f"joint{i}": float(v) for i, v in zip((1, 2, 3, 4, 5), q, strict=True)})
        poses6 = _link_poses(xarm6, {f"joint{i}": float(v) for i, v in zip((1, 2, 3, 5, 6), q, strict=True)})
        for link, frame in frames.items():
            np.testing.assert_allclose(poses5[link], poses6[frame], atol=1e-9, err_msg=link)
            for tag in ("visual", "collision"):
                got = [(poses5[link] @ origin, path) for origin, path in _placed_meshes(xarm5, link, tag)]
                want = [
                    (poses6[src] @ origin, path)
                    for _, src in _part_sources("xarm5", link)
                    for origin, path in _placed_meshes(xarm6, src, tag)
                ]
                assert [path for _, path in got] == [path for _, path in want], (link, tag)
                for (a, _), (b, _) in zip(got, want, strict=True):
                    np.testing.assert_allclose(a, b, atol=1e-9, err_msg=f"{link} {tag}")


@pytest.mark.parametrize("variant", _XARM_URDF_VARIANTS)
def test_shared_arm_links_reuse_the_source_link_meshes(variant: str) -> None:
    """A shared link with a single source carries exactly the source link's visuals and collisions."""
    for robot_dir, links in _ARM_PART_SOURCES.items():
        urdf = _URDF_ROOT / "robots" / robot_dir / variant.format(robot_dir)
        for link, sources in links.items():
            if len(sources) != 1:
                continue
            ((src_dir, src_link),) = sources
            source = _URDF_ROOT / "robots" / src_dir / variant.format(src_dir)
            for tag in ("visual", "collision"):
                got, want = _placed_meshes(urdf, link, tag), _placed_meshes(source, src_link, tag)
                assert [path for _, path in got] == [path for _, path in want], (robot_dir, link, tag)
                for (a, _), (b, _) in zip(got, want, strict=True):
                    np.testing.assert_array_equal(a, b, err_msg=f"{robot_dir} {link} {tag}")


def test_all_robot_stl_and_glb_urdfs_share_valid_inertials() -> None:
    """Every arm's STL/GLB URDFs match exactly, xArm bases match, and tensors satisfy SPD + triangle inequality."""
    expected_moving_mass = {"xarm5": 8.5270, "xarm6": 9.6710, "xarm7": 11.7844}
    xarm_bases: list[str] = []

    for robot_dir, (dof, prefix, _key) in _REGISTERED_ARMS.items():
        stl_root = ET.parse(_URDF_ROOT / "robots" / robot_dir / f"{prefix}.urdf").getroot()
        glb_root = ET.parse(_URDF_ROOT / "robots" / robot_dir / f"{prefix}_visual.glb.urdf").getroot()
        moving_mass = 0.0
        for link_name in ("link_base", *(f"link{i}" for i in range(1, dof + 1))):
            stl_in = stl_root.find(f"./link[@name='{link_name}']/inertial")
            glb_in = glb_root.find(f"./link[@name='{link_name}']/inertial")
            assert stl_in is not None and glb_in is not None, (robot_dir, link_name)
            mass = float(stl_in.find("mass").attrib["value"])
            assert mass > 0.0, (robot_dir, link_name)
            assert float(glb_in.find("mass").attrib["value"]) == pytest.approx(mass, rel=0.0, abs=1e-12)
            assert _xyz_tuple(glb_in.find("origin").attrib["xyz"]) == pytest.approx(
                _xyz_tuple(stl_in.find("origin").attrib["xyz"]), rel=0.0, abs=1e-12
            )
            assert _xyz_tuple(glb_in.find("origin").attrib.get("rpy")) == pytest.approx(
                _xyz_tuple(stl_in.find("origin").attrib.get("rpy")), rel=0.0, abs=1e-12
            )
            stl_i = {k: float(v) for k, v in stl_in.find("inertia").attrib.items()}
            glb_i = {k: float(v) for k, v in glb_in.find("inertia").attrib.items()}
            for comp in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                assert glb_i[comp] == pytest.approx(stl_i[comp], rel=0.0, abs=1e-12), (robot_dir, link_name, comp)
            tensor = np.array(
                [
                    [stl_i["ixx"], stl_i["ixy"], stl_i["ixz"]],
                    [stl_i["ixy"], stl_i["iyy"], stl_i["iyz"]],
                    [stl_i["ixz"], stl_i["iyz"], stl_i["izz"]],
                ],
                dtype=np.float64,
            )
            eig = np.linalg.eigvalsh(tensor)
            assert eig.min() > 0.0 and eig[0] + eig[1] > eig[2], (robot_dir, link_name, eig)
            if link_name == "link_base" and robot_dir in expected_moving_mass:
                xarm_bases.append(ET.tostring(stl_in, encoding="unicode").strip())
            if link_name != "link_base":
                moving_mass += mass
        if robot_dir in expected_moving_mass:
            assert moving_mass == pytest.approx(expected_moving_mass[robot_dir], rel=0.0, abs=1e-12), robot_dir
    assert len(set(xarm_bases)) == 1


def test_bio_gripper_g2_collision_mesh_basenames_are_unique_in_combos() -> None:
    bad: list[str] = []
    for urdf in _assembly_urdfs("bio_gripper_g2"):
        names = [Path(filename).name for filename in _collision_mesh_filenames(urdf)]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            bad.append(f"{_rel(urdf)}: duplicate collision mesh basename(s) {duplicates}")
    assert bad == []


def test_bio_gripper_g2_collision_origins_align_stl_to_glb_reference() -> None:
    bad: list[str] = []
    for urdf in _bio_gripper_g2_collision_origin_urdfs():
        actual = _collision_origin_pose_by_link(urdf)
        for link_name, expected_xyz in _BIO_GRIPPER_G2_COLLISION_ORIGINS.items():
            pose = actual.get(link_name)
            if pose is None:
                bad.append(f"{_rel(urdf)}: missing collision origin for {link_name}")
            elif pose != (expected_xyz, (0.0, 0.0, 0.0)):
                bad.append(
                    f"{_rel(urdf)}: {link_name} collision origin should be {(expected_xyz, (0, 0, 0))}, got {pose}"
                )
    assert bad == []


def test_bio_gripper_g2_movable_collision_bbox_centers_match_visual_glb() -> None:
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("DracoPy")
    pytest.importorskip("pygltflib")
    bad: list[str] = []
    for urdf in _bio_gripper_g2_movable_collision_alignment_urdfs():
        root = ET.parse(urdf).getroot()
        masses = []
        for link in root.findall("link"):
            if (link_name := link.get("name") or "") not in _BIO_GRIPPER_G2_LINKS:
                continue
            if (mass_node := link.find("inertial/mass")) is not None:
                masses.append(float(mass_node.get("value")))
            visual_mesh = link.find("./visual/geometry/mesh")
            visual_origin = link.find("./visual/origin")
            collisions = link.findall("collision")
            if visual_mesh is None or not collisions:
                bad.append(f"{_rel(urdf)}: {link_name} missing visual/collision mesh")
                continue
            visual_vertices = _mesh_vertices((urdf.parent / (visual_mesh.get("filename") or "")).resolve(), trimesh)
            visual_vertices += np.asarray(_xyz_tuple(visual_origin.get("xyz") if visual_origin is not None else None))
            collision_chunks = [
                _mesh_vertices((urdf.parent / (c_mesh.get("filename") or "")).resolve(), trimesh)
                + np.asarray(_xyz_tuple(c_origin.get("xyz") if (c_origin := coll.find("origin")) is not None else None))
                for coll in collisions
                if (c_mesh := coll.find("./geometry/mesh")) is not None
            ]
            collision_vertices = np.vstack(collision_chunks)
            if link_name in ("bio_gripper_g2_left_finger", "bio_gripper_g2_right_finger"):
                vis_tip = visual_vertices[visual_vertices[:, 0] > 0.031]
                col_tip = collision_vertices[collision_vertices[:, 0] > 0.031]
                vis_inner_y = float(vis_tip[:, 1].max() if "left" in link_name else vis_tip[:, 1].min())
                col_inner_y = float(col_tip[:, 1].max() if "left" in link_name else col_tip[:, 1].min())
                if abs(vis_inner_y - col_inner_y) * 1000.0 > 0.01:
                    bad.append(
                        f"{_rel(urdf)}: {link_name} inner gripping plane mismatch vis={vis_inner_y:.6f} col={col_inner_y:.6f}"
                    )
        if abs(sum(masses) - 0.79) > 1e-6:
            bad.append(f"{_rel(urdf)}: Bio Gripper G2 total mass {sum(masses)} != 0.79 kg")
    assert bad == []


@pytest.mark.parametrize(
    ("label", "visual_dir", "budget", "expected_names", "recursive"),
    [
        (
            "bio_gripper_g2",
            "assets/urdf/end_effectors/bio_gripper_g2/meshes/visual",
            1_000_000,
            {"bio_gripper_g2_base.glb", "bio_gripper_g2_left_finger.glb", "bio_gripper_g2_right_finger.glb"},
            True,
        ),
        (
            "gripper_g2",
            "assets/urdf/end_effectors/gripper_g2/meshes/visual",
            1_000_000,
            {
                "base.glb",
                "left_finger.glb",
                "left_inner_knuckle.glb",
                "left_outer_knuckle.glb",
                "right_finger.glb",
                "right_inner_knuckle.glb",
                "right_outer_knuckle.glb",
            },
            True,
        ),
        ("lite6_gripper", "assets/urdf/end_effectors/lite6_gripper/meshes/visual", 1_000_000, {"shell.glb"}, True),
        (
            "lite6_vacuum_gripper",
            "assets/urdf/end_effectors/lite6_vacuum_gripper/meshes/visual",
            1_000_000,
            {"lite6_vacuum_gripper_visual_link6.glb"},
            True,
        ),
        (
            "vacuum_gripper",
            "assets/urdf/end_effectors/vacuum_gripper/meshes/visual",
            1_000_000,
            {"vacuum_gripper.glb"},
            True,
        ),
        (
            "xarm6",
            "assets/urdf/robots/xarm6/meshes/xarm6_1305/visual_glb",
            1_500_000,
            {"link_base.glb", "link1.glb", "link2.glb", "link3.glb", "link4.glb", "link5.glb", "link6.glb"},
            False,
        ),
        (
            "xarm7",
            "assets/urdf/robots/xarm7/meshes/xarm7_1305/visual_glb",
            1_000_000,
            {"link1.glb", "link2.glb", "link3.glb", "link4.glb", "link5.glb", "link6.glb"},
            False,
        ),
        (
            "uf850",
            "assets/urdf/robots/uf850/meshes/uf850/visual_glb",
            1_000_000,
            {"link_base.glb", "link1.glb", "link2.glb", "link3.glb", "link4.glb", "link5.glb", "link6.glb"},
            False,
        ),
        (
            "lite6",
            "assets/urdf/robots/lite6/meshes/lite6/visual_glb",
            1_000_000,
            {"link_base.glb", "link1.glb", "link2.glb", "link3.glb", "link4.glb", "link5.glb", "link6.glb"},
            False,
        ),
    ],
)
def test_visual_glb_budgets(
    label: str,
    visual_dir: str,
    budget: int,
    expected_names: set[str],
    recursive: bool,
) -> None:
    root = PROJECT_ROOT / visual_dir
    iterator = root.rglob("*.glb") if recursive else root.glob("*.glb")
    glbs = sorted(p for p in iterator if "visual_glb_src" not in p.parts and "visual_glb_raw" not in p.parts)
    assert glbs, f"expected {label} visual GLBs"
    total = sum(p.stat().st_size for p in glbs)
    assert total < budget, f"{label} visual GLBs total {total} bytes; expected < {budget}"
    assert {p.name for p in glbs} == expected_names, label


def test_standalone_movable_accessory_collision_links_are_movable() -> None:
    expected = {
        _URDF_ROOT / "end_effectors" / "gripper_g2" / "gripper_g2_movable_visual.urdf": {
            "left_outer_knuckle",
            "left_finger",
            "left_inner_knuckle",
            "right_outer_knuckle",
            "right_finger",
            "right_inner_knuckle",
        },
        _URDF_ROOT / "end_effectors" / "bio_gripper_g2" / "bio_gripper_g2_movable_visual.urdf": {
            "bio_gripper_g2_left_finger",
            "bio_gripper_g2_right_finger",
        },
        _URDF_ROOT / "end_effectors" / "lite6_gripper" / "lite6_gripper_movable_visual.urdf": {
            "uflite_finger1",
            "uflite_finger2",
        },
    }
    bad: list[str] = []
    for urdf, moving_links in expected.items():
        mesh_by_link = _collision_meshes_by_link(urdf)
        collision_links = _collision_links(urdf)
        movable = _non_fixed_joint_children(urdf)
        for link in sorted(moving_links):
            if link not in collision_links:
                bad.append(f"{_rel(urdf)}: {link} has no collision geometry")
            if urdf.name != "lite6_gripper_movable_visual.urdf" and link not in mesh_by_link:
                bad.append(f"{_rel(urdf)}: {link} has no collision mesh")
            if link not in movable:
                bad.append(f"{_rel(urdf)}: {link} is not child of a movable joint")
    assert bad == []


def test_lite6_vacuum_standalone_collision_is_static_only() -> None:
    urdf = _URDF_ROOT / "end_effectors" / "lite6_vacuum_gripper" / "lite6_vacuum_gripper.urdf"
    assert sorted(_non_fixed_joint_names(urdf)) == []


def test_arm_movable_accessory_collision_links_match_standalone_models() -> None:
    cases = (
        (
            _URDF_ROOT / "end_effectors" / "gripper_g2" / "gripper_g2_movable_visual.urdf",
            {
                "left_outer_knuckle",
                "left_finger",
                "left_inner_knuckle",
                "right_outer_knuckle",
                "right_finger",
                "right_inner_knuckle",
            },
            tuple(_assembly_urdfs("gripper_g2")),
        ),
        (
            _URDF_ROOT / "end_effectors" / "bio_gripper_g2" / "bio_gripper_g2_movable_visual.urdf",
            {"bio_gripper_g2_left_finger", "bio_gripper_g2_right_finger"},
            tuple(_assembly_urdfs("bio_gripper_g2")),
        ),
        (
            _URDF_ROOT / "end_effectors" / "lite6_gripper" / "lite6_gripper_movable_visual.urdf",
            {"uflite_finger1", "uflite_finger2"},
            tuple(_assembly_urdfs("lite6_gripper")),
        ),
    )
    bad: list[str] = []
    for standalone, moving_links, combos in cases:
        if standalone.name == "lite6_gripper_movable_visual.urdf":
            expected_boxes = {link: _collision_boxes_by_link(standalone).get(link, ()) for link in moving_links}
            for combo in combos:
                combo_boxes = _collision_boxes_by_link(combo)
                for link, exp in expected_boxes.items():
                    if combo_boxes.get(link, ()) != exp:
                        bad.append(f"{_rel(combo)}: {link} collision boxes mismatch")
            continue
        expected_meshes = {link: _resolved_collision_meshes_by_link(standalone).get(link, ()) for link in moving_links}
        for combo in combos:
            combo_meshes = _resolved_collision_meshes_by_link(combo)
            for link, exp in expected_meshes.items():
                if combo_meshes.get(link, ()) != exp:
                    bad.append(f"{_rel(combo)}: {link} collision meshes mismatch")
    assert bad == []


def test_lite6_gripper_finger_collision_gap_at_keyframes() -> None:
    trimesh = pytest.importorskip("trimesh")
    mesh_dir = _URDF_ROOT / "end_effectors" / "lite6_gripper" / "meshes" / "collision"
    f1 = _mesh_vertices(mesh_dir / "finger1.stl", trimesh)
    f2 = _mesh_vertices(mesh_dir / "finger2.stl", trimesh)
    urdfs = [
        _URDF_ROOT / "end_effectors" / "lite6_gripper" / "lite6_gripper_movable_visual.urdf",
        *_assembly_urdfs("lite6_gripper", modes=("glb", "stl")),
    ]
    for urdf in urdfs:
        root = ET.parse(urdf).getroot()
        joints = {joint.get("name"): joint for joint in root.findall("joint")}
        o1, a1 = (
            _xyz_tuple(joints["finger_joint1"].find("origin").get("xyz")),
            _xyz_tuple(joints["finger_joint1"].find("axis").get("xyz")),
        )
        o2, a2 = (
            _xyz_tuple(joints["finger_joint2"].find("origin").get("xyz")),
            _xyz_tuple(joints["finger_joint2"].find("axis").get("xyz")),
        )
        boxes = _collision_boxes_by_link(urdf)
        for name, stl in (("uflite_finger1", "finger1.stl"), ("uflite_finger2", "finger2.stl")):
            link = root.find(f".//link[@name='{name}']")
            vis_orig = link.find("./visual/origin")
            assert _xyz_tuple(vis_orig.get("xyz") if vis_orig is not None else None) == (0.0, 0.0, 0.0)
            assert str((urdf.parent / (link.find("./visual/geometry/mesh").get("filename") or "")).resolve()) == str(
                mesh_dir / stl
            )
            assert boxes.get(name) == _LITE6_FINGER_BOXES[name]

        seps = []
        for q_m, expected_gap_mm in ((0.0, 0.0), (0.00445, 8.9), (0.0089, 17.8)):
            w1 = f1 + np.asarray(o1) + np.asarray(a1) * q_m
            w2 = f2 + np.asarray(o2) + np.asarray(a2) * q_m
            c1, c2 = 0.5 * (w1.min(axis=0) + w1.max(axis=0)), 0.5 * (w2.min(axis=0) + w2.max(axis=0))
            seps.append(float(abs(c2[1] - c1[1]) * 1000.0))
            r1 = w1[(w1[:, 2] >= o1[2]) & (w1[:, 2] <= o1[2] + 0.008)]
            r2 = w2[(w2[:, 2] >= o1[2]) & (w2[:, 2] <= o1[2] + 0.008)]
            assert float((r1[:, 1].min() - r2[:, 1].max()) * 1000.0) == pytest.approx(expected_gap_mm, abs=0.5)
        assert 14.0 <= seps[0] <= 17.0 and 32.0 <= seps[-1] <= 35.0 and seps[-1] > seps[0]


def test_lite6_vacuum_collision_uses_two_convex_hulls() -> None:
    trimesh = pytest.importorskip("trimesh")
    expected = {
        (
            _URDF_ROOT
            / "end_effectors"
            / "lite6_vacuum_gripper"
            / "meshes"
            / "collision"
            / f"lite6_vacuum_col_0{i}.stl"
        ).resolve()
        for i in range(2)
    }
    urdfs = (
        _URDF_ROOT / "end_effectors" / "lite6_vacuum_gripper" / "lite6_vacuum_gripper.urdf",
        *_assembly_urdfs("lite6_vacuum_gripper"),
    )
    for urdf in urdfs:
        actual = {(urdf.parent / fn).resolve() for fn in _collision_mesh_filenames(urdf) if "lite6_vacuum" in fn}
        assert actual == expected, _rel(urdf)
    for path in sorted(expected):
        mesh = trimesh.load(path, force="mesh")
        assert mesh.is_watertight and 1.0 - mesh.volume / mesh.convex_hull.volume <= 1e-5 and len(mesh.faces) <= 200


def test_vacuum_gripper_static_urdfs_and_parameters() -> None:
    from ufactory.robots.registry import get_robot_profile

    expected_inertia = {
        "ixx": 0.00047106,
        "ixy": 3.9292e-7,
        "ixz": 2.6537e-6,
        "iyy": 0.00033072,
        "iyz": -1.0975e-5,
        "izz": 0.00025642,
    }
    expected_hulls = [
        "vacuum_gripper_col_00_flange.stl",
        "vacuum_gripper_col_01_body.stl",
        "vacuum_gripper_col_02_cover.stl",
        "vacuum_gripper_col_03_cup_01.stl",
        "vacuum_gripper_col_04_cup_02.stl",
        "vacuum_gripper_col_05_cup_03.stl",
        "vacuum_gripper_col_06_cup_04.stl",
        "vacuum_gripper_col_07_cup_05.stl",
    ]
    cases = [(_URDF_ROOT / "end_effectors" / "vacuum_gripper" / "vacuum_gripper.urdf", "vacuum_mount", 0)]
    for key in end_effectors()["vacuum_gripper"].robots:
        profile = get_robot_profile(key)
        cases += [(urdf, profile.ee_link, profile.dof) for urdf in _assembly_urdfs("vacuum_gripper", robot=key)]
    for urdf, expected_parent, expected_dof in cases:
        root = ET.parse(urdf).getroot()
        assert len(_non_fixed_joint_names(urdf)) == expected_dof
        tool_link = root.find("./link[@name='xarm_vacuum_gripper_link']")
        assert tool_link is not None, urdf
        assert float(tool_link.find("./inertial/mass").attrib["value"]) == pytest.approx(0.61), urdf
        assert _rounded_xyz(tool_link.find("./inertial/origin").attrib["xyz"]) == (0.0, 0.0, 0.053), urdf
        inertia = {k: float(v) for k, v in tool_link.find("./inertial/inertia").attrib.items()}
        for key, expected_val in expected_inertia.items():
            assert inertia[key] == pytest.approx(expected_val), (urdf, key)
        collisions = tool_link.findall("collision")
        assert [Path(c.find("./geometry/mesh").attrib["filename"]).name for c in collisions] == expected_hulls
        fix_joint = root.find("./joint[@name='vacuum_gripper_fix']")
        assert fix_joint is not None and fix_joint.attrib["type"] == "fixed"
        assert fix_joint.find("parent").attrib["link"] == expected_parent
        assert fix_joint.find("child").attrib["link"] == "xarm_vacuum_gripper_link"
        tcp_joint = root.find("./joint[@name='vacuum_joint_tcp']")
        assert tcp_joint is not None and tcp_joint.attrib["type"] == "fixed"
        assert tcp_joint.find("parent").attrib["link"] == "xarm_vacuum_gripper_link"
        assert tcp_joint.find("child").attrib["link"] == "vacuum_tcp"
        assert _rounded_xyz(tcp_joint.find("origin").attrib["xyz"]) == (0.0, 0.0, 0.126)


@pytest.mark.parametrize("variant", ("robotiq_2f_85", "robotiq_2f_140"))
def test_robotiq_urdfs_share_joint_limits_mimic_and_glb_budget(variant: str) -> None:
    from ufactory.grippers.robotiq import get_robotiq_spec

    spec = get_robotiq_spec(variant)
    glb_dir = _URDF_ROOT / "end_effectors" / variant / "meshes" / "visual" / "visual_glb"
    glb_total = sum(p.stat().st_size for p in glb_dir.glob("*.glb"))
    assert 0 < glb_total < 1_000_000, f"{variant} GLB total {glb_total} bytes exceeds 1 MB"
    part = _URDF_ROOT / "end_effectors" / variant / f"{variant}_movable_visual.urdf"
    models = [part, *_assembly_urdfs(variant)]
    assert len(models) == 9
    for path in models:
        root = ET.parse(path).getroot()
        for name in spec.joint_names:
            joint = root.find(f"./joint[@name='{name}']")
            assert joint is not None, (path, name)
            limit = joint.find("limit")
            assert float(limit.attrib["lower"]) == pytest.approx(spec.linkage.drive_lower_rad, abs=1e-9), path
            assert float(limit.attrib["upper"]) == pytest.approx(spec.linkage.drive_upper_rad, abs=1e-9), path
            if name != spec.drive_joint_name:
                mimic = joint.find("mimic")
                assert mimic is not None and mimic.get("joint") == spec.drive_joint_name
                assert float(mimic.get("multiplier", "1")) == 1.0 and float(mimic.get("offset", "0")) == 0.0


def test_lite6_link6_three_hull_enclosure_and_wrist_clearance() -> None:
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("mujoco")
    from ufactory.safety.adapters.mujoco import MujocoCollisionBackend

    meshes_dir = _URDF_ROOT / "robots" / "lite6" / "meshes" / "lite6"
    visual = trimesh.load(meshes_dir / "visual" / "link6.stl", force="mesh")
    hulls = [
        trimesh.load(meshes_dir / "collision" / f"lite6_link6_col_{idx:02d}.stl", force="mesh") for idx in range(3)
    ]
    for hull in hulls:
        _, dists, _ = trimesh.proximity.closest_point(visual, hull.vertices)
        assert float(np.max(dists)) < 5e-5
    pts = np.asarray(visual.vertices, dtype=np.float64)
    min_outside = np.full(len(pts), np.inf, dtype=np.float64)
    for hull in hulls:
        normals = np.asarray(hull.face_normals, dtype=np.float64)
        v0 = np.asarray(hull.vertices[hull.faces[:, 0]], dtype=np.float64)
        min_outside = np.minimum(min_outside, np.max(pts @ normals.T - np.sum(v0 * normals, axis=1)[None, :], axis=1))
    assert float(np.max(min_outside)) < 1e-6

    backend = MujocoCollisionBackend(
        _URDF_ROOT / "robots" / "lite6" / "lite6.urdf",
        joint_names=("joint1", "joint2", "joint3", "joint4", "joint5", "joint6"),
        ee_link="link6",
        tool_root_link="link6",
    )

    def link4_link6_min_mm(q5: float, q6: float) -> float:
        q = np.array([0.0, 0.0, 0.0, 0.0, q5, q6], dtype=np.float64)
        return min(
            res.min_distance_m * 1000.0
            for res in backend.check_all(q, stage="start")
            if {res.link_a, res.link_b} == {"link4", "link6"}
        )

    assert (
        min(
            link4_link6_min_mm(q5, q6)
            for q5 in (-1.8, -1.0, 0.0, 0.2742, 1.0, 1.8)
            for q6 in np.linspace(-np.pi, np.pi, 13)
        )
        > 5.8
    )
    assert min(link4_link6_min_mm(2.1642, q6) for q6 in np.linspace(-np.pi, np.pi, 13)) < 0.5


@pytest.mark.parametrize("variant", ("robotiq_2f_85", "robotiq_2f_140"))
def test_robotiq_base_collides_as_two_convex_hulls_without_leak(variant: str) -> None:
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("DracoPy")
    pytest.importorskip("pygltflib")
    part = _URDF_ROOT / "end_effectors" / variant / f"{variant}_movable_visual.urdf"
    base_link = f"{variant}_base_link"
    expected_names = [f"{variant}_base_col_00.stl", f"{variant}_base_col_01.stl"]
    for urdf in (part, *_assembly_urdfs(variant)):
        assert [Path(name).name for name in _collision_meshes_by_link(urdf)[base_link]] == expected_names, urdf

    hulls = [trimesh.load(part.parent / "meshes" / "collision" / name, force="mesh") for name in expected_names]
    for name, mesh in zip(expected_names, hulls, strict=True):
        assert mesh.is_watertight and mesh.volume > 0.0, name
        assert 1.0 - mesh.volume / mesh.convex_hull.volume <= 1e-5, name
        assert len(mesh.faces) <= 200, (name, len(mesh.faces))
    assert sum(mesh.volume for mesh in hulls) * 1e6 < 280.0
    lower, upper = hulls
    assert abs(float(lower.bounds[1, 2]) * 1000.0 - 43.0) < 0.05
    assert abs(float(upper.bounds[0, 2]) * 1000.0 - 43.0) < 0.05
    assert float(upper.bounds[1, 0] - upper.bounds[0, 0]) * 1000.0 <= 35.5

    pts_m = _mesh_vertices(part.parent / "meshes" / "visual" / "visual_glb" / "base.glb", trimesh)
    min_outside = np.full(len(pts_m), np.inf, dtype=np.float64)
    for mesh in hulls:
        normals = np.asarray(mesh.face_normals, dtype=np.float64)
        v0 = np.asarray(mesh.vertices[mesh.faces[:, 0]], dtype=np.float64)
        min_outside = np.minimum(min_outside, np.max(pts_m @ normals.T - np.sum(v0 * normals, axis=1)[None, :], axis=1))
    assert float(np.max(min_outside)) * 1000.0 < 1e-3


def test_all_public_collision_stls_are_watertight_convex_and_under_genesis_decimation_limit() -> None:
    """Every collision STL across tracked URDFs is watertight, convex, positive-volume, and under Genesis's 500-face limit."""
    trimesh = pytest.importorskip("trimesh")
    solid_defect_fn = None
    try:
        import genesis.utils.mesh as gs_mesh_utils

        candidate = getattr(gs_mesh_utils, "get_solid_surface_defect", None)
        if callable(candidate):
            solid_defect_fn = candidate
    except Exception:
        solid_defect_fn = None
    assert not [p.relative_to(PROJECT_ROOT) for p in _public_files() if "collision" in str(p) and p.suffix == ".obj"]
    urdfs = sorted(p for p in _URDF_ROOT.glob("**/*.urdf") if p.is_file())
    meshes = sorted({(urdf.parent / fn).resolve() for urdf in urdfs for fn in _collision_mesh_filenames(urdf)})
    assert meshes
    bad: list[str] = []
    for path in meshes:
        if path.suffix.lower() != ".stl":
            bad.append(f"{_rel(path)}: non-STL collision mesh")
            continue
        mesh = trimesh.load(path, force="mesh")
        if not mesh.is_watertight:
            bad.append(f"{_rel(path)}: not watertight")
            continue
        vol = float(mesh.volume)
        if vol <= 1e-10:
            bad.append(f"{_rel(path)}: degenerate volume {vol:.3e}")
        conv_err = abs(1.0 - vol / float(mesh.convex_hull.volume))
        if conv_err > 1e-5:
            bad.append(f"{_rel(path)}: non-convex {conv_err:.3e}")
        if len(mesh.faces) > 480:
            bad.append(f"{_rel(path)}: {len(mesh.faces)} faces > 480 limit")
        if solid_defect_fn is not None:
            defect = solid_defect_fn(
                np.asarray(mesh.vertices, dtype=np.float64),
                np.asarray(mesh.faces, dtype=np.int32),
            )
            if defect is not None:
                bad.append(f"{_rel(path)}: non-solid surface ({defect})")
    assert bad == []

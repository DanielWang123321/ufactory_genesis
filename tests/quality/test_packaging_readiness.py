"""PyPI packaging readiness checks: import purity, cache routing, and license exclusion."""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest

from ufactory.quality.packaging import (
    REQUIRED_LICENSE_FILES,
    REQUIRED_SDIST_SUFFIXES,
    REQUIRED_WHEEL_ENTRIES,
    find_built_artifacts,
    inspect_sdist,
    inspect_wheel,
)
from ufactory.robots.asset_root import WHEEL_EXCLUDED_CAMERAS, default_urdf_cache_dir

ROOT = Path(__file__).resolve().parents[2]


def test_core_modules_do_no_asset_reads_or_writes_on_import(tmp_path: Path) -> None:
    code = """
import builtins
import io
import os
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
TMP = Path(sys.argv[2]).resolve()
os.environ["UFACTORY_CACHE_DIR"] = str(TMP / "cache")

reads_in_assets = []
writes = []

orig_open = builtins.open
orig_io_open = io.open
orig_write_bytes = Path.write_bytes
orig_write_text = Path.write_text
orig_mkdir = Path.mkdir

def _is_write_mode(mode: object) -> bool:
    return isinstance(mode, str) and any(ch in mode for ch in ("w", "a", "x", "+"))

def _guard_open(file, mode="r", *args, **kwargs):
    if _is_write_mode(mode):
        writes.append(f"open:{file}:{mode}")
        raise AssertionError(f"import-time write via open: {file}")
    p = Path(os.fspath(file)).resolve()
    if p.is_relative_to(ROOT / "assets"):
        reads_in_assets.append(str(p))
        raise AssertionError(f"import-time asset read via open: {p}")
    return orig_open(file, mode, *args, **kwargs)

def _guard_write_bytes(self, *args, **kwargs):
    writes.append(f"write_bytes:{self}")
    raise AssertionError(f"import-time write_bytes: {self}")

def _guard_write_text(self, *args, **kwargs):
    writes.append(f"write_text:{self}")
    raise AssertionError(f"import-time write_text: {self}")

def _guard_mkdir(self, *args, **kwargs):
    writes.append(f"mkdir:{self}")
    raise AssertionError(f"import-time mkdir: {self}")

builtins.open = _guard_open
io.open = _guard_open
Path.write_bytes = _guard_write_bytes
Path.write_text = _guard_write_text
Path.mkdir = _guard_mkdir

import ufactory
import ufactory.config
import ufactory.dynamics.poses
import ufactory.grippers.g2
import ufactory.kinematics.calibration
import ufactory.robots
import ufactory.simulation.bio_g2_microplate
import ufactory.training
import ufactory.training.env_protocol
import ufactory.training.wrappers
import ufactory.trajectory.bio_g2_replay
import ufactory.visualization.demo_settings

assert ufactory.dynamics.poses.JOINT_NAMES == ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")
assert not reads_in_assets, reads_in_assets
assert not writes, writes
assert not (TMP / "cache").exists()
"""
    proc = subprocess.run(
        [sys.executable, "-c", code, str(ROOT), str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


def test_lazy_exports_in_poses_and_bio_g2_replay() -> None:
    import ufactory.dynamics.poses as poses
    import ufactory.grippers as grippers
    import ufactory.trajectory.bio_g2_replay as bio_replay

    assert "xarm6" in grippers.VACUUM_GRIPPER_SUPPORTED_ROBOTS
    assert poses.XARM6_RUNTIME.arm.joint_names == poses.JOINT_NAMES
    with pytest.raises(AttributeError):
        _ = poses.DOES_NOT_EXIST
    assert bio_replay.ARM_JOINT_NAMES == poses.JOINT_NAMES
    assert Path(bio_replay.COMBO_MODEL_PATH).is_file()
    assert Path(bio_replay.STANDALONE_BIO_G2_PATH).is_file()
    assert len(bio_replay.XARM6_KP) == 6
    assert len(bio_replay.REAGENT_KIT_SIZE_M) == 3
    assert bio_replay.REAGENT_KIT_REST_Z > bio_replay.NEST_TOP_Z
    with pytest.raises(AttributeError):
        _ = bio_replay.DOES_NOT_EXIST


def test_microplate_routes_missing_prebuilt_to_user_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import ufactory.simulation.bio_g2_microplate as microplate

    monkeypatch.setenv("UFACTORY_CACHE_DIR", str(tmp_path / "ucache"))
    # Prebuilt ASSET_DIR is read-only when complete.
    plate_info = microplate.build_microplate()
    assert plate_info["mass_kg"] == pytest.approx(microplate.PLATE_MASS_KG)

    # When ASSET_DIR lacks prebuilt URDF/meshes, output falls back to user cache instead of ASSET_DIR.
    orig_exists = microplate._has_complete_assets
    monkeypatch.setattr(
        microplate,
        "_has_complete_assets",
        lambda d, *, export_stl=False: False if d == microplate.ASSET_DIR else orig_exists(d, export_stl=export_stl),
    )
    trimesh = pytest.importorskip("trimesh")
    assert trimesh is not None
    expected_dir = default_urdf_cache_dir("microplate")
    assert not expected_dir.exists()
    out_urdf = microplate.microplate_urdf_path()
    assert out_urdf == expected_dir / "sbs_96_well.urdf"
    assert out_urdf.is_file()


@dataclass
class _DummySimReport:
    completed: bool
    records: list[dict[str, object]]
    record_paths: dict[str, str | None]


def test_save_sim_report_writes_failure_artifacts_to_user_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("torch")
    from ufactory.trajectory.g2_replay import save_sim_report

    monkeypatch.setenv("UFACTORY_CACHE_DIR", str(tmp_path / "ucache"))
    report = _DummySimReport(completed=False, records=[{"time_s": 0.0, "phase": "grasp"}], record_paths={})
    save_sim_report(report, failure_subdir="g2")
    csv_path = Path(report.record_paths["csv"])
    sim_path = Path(report.record_paths["sim_report"])
    assert csv_path.is_file() and sim_path.is_file()
    assert csv_path.is_relative_to(tmp_path / "ucache" / "reports" / "g2" / "failures")
    assert sim_path.is_relative_to(tmp_path / "ucache" / "reports" / "g2" / "failures")


def test_packaging_metadata_and_vendor_cad_exclusions() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["name"] == "ufactory-genesis"
    assert project["readme"] == "README.md"
    assert "Changelog" in project["urls"]
    assert "Documentation" in project["urls"]
    assert isinstance(project["license"], str)
    assert "BSD-3-Clause" in project["license"]
    assert "assets/**/LICENSE*" in project["license-files"]
    assert (ROOT / "assets" / "urdf" / "robots" / "LICENSE").is_file()
    assert (ROOT / "ufactory" / "py.typed").is_file()
    assert "py.typed" in pyproject["tool"]["setuptools"]["package-data"]["ufactory"]

    asset_index = json.loads((ROOT / "assets" / "asset_index.json").read_text(encoding="utf-8"))
    asset_index_text = json.dumps(asset_index)
    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    manifest_in_text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    assert "ufactory/py.typed" in manifest_in_text
    for camera in WHEEL_EXCLUDED_CAMERAS:
        assert camera not in asset_index_text
        assert camera in setup_text
        assert camera in manifest_in_text

    # PyPI renders README.md outside the Git repository, so cross-file links must be absolute URLs.
    fenced = False
    relative_links: list[str] = []
    for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced:
            continue
        for target in re.findall(r"!?\[[^\]]*\]\(([^)\s]+)", line):
            if not target.startswith(("#", "http://", "https://")):
                relative_links.append(target)
    assert relative_links == []


def _write_synthetic_wheel(
    path: Path,
    *,
    entries: tuple[str, ...] = REQUIRED_WHEEL_ENTRIES,
    license_expr: str = "MIT",
    description_body: str = "Example package README.\n",
    extra_entries: tuple[str, ...] = (),
) -> Path:
    dist_info = "ufactory_genesis-0.3.13.dist-info"
    with zipfile.ZipFile(path, "w") as zf:
        for entry in (*entries, *extra_entries):
            zf.writestr(entry, b"placeholder\n")
        for lic in REQUIRED_LICENSE_FILES:
            zf.writestr(f"{dist_info}/licenses/{lic}", b"license\n")
        metadata = (
            "Metadata-Version: 2.4\n"
            "Name: ufactory-genesis\n"
            "Version: 0.3.13\n"
            f"License-Expression: {license_expr}\n\n"
            f"{description_body}"
        )
        zf.writestr(f"{dist_info}/METADATA", metadata.encode("utf-8"))
    return path


def _write_synthetic_sdist(
    path: Path,
    *,
    entries: tuple[str, ...] = REQUIRED_SDIST_SUFFIXES,
    extra_entries: tuple[str, ...] = (),
) -> Path:
    root = "ufactory_genesis-0.3.13"
    with tarfile.open(path, "w:gz") as tf:
        for entry in (*entries, *extra_entries):
            data = b"placeholder\n"
            info = tarfile.TarInfo(f"{root}/{entry}")
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path


def test_packaging_inspect_wheel_sdist_and_artifact_discovery(tmp_path: Path) -> None:
    wheel_path = _write_synthetic_wheel(tmp_path / "ufactory_genesis-0.3.13-py3-none-any.whl")
    sdist_path = _write_synthetic_sdist(tmp_path / "ufactory_genesis-0.3.13.tar.gz")

    sdist, wheel = find_built_artifacts(tmp_path, expected_name="ufactory-genesis", expected_version="0.3.13")
    assert sdist == sdist_path
    assert wheel == wheel_path

    wheel_info = inspect_wheel(wheel_path, expected_license="MIT")
    assert wheel_info["file"] == wheel_path.name
    assert set(REQUIRED_LICENSE_FILES).issubset(wheel_info["license_files"])
    sdist_info = inspect_sdist(sdist_path)
    assert sdist_info["file"] == sdist_path.name

    with pytest.raises(ValueError, match="missing required entries"):
        inspect_wheel(
            _write_synthetic_wheel(
                tmp_path / "missing_py_typed.whl",
                entries=tuple(e for e in REQUIRED_WHEEL_ENTRIES if e != "ufactory/py.typed"),
            )
        )
    with pytest.raises(ValueError, match="forbidden entries"):
        inspect_wheel(
            _write_synthetic_wheel(
                tmp_path / "forbidden_cam.whl",
                extra_entries=("ufactory/_bundled/assets/urdf/cameras/gemini_305/cam.urdf",),
            )
        )
    with pytest.raises(ValueError, match="empty project description"):
        inspect_wheel(_write_synthetic_wheel(tmp_path / "empty_desc.whl", description_body=""))
    with pytest.raises(ValueError, match="exceeds size limit"):
        inspect_wheel(wheel_path, max_bytes=16)

    with pytest.raises(ValueError, match="missing required entries"):
        inspect_sdist(
            _write_synthetic_sdist(
                tmp_path / "missing_sdist_py_typed.tar.gz",
                entries=tuple(e for e in REQUIRED_SDIST_SUFFIXES if e != "ufactory/py.typed"),
            )
        )
    with pytest.raises(ValueError, match="forbidden entries"):
        inspect_sdist(
            _write_synthetic_sdist(
                tmp_path / "forbidden_sdist.tar.gz",
                extra_entries=("assets/urdf/cameras/gemini_305/cam.urdf",),
            )
        )
    with pytest.raises(ValueError, match="exceeds size limit"):
        inspect_sdist(sdist_path, max_bytes=16)

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="expected sdist"):
        find_built_artifacts(empty_dir, expected_name="ufactory-genesis", expected_version="0.3.13")


def test_sdist_excludes_nested_forbidden_asset_directories_and_user_calibrations(tmp_path: Path) -> None:
    import shutil

    src = tmp_path / "src"
    src.mkdir()
    for name in ("pyproject.toml", "setup.py", "MANIFEST.in", "LICENSE", "NOTICE", "README.md", "README_zh.md"):
        shutil.copy2(ROOT / name, src / name)
    if (ROOT / ".gitattributes").is_file():
        shutil.copy2(ROOT / ".gitattributes", src / ".gitattributes")

    (src / "ufactory").mkdir()
    (src / "ufactory" / "__init__.py").write_text('"""stub"""\n', encoding="utf-8")
    shutil.copy2(ROOT / "ufactory" / "py.typed", src / "ufactory" / "py.typed")

    (src / "assets" / "urdf" / "robots").mkdir(parents=True)
    shutil.copy2(ROOT / "assets" / "asset_index.json", src / "assets" / "asset_index.json")
    shutil.copy2(ROOT / "assets" / "urdf" / "robots" / "LICENSE", src / "assets" / "urdf" / "robots" / "LICENSE")

    # Insert synthetic forbidden nested artifacts that previously bypassed MANIFEST.in.
    forbidden_rel_paths = (
        "assets/urdf/robots/xarm6_1305/visual_glb_raw/mesh.tmp",
        "assets/urdf/robots/xarm6_1305/visual_glb_src/nested/mesh.tmp",
        "assets/urdf/robots/xarm6_1305/kinematics/user/dummy.yaml",
        "assets/urdf/cameras/gemini_305/mesh.stl",
        "assets/urdf/cameras/zed_x_nano/mesh.stl",
        "assets/urdf/robots/xarm6_1305/xarm6_calib.urdf",
        "assets/urdf/robots/xarm6_1305/relocalize_metrics.json",
    )
    for rel in forbidden_rel_paths:
        target = src / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("synthetic sentinel\n", encoding="utf-8")

    out_dir = tmp_path / "dist"
    out_dir.mkdir()
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys, setuptools.build_meta as b; b.build_sdist(sys.argv[1])",
            str(out_dir),
        ],
        cwd=src,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    sdist_path = next(out_dir.glob("*.tar.gz"))
    info = inspect_sdist(sdist_path)
    assert info["entry_count"] > 0
    with tarfile.open(sdist_path, "r:gz") as tf:
        names = tf.getnames()
    for rel in forbidden_rel_paths:
        assert not any(name.endswith(rel) for name in names), f"forbidden path leaked into sdist: {rel}"

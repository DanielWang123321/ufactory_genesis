"""PyPI packaging readiness checks: import purity, cache routing, and license exclusion."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import pytest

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
import ufactory.kinematics.calibration
import ufactory.robots
import ufactory.simulation.bio_g2_microplate
import ufactory.trajectory.bio_g2_replay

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
    manifest = microplate.build_microplate()
    assert manifest["mass_kg"] == pytest.approx(microplate.PLATE_MASS_KG)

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
    assert isinstance(project["license"], str)
    assert "BSD-3-Clause" in project["license"]
    assert "assets/**/LICENSE*" in project["license-files"]
    assert (ROOT / "assets" / "urdf" / "robots" / "LICENSE").is_file()

    manifest = json.loads((ROOT / "assets" / "manifest.json").read_text(encoding="utf-8"))
    manifest_text = json.dumps(manifest)
    setup_text = (ROOT / "setup.py").read_text(encoding="utf-8")
    manifest_in_text = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
    for camera in WHEEL_EXCLUDED_CAMERAS:
        assert camera not in manifest_text
        assert camera in setup_text
        assert camera in manifest_in_text

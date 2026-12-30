"""Wheel/sdist packaging inspection and clean-venv installation smoke checks."""

from __future__ import annotations

import email
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Final

from ufactory.robots.asset_root import WHEEL_EXCLUDED_CAMERAS

MAX_WHEEL_BYTES: Final[int] = 50 * 1024 * 1024
MAX_SDIST_BYTES: Final[int] = 50 * 1024 * 1024

REQUIRED_WHEEL_ENTRIES: Final[tuple[str, ...]] = (
    "ufactory/__init__.py",
    "ufactory/py.typed",
    "ufactory/_bundled/assets/asset_index.json",
    "ufactory/_bundled/assets/urdf/robots/LICENSE",
)

REQUIRED_SDIST_SUFFIXES: Final[tuple[str, ...]] = (
    "pyproject.toml",
    "setup.py",
    "MANIFEST.in",
    "README.md",
    "LICENSE",
    "NOTICE",
    "ufactory/py.typed",
    "assets/asset_index.json",
)

REQUIRED_LICENSE_FILES: Final[tuple[str, ...]] = (
    "LICENSE",
    "NOTICE",
    "assets/urdf/robots/LICENSE",
)

FORBIDDEN_ARCHIVE_FRAGMENTS: Final[tuple[str, ...]] = (
    *sorted(WHEEL_EXCLUDED_CAMERAS),
    "visual_glb_raw",
    "visual_glb_src",
    "_calib.urdf",
    "relocalize_metrics.json",
)

_CLEAN_VENV_SMOKE_SCRIPT: Final[str] = r"""
import builtins
import importlib.metadata
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TMP_DIR = Path(sys.argv[1]).resolve()
CACHE_DIR = Path(sys.argv[2]).resolve()
EXPECTED_NAME = sys.argv[3]
EXPECTED_VERSION = sys.argv[4]
VENV_BIN = Path(sys.argv[5]).resolve()

spec = importlib.util.find_spec("ufactory")
assert spec is not None and spec.origin is not None, "ufactory package not found in clean venv"
pkg_dir = Path(spec.origin).resolve().parent
assert pkg_dir.is_relative_to(TMP_DIR / "venv"), f"unexpected package location: {pkg_dir}"
bundled_assets = pkg_dir / "_bundled" / "assets"

reads_in_assets: list[str] = []
writes: list[str] = []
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
    if p.is_relative_to(bundled_assets):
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
import ufactory.training
import ufactory.training.env_protocol
import ufactory.training.wrappers

builtins.open = orig_open
io.open = orig_io_open
Path.write_bytes = orig_write_bytes
Path.write_text = orig_write_text
Path.mkdir = orig_mkdir

assert not reads_in_assets, reads_in_assets
assert not writes, writes
assert not CACHE_DIR.exists(), f"cache created on import: {CACHE_DIR}"

installed_version = importlib.metadata.version(EXPECTED_NAME)
assert installed_version == EXPECTED_VERSION, f"{installed_version} != {EXPECTED_VERSION}"
assert (pkg_dir / "py.typed").is_file(), "py.typed missing in installed package"

def _snapshot_pkg() -> dict[str, int]:
    return {
        p.relative_to(pkg_dir).as_posix(): p.stat().st_size
        for p in pkg_dir.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }

pkg_before = _snapshot_pkg()

from ufactory.robots.assembly import AssemblyError

locator = ufactory.config.discover_asset_locator()
assert isinstance(locator, ufactory.config.PackageAssetLocator), f"got {type(locator)}"
assert not isinstance(locator, ufactory.config.RepositoryAssetLocator)
asset_index = locator.validate_index()
assert asset_index.get("format_version") == 1

reach_cfg = ufactory.config.load_runtime_config("xarm6_1305", task="reach")
pick_cfg = ufactory.config.load_runtime_config("xarm6_1305", task="pick_place")
assert str(reach_cfg.robot.assets_dir).startswith("assets/urdf/robots/")
assert str(pick_cfg.robot.assets_dir).startswith("assets/urdf/robots/")

composed = Path(ufactory.compose_robot_urdf("xarm6_1305", "gripper_g2")).resolve()
assert composed.is_file() and composed.is_relative_to(CACHE_DIR), composed
d435_urdf = Path(ufactory.compose_robot_urdf("xarm6_1305", "gripper_g2", accessory="d435")).resolve()
assert d435_urdf.is_file() and d435_urdf.is_relative_to(CACHE_DIR), d435_urdf

for excluded_cam in ("gemini_305", "zed_x_nano"):
    try:
        ufactory.compose_robot_urdf("xarm6_1305", "gripper_g2", accessory=excluded_cam)
    except AssemblyError:
        pass
    else:
        raise AssertionError(f"expected AssemblyError for excluded camera {excluded_cam}")

pkg_after = _snapshot_pkg()
assert pkg_after == pkg_before, f"site-packages modified: {set(pkg_after) ^ set(pkg_before)}"

scripts_checked: list[str] = []
for script_name, robot in (
    ("ufactory-pick-place", "xarm6"),
    ("ufactory-packaging-showcase", "xarm7"),
):
    exe = shutil.which(script_name, path=str(VENV_BIN))
    assert exe is not None, f"console script not found: {script_name}"
    proc = subprocess.run(
        [exe, "--robot", robot, "--print-config"],
        cwd=TMP_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} failed:\n{proc.stdout}\n{proc.stderr}"
    scripts_checked.append(script_name)

print(json.dumps({"version": installed_version, "console_scripts_checked": scripts_checked}))
"""


def _normalize_dist_filename_prefix(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def _validate_size_limit(path: Path, *, max_bytes: int, label: str) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"{label} artifact not found: {path}")
    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        raise ValueError(f"{label} artifact is empty: {path}")
    if size_bytes > max_bytes:
        raise ValueError(f"{label} artifact exceeds size limit ({size_bytes} bytes > {max_bytes} bytes): {path}")
    return size_bytes


def _find_forbidden_entries(entries: Sequence[str]) -> list[str]:
    violations: list[str] = []
    for raw in entries:
        norm = raw.lstrip("./")
        if any(fragment in norm for fragment in FORBIDDEN_ARCHIVE_FRAGMENTS):
            violations.append(norm)
            continue
        posix = PurePosixPath(norm)
        parts = posix.parts
        if len(parts) >= 3 and parts[-3:-1] == ("kinematics", "user") and posix.suffix == ".yaml":
            violations.append(norm)
    return sorted(set(violations))


def load_project_metadata(root: Path) -> dict[str, Any]:
    """Load and validate required ``[project]`` fields from ``pyproject.toml``."""
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    project = data.get("project")
    if not isinstance(project, dict):
        raise ValueError("pyproject.toml [project] table is required")
    for field in ("name", "version"):
        value = project.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"pyproject.toml project.{field} is required")
    return dict(project)


def find_built_artifacts(dist_dir: Path, *, expected_name: str, expected_version: str) -> tuple[Path, Path]:
    """Locate exactly one sdist and one wheel matching ``expected_name`` and ``expected_version``."""
    if not dist_dir.is_dir():
        raise FileNotFoundError(f"dist directory does not exist: {dist_dir}")
    prefix = _normalize_dist_filename_prefix(expected_name)
    sdist_name = f"{prefix}-{expected_version}.tar.gz"
    sdists = sorted(p for p in dist_dir.iterdir() if p.is_file() and p.name == sdist_name)
    if not sdists:
        raise FileNotFoundError(f"expected sdist {sdist_name} not found in {dist_dir}")
    if len(sdists) > 1:
        raise ValueError(f"multiple matching sdists found in {dist_dir}: {[p.name for p in sdists]}")

    wheel_prefix = f"{prefix}-{expected_version}-"
    wheels = sorted(
        p for p in dist_dir.iterdir() if p.is_file() and p.name.startswith(wheel_prefix) and p.suffix == ".whl"
    )
    if not wheels:
        raise FileNotFoundError(f"expected wheel matching {wheel_prefix}*.whl not found in {dist_dir}")
    if len(wheels) > 1:
        raise ValueError(f"multiple matching wheels found in {dist_dir}: {[p.name for p in wheels]}")
    return sdists[0], wheels[0]


def inspect_wheel(
    wheel_path: Path,
    *,
    expected_license: str | None = None,
    max_bytes: int = MAX_WHEEL_BYTES,
) -> dict[str, Any]:
    """Verify wheel size, required entries, metadata description/license, and excluded files."""
    size_bytes = _validate_size_limit(wheel_path, max_bytes=max_bytes, label="wheel")
    with zipfile.ZipFile(wheel_path, "r") as zf:
        entries = sorted(info.filename for info in zf.infolist() if not info.is_dir())
        entry_set = set(entries)
        missing = [item for item in REQUIRED_WHEEL_ENTRIES if item not in entry_set]
        if missing:
            raise ValueError(f"wheel {wheel_path.name} missing required entries: {missing}")
        forbidden = _find_forbidden_entries(entries)
        if forbidden:
            raise ValueError(f"wheel {wheel_path.name} contains forbidden entries: {forbidden[:10]}")

        metadata_paths = [name for name in entries if name.endswith(".dist-info/METADATA") and name.count("/") == 1]
        if len(metadata_paths) != 1:
            raise ValueError(f"wheel {wheel_path.name} expected 1 METADATA file, found {metadata_paths}")
        metadata_path = metadata_paths[0]
        msg = email.message_from_string(zf.read(metadata_path).decode("utf-8"))

        payload = msg.get_payload()
        long_description = (payload if isinstance(payload, str) else "").strip()
        if not long_description:
            long_description = str(msg.get("Description") or "").strip()
        if not long_description:
            raise ValueError(f"wheel {wheel_path.name} METADATA has an empty project description/readme")

        if expected_license is not None:
            actual_license = msg.get("License-Expression")
            if actual_license != expected_license:
                raise ValueError(
                    f"wheel {wheel_path.name} License-Expression mismatch: "
                    f"expected {expected_license!r}, got {actual_license!r}"
                )

        licenses_prefix = metadata_path.rsplit("/", 1)[0] + "/licenses/"
        license_files = sorted(name[len(licenses_prefix) :] for name in entries if name.startswith(licenses_prefix))
        missing_licenses = [item for item in REQUIRED_LICENSE_FILES if item not in license_files]
        if missing_licenses:
            raise ValueError(f"wheel {wheel_path.name} missing license files: {missing_licenses}")

    return {
        "file": wheel_path.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 2),
        "entry_count": len(entries),
        "license_files": license_files,
    }


def inspect_sdist(sdist_path: Path, *, max_bytes: int = MAX_SDIST_BYTES) -> dict[str, Any]:
    """Verify sdist size, required source/metadata entries, and excluded files."""
    size_bytes = _validate_size_limit(sdist_path, max_bytes=max_bytes, label="sdist")
    with tarfile.open(sdist_path, "r:gz") as tf:
        stripped: list[str] = []
        for member in tf.getmembers():
            if member.isdir():
                continue
            norm = member.name.lstrip("./")
            _, sep, rest = norm.partition("/")
            stripped.append(rest if sep else norm)

    entry_set = set(stripped)
    missing = [item for item in REQUIRED_SDIST_SUFFIXES if item not in entry_set]
    if missing:
        raise ValueError(f"sdist {sdist_path.name} missing required entries: {missing}")
    forbidden = _find_forbidden_entries(stripped)
    if forbidden:
        raise ValueError(f"sdist {sdist_path.name} contains forbidden entries: {forbidden[:10]}")

    return {
        "file": sdist_path.name,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024 * 1024), 2),
        "entry_count": len(stripped),
    }


def run_clean_venv_smoke(
    artifact_path: Path,
    *,
    expected_name: str,
    expected_version: str,
    no_build_isolation: bool = False,
    python: str | None = None,
) -> dict[str, Any]:
    """Install ``artifact_path`` into a clean isolated venv outside the repo and run runtime smoke checks."""
    resolved_artifact = artifact_path.resolve()
    if not resolved_artifact.is_file():
        raise FileNotFoundError(f"package artifact not found: {resolved_artifact}")
    is_sdist = resolved_artifact.name.endswith(".tar.gz")
    artifact_kind = "sdist" if is_sdist else "wheel"
    host_python = python or sys.executable

    with tempfile.TemporaryDirectory(prefix=f"ufactory-venv-{artifact_kind}-") as temp_root:
        tmp_dir = Path(temp_root)
        venv_dir = tmp_dir / "venv"
        cache_dir = tmp_dir / "cache"

        subprocess.run(
            [host_python, "-m", "venv", str(venv_dir)],
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            check=True,
        )
        bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
        venv_python = bin_dir / ("python.exe" if os.name == "nt" else "python")

        if no_build_isolation and is_sdist:
            subprocess.run(
                [str(venv_python), "-m", "pip", "install", "setuptools>=77"],
                cwd=tmp_dir,
                capture_output=True,
                text=True,
                check=True,
            )

        install_cmd = [str(venv_python), "-m", "pip", "install"]
        if no_build_isolation and is_sdist:
            install_cmd.append("--no-build-isolation")
        install_cmd.append(str(resolved_artifact))
        install_proc = subprocess.run(
            install_cmd,
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            check=False,
        )
        if install_proc.returncode != 0:
            raise RuntimeError(
                f"clean-venv pip install failed for {resolved_artifact.name}:\n"
                f"{install_proc.stdout}\n{install_proc.stderr}"
            )

        smoke_env = {**os.environ, "UFACTORY_CACHE_DIR": str(cache_dir)}
        smoke_proc = subprocess.run(
            [
                str(venv_python),
                "-c",
                _CLEAN_VENV_SMOKE_SCRIPT,
                str(tmp_dir),
                str(cache_dir),
                expected_name,
                expected_version,
                str(bin_dir),
            ],
            cwd=tmp_dir,
            env=smoke_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if smoke_proc.returncode != 0:
            raise RuntimeError(
                f"clean-venv smoke failed for {resolved_artifact.name}:\n{smoke_proc.stdout}\n{smoke_proc.stderr}"
            )
        parsed = json.loads(smoke_proc.stdout.strip().splitlines()[-1])

    return {
        "artifact": resolved_artifact.name,
        "artifact_kind": artifact_kind,
        "version": parsed["version"],
        "console_scripts_checked": parsed["console_scripts_checked"],
    }

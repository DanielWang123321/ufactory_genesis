"""Setuptools build hook to bundle redistributable ``assets/`` into wheels under ``ufactory/_bundled/assets``."""

from __future__ import annotations

from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.command.sdist import sdist

_REPO_ROOT = Path(__file__).resolve().parent
_ASSETS_DIR = _REPO_ROOT / "assets"

# Exclude third-party vendor CAD meshes without an open-source redistribution license,
# plus transient user calibration / raw GLB authoring artifacts.
_EXCLUDED_DIR_PARTS = frozenset(
    {
        "gemini_305",
        "zed_x_nano",
        "visual_glb_raw",
        "visual_glb_src",
        "__pycache__",
    }
)
_EXCLUDED_FILE_PATTERNS = (
    "*_calib.urdf",
    "relocalize_metrics.json",
    ".DS_Store",
    "Thumbs.db",
    "*.py[cod]",
)


def _is_excluded_rel(rel: Path) -> bool:
    """Return True when repo-relative ``rel`` must be excluded from both sdist and wheel."""
    parts = rel.parts
    if any(part in _EXCLUDED_DIR_PARTS for part in parts):
        return True
    # Exclude per-user calibration YAMLs under assets/urdf/*/*/kinematics/user/*.yaml
    if len(parts) >= 3 and parts[-3:-1] == ("kinematics", "user") and rel.suffix == ".yaml":
        return True
    if any(fnmatch(rel.name, pat) for pat in _EXCLUDED_FILE_PATTERNS):
        return True
    return False


def _iter_distributable_assets() -> Iterator[tuple[Path, Path]]:
    """Yield ``(src_file, rel_to_repo)`` pairs eligible for wheel bundling."""
    if not _ASSETS_DIR.is_dir():
        return
    for path in sorted(_ASSETS_DIR.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(_REPO_ROOT)
        if _is_excluded_rel(rel):
            continue
        yield path, rel


class BuildPyWithBundledAssets(build_py):
    """Copy redistributable ``assets/`` into ``ufactory/_bundled/assets`` for non-editable builds."""

    def _asset_outputs(self) -> list[str]:
        if getattr(self, "editable_mode", False):
            return []
        target_root = Path(self.build_lib) / "ufactory" / "_bundled"
        return [str(target_root / rel) for _, rel in _iter_distributable_assets()]

    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        target_root = Path(self.build_lib) / "ufactory" / "_bundled"
        for src, rel in _iter_distributable_assets():
            dst = target_root / rel
            self.mkpath(str(dst.parent))
            self.copy_file(str(src), str(dst))

    def get_outputs(self, include_bytecode: int | bool = 1) -> list[str]:
        outputs = list(super().get_outputs(include_bytecode=include_bytecode))
        outputs.extend(self._asset_outputs())
        return outputs


class SdistWithFilteredAssets(sdist):
    """Prune excluded asset directories/files from sdist using the same rules as wheel builds."""

    def get_file_list(self) -> None:
        super().get_file_list()
        self.filelist.files = [path for path in self.filelist.files if not _is_excluded_rel(Path(path))]

    def make_release_tree(self, base_dir: str, files: list[str]) -> None:
        filtered = [path for path in files if not _is_excluded_rel(Path(path))]
        self.filelist.files = filtered
        super().make_release_tree(base_dir, filtered)


setup(cmdclass={"build_py": BuildPyWithBundledAssets, "sdist": SdistWithFilteredAssets})

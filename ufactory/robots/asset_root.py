"""Asset root and per-user cache directory discovery for source checkouts and wheels."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

BUNDLED_ASSET_SUBDIR: Final[str] = "_bundled"

# Vendor CAD meshes whose upstream terms lack an open-source redistribution license.
WHEEL_EXCLUDED_CAMERAS: Final[frozenset[str]] = frozenset({"gemini_305", "zed_x_nano"})


def _is_ufactory_repository_root(root: Path, *, package_dir: Path | None = None) -> bool:
    """Return True when ``root`` is a UFACTORY source checkout (pure stat checks, zero file reads)."""
    if not ((root / "pyproject.toml").is_file() and (root / "assets" / "asset_index.json").is_file()):
        return False
    if package_dir is not None:
        return (root / "ufactory").is_dir() and (root / "ufactory").resolve() == package_dir
    return True


def find_repository_root(start: Path | None = None) -> Path | None:
    """Return the enclosing UFACTORY source checkout root, if any.

    When ``start`` is omitted, checks only the direct parent of the imported
    ``ufactory`` package so an installed wheel inside a host project's ``.venv``
    cannot walk up into the host's unrelated ``pyproject.toml`` / ``assets/``.
    """
    if start is None:
        package_dir = Path(__file__).resolve().parents[1]
        repo_root = package_dir.parent
        return repo_root if _is_ufactory_repository_root(repo_root, package_dir=package_dir) else None
    candidate = start.resolve()
    for root in (candidate, *candidate.parents):
        if _is_ufactory_repository_root(root):
            return root
    return None


def find_bundled_asset_root() -> Path | None:
    """Return the package-bundled asset root (``ufactory/_bundled``) when installed from a wheel."""
    bundled = Path(__file__).resolve().parents[1] / BUNDLED_ASSET_SUBDIR
    if (bundled / "assets").is_dir():
        return bundled
    return None


def discover_asset_root(start: Path | None = None) -> Path:
    """Locate the active asset root: wheel-bundled ``ufactory/_bundled`` first when present, else source checkout."""
    if start is None:
        bundled = find_bundled_asset_root()
        if bundled is not None:
            return bundled
    repo = find_repository_root(start=start)
    if repo is not None:
        return repo
    raise FileNotFoundError("UFACTORY assets were not found in a source checkout or installed package bundle.")


def default_asset_root() -> Path:
    """Return the discovered asset root, or the repository-shaped ancestor when unavailable at import time."""
    try:
        return discover_asset_root()
    except FileNotFoundError:
        return Path(__file__).resolve().parents[2]


def default_user_cache_root() -> Path:
    """Return a writable per-user cache root independent of the source tree or site-packages."""
    override = os.environ.get("UFACTORY_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg_cache:
        return Path(xdg_cache).expanduser() / "ufactory_genesis"
    if os.name == "nt":
        local_appdata = os.environ.get("LOCALAPPDATA", "").strip()
        if local_appdata:
            return Path(local_appdata).expanduser() / "ufactory_genesis"
    return Path.home() / ".cache" / "ufactory_genesis"


def default_urdf_cache_dir(subdir: str = "composed") -> Path:
    """Return the per-user URDF cache subdirectory (e.g. ``composed``, ``calibrated``, ``microplate``)."""
    return default_user_cache_root() / "urdf" / subdir

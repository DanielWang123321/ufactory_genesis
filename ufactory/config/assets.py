"""Asset discovery for source checkouts (editable installs) and wheel-bundled packages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Iterable, Protocol, cast, runtime_checkable

from ufactory.robots.asset_root import find_bundled_asset_root, find_repository_root


class AssetLayoutError(RuntimeError):
    """Raised when a runtime is detached from the required UFACTORY assets."""


@runtime_checkable
class AssetLocator(Protocol):
    """Locate runtime assets relative to a discovery root."""

    @property
    def root(self) -> Path:
        """Root used to resolve repository-relative asset paths."""

    @property
    def assets_dir(self) -> Path:
        """Directory that contains the ``assets/`` tree."""

    def require(self, relative_path: str | Path) -> Path:
        """Return an existing file path for a repository-relative asset."""

    def validate_index(self, *, verify_paths: Iterable[str] = ()) -> dict[str, object]:
        """Load and validate ``assets/asset_index.json``."""


def _validate_relative_asset_path(relative_path: str | Path) -> Path:
    raw = str(relative_path)
    relative = Path(relative_path)
    pure_win = PureWindowsPath(raw)
    if (
        not raw.strip()
        or relative.is_absolute()
        or bool(relative.drive)
        or bool(relative.root)
        or bool(pure_win.drive)
        or bool(pure_win.root)
        or ".." in relative.parts
        or ".." in pure_win.parts
    ):
        raise AssetLayoutError(f"asset path must be repository-relative: {relative}")
    return relative


def _resolve_within_root(root: Path, relative: Path) -> Path:
    root_resolved = root.resolve()
    path = (root_resolved / relative).resolve()
    if not path.is_relative_to(root_resolved):
        raise AssetLayoutError(f"asset path must be repository-relative: {relative}")
    return path


def _load_and_validate_index(
    locator: AssetLocator,
    *,
    verify_paths: Iterable[str] = (),
) -> dict[str, object]:
    index_path = locator.require("assets/asset_index.json")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssetLayoutError("asset index root must be a mapping")
    if data.get("format_version") != 1:
        raise AssetLayoutError("unsupported assets/asset_index.json format_version")
    declared = data.get("required_paths")
    if not isinstance(declared, list) or not all(isinstance(item, str) for item in declared):
        raise AssetLayoutError("asset index required_paths must be a string list")
    for item in (*declared, *verify_paths):
        locator.require(item)
    return cast(dict[str, object], data)


@dataclass(frozen=True)
class RepositoryAssetLocator:
    """Locate tracked assets relative to a cloned source checkout."""

    root: Path

    @classmethod
    def discover(cls, start: Path | None = None) -> RepositoryAssetLocator:
        repo = cls.try_discover(start=start)
        if repo is not None:
            return repo
        raise AssetLayoutError(
            "UFACTORY source repository assets were not found. Clone the GitHub source repository "
            "and install it with `pip install -e .`."
        )

    @classmethod
    def try_discover(cls, start: Path | None = None) -> RepositoryAssetLocator | None:
        root = find_repository_root(start=start)
        return cls(root=root) if root is not None else None

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    def require(self, relative_path: str | Path) -> Path:
        relative = _validate_relative_asset_path(relative_path)
        path = _resolve_within_root(self.root, relative)
        if not path.is_file():
            raise AssetLayoutError(
                f"required repository asset is missing: {relative}. "
                "Restore a complete source clone and run `pip install -e .`."
            )
        return path

    def validate_index(self, *, verify_paths: Iterable[str] = ()) -> dict[str, object]:
        return _load_and_validate_index(self, verify_paths=verify_paths)


@dataclass(frozen=True)
class PackageAssetLocator:
    """Locate packaged assets bundled under ``ufactory/_bundled`` in an installed wheel."""

    root: Path

    @classmethod
    def discover(cls) -> PackageAssetLocator:
        bundled = cls.try_discover()
        if bundled is not None:
            return bundled
        raise AssetLayoutError(
            "UFACTORY bundled package assets were not found under `ufactory/_bundled/assets`. "
            "Reinstall `ufactory-genesis` or run from a complete source checkout."
        )

    @classmethod
    def try_discover(cls) -> PackageAssetLocator | None:
        bundled = find_bundled_asset_root()
        return cls(root=bundled) if bundled is not None else None

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    def require(self, relative_path: str | Path) -> Path:
        relative = _validate_relative_asset_path(relative_path)
        path = _resolve_within_root(self.root, relative)
        if not path.is_file():
            raise AssetLayoutError(
                f"required packaged asset is missing: {relative}. "
                "Reinstall `ufactory-genesis` or restore the full source repository."
            )
        return path

    def validate_index(self, *, verify_paths: Iterable[str] = ()) -> dict[str, object]:
        return _load_and_validate_index(self, verify_paths=verify_paths)


def discover_asset_locator(start: Path | None = None) -> AssetLocator:
    """Find a bundled wheel or source checkout asset locator, or fail closed."""
    if start is None:
        bundled = PackageAssetLocator.try_discover()
        if bundled is not None:
            return bundled
    repo = RepositoryAssetLocator.try_discover(start=start)
    if repo is not None:
        return repo
    raise AssetLayoutError(
        "UFACTORY runtime assets were not found in a source checkout or installed wheel (`ufactory-genesis`)."
    )

"""Asset discovery for source checkouts (editable installs) and wheel-bundled packages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol, cast, runtime_checkable

from ufactory.robots.asset_root import find_bundled_asset_root, find_repository_root


class AssetLayoutError(RuntimeError):
    """Raised when a runtime is detached from the required UFACTORY assets."""


@runtime_checkable
class AssetStore(Protocol):
    """Locate runtime assets relative to a discovery root."""

    @property
    def root(self) -> Path:
        """Root used to resolve repository-relative asset paths."""

    @property
    def assets_dir(self) -> Path:
        """Directory that contains the ``assets/`` tree."""

    def require(self, relative_path: str | Path) -> Path:
        """Return an existing file path for a repository-relative asset."""

    def validate_manifest(self, *, verify_paths: Iterable[str] = ()) -> dict[str, object]:
        """Load and validate ``assets/manifest.json``."""


def _validate_relative_asset_path(relative_path: str | Path) -> Path:
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise AssetLayoutError(f"asset path must be repository-relative: {relative}")
    return relative


def _load_and_validate_manifest(
    store: AssetStore,
    *,
    verify_paths: Iterable[str] = (),
) -> dict[str, object]:
    manifest_path = store.require("assets/manifest.json")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise AssetLayoutError("asset manifest root must be a mapping")
    if data.get("schema_version") != 1:
        raise AssetLayoutError("unsupported assets/manifest.json schema_version")
    declared = data.get("required_paths")
    if not isinstance(declared, list) or not all(isinstance(item, str) for item in declared):
        raise AssetLayoutError("asset manifest required_paths must be a string list")
    for item in (*declared, *verify_paths):
        store.require(item)
    return cast(dict[str, object], data)


@dataclass(frozen=True)
class RepositoryAssetStore:
    """Locate tracked assets relative to a cloned source checkout."""

    root: Path

    @classmethod
    def discover(cls, start: Path | None = None) -> RepositoryAssetStore:
        repo = cls.try_discover(start=start)
        if repo is not None:
            return repo
        raise AssetLayoutError(
            "UFACTORY source repository assets were not found. Clone the GitHub source repository "
            "and install it with `pip install -e .`."
        )

    @classmethod
    def try_discover(cls, start: Path | None = None) -> RepositoryAssetStore | None:
        root = find_repository_root(start=start)
        return cls(root=root) if root is not None else None

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    def require(self, relative_path: str | Path) -> Path:
        relative = _validate_relative_asset_path(relative_path)
        path = (self.root / relative).resolve()
        if not path.is_file():
            raise AssetLayoutError(
                f"required repository asset is missing: {relative}. "
                "Restore a complete source clone and run `pip install -e .`."
            )
        return path

    def validate_manifest(self, *, verify_paths: Iterable[str] = ()) -> dict[str, object]:
        return _load_and_validate_manifest(self, verify_paths=verify_paths)


@dataclass(frozen=True)
class PackageAssetStore:
    """Locate packaged assets bundled under ``ufactory/_bundled`` in an installed wheel."""

    root: Path

    @classmethod
    def discover(cls) -> PackageAssetStore:
        bundled = cls.try_discover()
        if bundled is not None:
            return bundled
        raise AssetLayoutError(
            "UFACTORY bundled package assets were not found under `ufactory/_bundled/assets`. "
            "Reinstall `genesis-ufactory` or run from a complete source checkout."
        )

    @classmethod
    def try_discover(cls) -> PackageAssetStore | None:
        bundled = find_bundled_asset_root()
        return cls(root=bundled) if bundled is not None else None

    @property
    def assets_dir(self) -> Path:
        return self.root / "assets"

    def require(self, relative_path: str | Path) -> Path:
        relative = _validate_relative_asset_path(relative_path)
        path = (self.root / relative).resolve()
        if not path.is_file():
            raise AssetLayoutError(
                f"required packaged asset is missing: {relative}. "
                "Reinstall `genesis-ufactory` or restore the full source repository."
            )
        return path

    def validate_manifest(self, *, verify_paths: Iterable[str] = ()) -> dict[str, object]:
        return _load_and_validate_manifest(self, verify_paths=verify_paths)


def discover_asset_store(start: Path | None = None) -> AssetStore:
    """Find a source checkout or bundled wheel asset store, or fail closed."""
    repo = RepositoryAssetStore.try_discover(start=start)
    if repo is not None:
        return repo
    if start is None:
        bundled = PackageAssetStore.try_discover()
        if bundled is not None:
            return bundled
    raise AssetLayoutError(
        "UFACTORY runtime assets were not found in a source checkout or installed wheel (`genesis-ufactory`)."
    )

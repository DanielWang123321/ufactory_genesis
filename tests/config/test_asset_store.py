"""Asset discovery and user cache tests for source checkouts and packaged wheels."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ufactory.config.assets import (
    AssetLayoutError,
    PackageAssetStore,
    RepositoryAssetStore,
    discover_asset_store,
)
from ufactory.robots.assembly import AssemblyError, compose_robot_urdf
from ufactory.robots.asset_root import (
    WHEEL_EXCLUDED_CAMERAS,
    default_urdf_cache_dir,
    default_user_cache_root,
)


def test_discover_asset_store_prefers_repository_checkout() -> None:
    store = discover_asset_store()
    assert isinstance(store, RepositoryAssetStore)
    assert (store.root / "pyproject.toml").is_file()
    assert store.assets_dir.is_dir()
    manifest = store.validate_manifest()
    assert manifest.get("schema_version") == 1


def test_repository_discover_matches_discover_asset_store() -> None:
    via_legacy = RepositoryAssetStore.discover()
    via_shared = discover_asset_store()
    assert isinstance(via_shared, RepositoryAssetStore)
    assert via_legacy.root == via_shared.root


def test_discover_asset_store_falls_back_to_package_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = RepositoryAssetStore.discover()
    bundled = tmp_path / "_bundled"
    shutil.copytree(repo.root / "assets" / "configs", bundled / "assets" / "configs")
    (bundled / "assets" / "manifest.json").write_text((repo.assets_dir / "manifest.json").read_text(encoding="utf-8"))

    monkeypatch.setattr(RepositoryAssetStore, "try_discover", classmethod(lambda cls, start=None: None))
    monkeypatch.setattr(PackageAssetStore, "try_discover", classmethod(lambda cls: PackageAssetStore(root=bundled)))

    store = discover_asset_store()
    assert isinstance(store, PackageAssetStore)
    assert store.root == bundled
    assert store.assets_dir == bundled / "assets"
    assert store.require("assets/configs/runtime/motion/default.yaml").is_file()
    with pytest.raises(AssetLayoutError, match="repository-relative"):
        store.require("../escape")
    with pytest.raises(AssetLayoutError, match="missing"):
        store.require("assets/does_not_exist.yaml")
    with pytest.raises(AssetLayoutError, match="source repository"):
        RepositoryAssetStore.discover()


def test_discover_asset_store_fails_closed_without_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RepositoryAssetStore, "try_discover", classmethod(lambda cls, start=None: None))
    monkeypatch.setattr(PackageAssetStore, "try_discover", classmethod(lambda cls: None))
    with pytest.raises(AssetLayoutError, match="not found"):
        discover_asset_store()
    with pytest.raises(AssetLayoutError, match="bundled package assets"):
        PackageAssetStore.discover()


def test_require_rejects_parent_and_absolute_paths() -> None:
    store = RepositoryAssetStore.discover()
    with pytest.raises(AssetLayoutError, match="repository-relative"):
        store.require("../pyproject.toml")
    with pytest.raises(AssetLayoutError, match="repository-relative"):
        store.require(Path("/tmp/secret"))


def test_default_user_cache_root_env_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UFACTORY_CACHE_DIR", str(tmp_path / "custom"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert default_user_cache_root() == tmp_path / "custom"
    assert default_urdf_cache_dir("composed") == tmp_path / "custom" / "urdf" / "composed"

    monkeypatch.delenv("UFACTORY_CACHE_DIR")
    assert default_user_cache_root() == tmp_path / "xdg" / "ufactory_genesis"
    assert default_urdf_cache_dir("calibrated") == tmp_path / "xdg" / "ufactory_genesis" / "urdf" / "calibrated"


def test_wheel_excluded_cameras_raise_clear_error(tmp_path: Path) -> None:
    repo = RepositoryAssetStore.discover()
    bundle = tmp_path / "bundle"
    shutil.copytree(repo.assets_dir / "urdf", bundle / "assets" / "urdf")
    for camera in WHEEL_EXCLUDED_CAMERAS:
        shutil.rmtree(bundle / "assets" / "urdf" / "cameras" / camera)
        with pytest.raises(AssemblyError, match="excluded from PyPI wheel distributions"):
            compose_robot_urdf("xarm6", "gripper_g2", accessory=camera, root=bundle, out_dir=tmp_path / "out")

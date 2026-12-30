"""Asset discovery and user cache tests for source checkouts and packaged wheels."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ufactory.config.assets import (
    AssetLayoutError,
    PackageAssetLocator,
    RepositoryAssetLocator,
    discover_asset_locator,
)
from ufactory.robots.assembly import AssemblyError, compose_robot_urdf
from ufactory.robots.asset_root import (
    WHEEL_EXCLUDED_CAMERAS,
    default_urdf_cache_dir,
    default_user_cache_root,
)


def test_discover_asset_locator_prefers_repository_checkout() -> None:
    locator = discover_asset_locator()
    assert isinstance(locator, RepositoryAssetLocator)
    assert (locator.root / "pyproject.toml").is_file()
    assert locator.assets_dir.is_dir()
    asset_index = locator.validate_index()
    assert asset_index.get("format_version") == 1


def test_repository_discover_matches_discover_asset_locator() -> None:
    via_legacy = RepositoryAssetLocator.discover()
    via_shared = discover_asset_locator()
    assert isinstance(via_shared, RepositoryAssetLocator)
    assert via_legacy.root == via_shared.root


def test_discover_asset_locator_falls_back_to_package_locator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo = RepositoryAssetLocator.discover()
    bundled = tmp_path / "_bundled"
    shutil.copytree(repo.root / "assets" / "configs", bundled / "assets" / "configs")
    (bundled / "assets" / "asset_index.json").write_text(
        (repo.assets_dir / "asset_index.json").read_text(encoding="utf-8")
    )

    monkeypatch.setattr(RepositoryAssetLocator, "try_discover", classmethod(lambda cls, start=None: None))
    monkeypatch.setattr(PackageAssetLocator, "try_discover", classmethod(lambda cls: PackageAssetLocator(root=bundled)))

    locator = discover_asset_locator()
    assert isinstance(locator, PackageAssetLocator)
    assert locator.root == bundled
    assert locator.assets_dir == bundled / "assets"
    assert locator.require("assets/configs/runtime/motion/default.yaml").is_file()
    with pytest.raises(AssetLayoutError, match="repository-relative"):
        locator.require("../escape")
    with pytest.raises(AssetLayoutError, match="missing"):
        locator.require("assets/does_not_exist.yaml")
    with pytest.raises(AssetLayoutError, match="source repository"):
        RepositoryAssetLocator.discover()


def test_discover_asset_locator_fails_closed_without_backends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(RepositoryAssetLocator, "try_discover", classmethod(lambda cls, start=None: None))
    monkeypatch.setattr(PackageAssetLocator, "try_discover", classmethod(lambda cls: None))
    with pytest.raises(AssetLayoutError, match="not found"):
        discover_asset_locator()
    with pytest.raises(AssetLayoutError, match="bundled package assets"):
        PackageAssetLocator.discover()


def test_require_rejects_parent_and_absolute_paths(tmp_path: Path) -> None:
    locator = RepositoryAssetLocator.discover()
    for bad in (
        "../pyproject.toml",
        Path("/tmp/secret"),
        "\\tmp\\secret",
        "C:\\secret.yaml",
        "C:relative_with_drive.yaml",
        "\\\\server\\share\\secret.yaml",
        "",
    ):
        with pytest.raises(AssetLayoutError, match="repository-relative"):
            locator.require(bad)

    # Symlink inside root pointing outside root must also be rejected.
    outside = tmp_path / "outside.yaml"
    outside.write_text("secret: true\n", encoding="utf-8")
    sandbox = tmp_path / "sandbox"
    (sandbox / "assets").mkdir(parents=True)
    escape_link = sandbox / "assets" / "escape.yaml"
    try:
        escape_link.symlink_to(outside)
    except OSError:
        return
    sandbox_locator = RepositoryAssetLocator(root=sandbox)
    with pytest.raises(AssetLayoutError, match="repository-relative"):
        sandbox_locator.require("assets/escape.yaml")


def test_default_user_cache_root_env_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("UFACTORY_CACHE_DIR", str(tmp_path / "custom"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert default_user_cache_root() == tmp_path / "custom"
    assert default_urdf_cache_dir("composed") == tmp_path / "custom" / "urdf" / "composed"

    monkeypatch.delenv("UFACTORY_CACHE_DIR")
    assert default_user_cache_root() == tmp_path / "xdg" / "ufactory_genesis"
    assert default_urdf_cache_dir("calibrated") == tmp_path / "xdg" / "ufactory_genesis" / "urdf" / "calibrated"


def test_wheel_excluded_cameras_raise_clear_error(tmp_path: Path) -> None:
    repo = RepositoryAssetLocator.discover()
    bundle = tmp_path / "bundle"
    shutil.copytree(repo.assets_dir / "urdf", bundle / "assets" / "urdf")
    for camera in WHEEL_EXCLUDED_CAMERAS:
        shutil.rmtree(bundle / "assets" / "urdf" / "cameras" / camera)
        with pytest.raises(AssemblyError, match="excluded from PyPI wheel distributions"):
            compose_robot_urdf("xarm6", "gripper_g2", accessory=camera, root=bundle, out_dir=tmp_path / "out")


def test_wheel_inside_host_project_prefers_bundled_assets_and_ignores_host_assets(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import ufactory.robots.asset_root as asset_root_mod
    from ufactory.config.loader import load_runtime_config

    repo = RepositoryAssetLocator.discover()

    # Host project has its own pyproject.toml and empty assets/ (even with a dummy asset_index.json).
    host_proj = tmp_path / "host_project"
    (host_proj / "assets").mkdir(parents=True)
    (host_proj / "pyproject.toml").write_text('[project]\nname = "host-project"\n', encoding="utf-8")
    (host_proj / "assets" / "asset_index.json").write_text(
        '{"format_version": 1, "required_paths": []}\n', encoding="utf-8"
    )

    # Simulated wheel unpacked under host_project/.venv/lib/python3.13/site-packages/ufactory/
    pkg_dir = host_proj / ".venv" / "lib" / "python3.13" / "site-packages" / "ufactory"
    fake_asset_root_file = pkg_dir / "robots" / "asset_root.py"
    fake_asset_root_file.parent.mkdir(parents=True)
    fake_asset_root_file.write_text("# stub\n", encoding="utf-8")

    bundled = pkg_dir / "_bundled"
    shutil.copytree(repo.assets_dir / "configs", bundled / "assets" / "configs")
    shutil.copytree(repo.assets_dir / "urdf", bundled / "assets" / "urdf")
    (bundled / "assets" / "asset_index.json").write_text(
        (repo.assets_dir / "asset_index.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    monkeypatch.setattr(asset_root_mod, "__file__", str(fake_asset_root_file))

    assert asset_root_mod.find_bundled_asset_root() == bundled
    assert asset_root_mod.find_repository_root() is None
    assert asset_root_mod.discover_asset_root() == bundled

    locator = discover_asset_locator()
    assert isinstance(locator, PackageAssetLocator)
    assert locator.root == bundled
    cfg = load_runtime_config("xarm6")
    assert cfg.robot.key == "xarm6_1305"

    # Explicit start pointing at the real source checkout still discovers RepositoryAssetLocator.
    explicit_locator = discover_asset_locator(start=repo.root / "ufactory")
    assert isinstance(explicit_locator, RepositoryAssetLocator)
    assert explicit_locator.root == repo.root

    # Even if _bundled is removed from site-packages, discovery must NOT hijack host_project/assets.
    shutil.rmtree(bundled)
    assert asset_root_mod.find_bundled_asset_root() is None
    assert asset_root_mod.find_repository_root() is None
    with pytest.raises(AssetLayoutError, match="not found"):
        discover_asset_locator()

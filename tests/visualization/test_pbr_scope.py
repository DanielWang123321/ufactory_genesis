"""Deterministic tests for the scoped PBR patch lifecycle."""

from __future__ import annotations

import threading

import pytest

import ufactory.visualization.glb as glb


@pytest.fixture(autouse=True)
def clean_patch_state(monkeypatch):
    monkeypatch.setattr(glb, "_REFCOUNT", 0)
    monkeypatch.setattr(glb, "_ORIGINALS", {})
    glb._queue().clear()


def test_nested_scope_installs_once_and_restores_after_outer_exit(monkeypatch):
    events: list[str] = []
    monkeypatch.setattr(glb, "require_genesis_version", lambda: None)
    monkeypatch.setattr(glb, "_install_patch", lambda: events.append("install"))
    monkeypatch.setattr(glb, "_restore_patch", lambda: events.append("restore"))

    with glb.glb_pbr_surfaces():
        glb._queue().append("outer")
        with glb.glb_pbr_surfaces():
            glb._queue().append("inner")
        assert glb._REFCOUNT == 1
        assert glb._queue() == []
    assert events == ["install", "restore"]
    assert glb._REFCOUNT == 0


def test_exception_restores_and_clears_material_queue(monkeypatch):
    restored: list[bool] = []
    monkeypatch.setattr(glb, "require_genesis_version", lambda: None)
    monkeypatch.setattr(glb, "_install_patch", lambda: None)
    monkeypatch.setattr(glb, "_restore_patch", lambda: restored.append(True))

    with pytest.raises(ValueError, match="load failed"):
        with glb.glb_pbr_surfaces():
            glb._queue().append(object())
            raise ValueError("load failed")
    assert restored == [True]
    assert glb._queue() == []


def test_incompatible_hook_fails_before_any_global_patch(monkeypatch):
    gs = pytest.importorskip("genesis")
    gltf_utils = pytest.importorskip("genesis.utils.gltf")

    original_parse = gltf_utils.parse_mesh_glb
    original_from_trimesh = gs.Mesh.__dict__["from_trimesh"]
    monkeypatch.setattr(glb, "require_genesis_version", lambda: None)

    def _reject(*_args):
        raise RuntimeError("future PBR hook is incompatible")

    monkeypatch.setattr(glb, "require_pbr_hooks", _reject)

    with pytest.raises(RuntimeError, match="future PBR hook"):
        with glb.glb_pbr_surfaces():
            pytest.fail("incompatible hook must fail before entering the scope")

    assert gltf_utils.parse_mesh_glb is original_parse
    assert gs.Mesh.__dict__["from_trimesh"] is original_from_trimesh
    assert glb._ORIGINALS == {}
    assert glb._REFCOUNT == 0


def test_concurrent_scopes_share_patch_but_have_thread_local_queues(monkeypatch):
    events: list[str] = []
    barrier = threading.Barrier(2)
    observed: list[tuple[str, ...]] = []
    monkeypatch.setattr(glb, "require_genesis_version", lambda: None)
    monkeypatch.setattr(glb, "_install_patch", lambda: events.append("install"))
    monkeypatch.setattr(glb, "_restore_patch", lambda: events.append("restore"))

    def worker(name: str) -> None:
        with glb.glb_pbr_surfaces():
            glb._queue().append(name)
            barrier.wait()
            observed.append(tuple(glb._queue()))

    threads = [threading.Thread(target=worker, args=(name,)) for name in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=2.0)
        assert not thread.is_alive()

    assert sorted(observed) == [("a",), ("b",)]
    assert events == ["install", "restore"]


def test_glb_pbr_surfaces_patches_and_restores_parse_and_from_trimesh(monkeypatch):
    gs = pytest.importorskip("genesis")
    import genesis.utils.gltf as gltf_utils

    original_parse = gltf_utils.parse_mesh_glb
    original_from_trimesh = gs.Mesh.__dict__["from_trimesh"]

    monkeypatch.setattr(glb, "require_genesis_version", lambda: None)
    monkeypatch.setattr(glb, "require_pbr_hooks", lambda *_args: None)

    with glb.glb_pbr_surfaces():
        assert gltf_utils.parse_mesh_glb is not original_parse
        assert gs.Mesh.__dict__["from_trimesh"] is not original_from_trimesh

    assert gltf_utils.parse_mesh_glb is original_parse
    assert gs.Mesh.__dict__["from_trimesh"] is original_from_trimesh


def test_glb_pbr_surfaces_parse_and_from_trimesh_queue(monkeypatch):
    from types import SimpleNamespace

    gs = pytest.importorskip("genesis")
    gltf_utils = pytest.importorskip("genesis.utils.gltf")

    class _FakeSurface:
        def __init__(self, name: str, double_sided: bool | None):
            self.name = name
            self.double_sided = double_sided

        def model_copy(self, *, deep: bool = False):
            assert deep is True
            return _FakeSurface(self.name, self.double_sided)

    fake_meshes = [
        SimpleNamespace(surface=_FakeSurface("part_a", None)),
        SimpleNamespace(surface=_FakeSurface("part_b", False)),
    ]
    received: list[tuple[object, object]] = []

    def _fake_parse(*_args):
        return fake_meshes

    @classmethod  # type: ignore[misc]
    def _fake_from_trimesh(cls, mesh, *, metadata=None, surface=None, **_kwargs):
        del cls, mesh
        received.append((metadata, surface))
        return surface

    monkeypatch.setattr(gltf_utils, "parse_mesh_glb", _fake_parse)
    monkeypatch.setattr(gs.Mesh, "from_trimesh", _fake_from_trimesh)
    monkeypatch.setattr(glb, "require_genesis_version", lambda: None)
    monkeypatch.setattr(glb, "require_pbr_hooks", lambda *_args: None)

    with glb.glb_pbr_surfaces():
        gltf_utils.parse_mesh_glb("a.glb", True, 1.0, True, None)
        assert len(glb._queue()) == 2
        assert glb._queue()[0].double_sided is True
        assert glb._queue()[1].double_sided is False

        s0 = gs.Mesh.from_trimesh(object(), metadata={"mesh_path": "part.glb"}, surface="fallback")
        assert s0.name == "part_a" and s0.double_sided is True
        s_stl = gs.Mesh.from_trimesh(object(), metadata={"mesh_path": "part.stl"}, surface="fallback")
        assert s_stl == "fallback" and len(glb._queue()) == 1
        s1 = gs.Mesh.from_trimesh(object(), metadata={"mesh_path": "part.gltf"}, surface="fallback")
        assert s1.name == "part_b" and s1.double_sided is False
        assert len(glb._queue()) == 0

    assert gltf_utils.parse_mesh_glb is _fake_parse
    assert len(received) == 3

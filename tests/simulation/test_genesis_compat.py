"""Version and private-hook contract tests for the Genesis 1.6.0 baseline."""

from __future__ import annotations

import math
import sys
import warnings
from dataclasses import replace
from types import SimpleNamespace

import pytest

import ufactory.simulation.compat as compat


@pytest.fixture(autouse=True)
def reset_unvalidated_warning(monkeypatch):
    monkeypatch.setattr(compat, "_WARNED_UNVALIDATED", False)


def test_version_below_minimum_is_rejected(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.4.1")

    with pytest.raises(compat.GenesisCompatibilityError, match=r"Genesis>=1\.4\.2 is required"):
        compat.require_genesis_version()


def test_validated_version_is_accepted_without_warning(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.6.0")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert compat.require_genesis_version() == compat.VALIDATED_GENESIS_VERSION
    assert caught == []


def test_older_version_is_rejected(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.3.3")

    with pytest.raises(compat.GenesisCompatibilityError, match=r"Genesis>=1\.4\.2 is required"):
        compat.require_genesis_version()


@pytest.mark.parametrize(
    "version",
    [
        "1.4.2",
        "1.4.3",
        "1.4.4",
        "1.4.5",
        "1.4.6",
        "1.4.7",
        "1.5.0",
        "1.5.0.post1",
        "1.5.1",
        "1.5.1.post1",
        "1.6.0.post1",
        "2.0.0",
    ],
)
def test_unvalidated_supported_version_warns_only_once(monkeypatch, version: str):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: version)

    with pytest.warns(RuntimeWarning, match="only 1.6.0 is the project's reference baseline") as caught:
        assert compat.require_genesis_version() == compat.Version(version)
        assert compat.require_genesis_version() == compat.Version(version)
    assert len(caught) == 1


def test_core_dependencies_enforce_genesis_minimum_without_upper_bound():
    import tomllib
    from pathlib import Path

    from packaging.requirements import Requirement

    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text(encoding="utf-8"))
    core_reqs = [Requirement(r) for r in pyproject["project"]["dependencies"]]
    (genesis,) = [r for r in core_reqs if r.name == "genesis-world"]
    assert not any(r.name in {"torch", "pin", "coal"} for r in core_reqs)
    assert "sim" not in pyproject["project"]["optional-dependencies"]
    assert "dynamics" not in pyproject["project"]["optional-dependencies"]
    assert genesis.specifier.contains(compat.VALIDATED_GENESIS_VERSION)
    assert genesis.specifier.contains(compat.MIN_GENESIS_VERSION)
    assert genesis.specifier.contains("1.5.0.post1")
    assert genesis.specifier.contains("2.0.0")
    assert not genesis.specifier.contains("1.4.1")


def test_unvalidated_version_with_complete_capabilities_passes_and_warns(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.4.7")
    gs = pytest.importorskip("genesis")

    with pytest.warns(RuntimeWarning, match="only 1.6.0 is the project's reference baseline") as caught:
        assert compat.require_genesis_capabilities(gs, pbr=True, deferred_viewer=True) is gs
    assert len(caught) == 1


def test_invalid_version_is_rejected(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "not-a-version")

    with pytest.raises(compat.GenesisCompatibilityError, match="Cannot parse"):
        compat.require_genesis_version()


# Stand-ins for SupportField._func_direction_cell: only their source text matters to the guard.
def _direction_cell_modulo_wrap(theta, support_res):  # Genesis 1.4.4 style
    i = int(math.floor((theta + math.pi) / math.pi / 2 * support_res)) % support_res
    return i


def _direction_cell_upper_wrap_only(theta, support_res):  # Genesis 1.4.5+ underflow style
    i = int(math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i >= support_res:
        i = i - support_res
    return i


def _direction_cell_both_wraps(theta, support_res):  # upstream-fixed style
    i = int(math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i >= support_res:
        i = i - support_res
    if i < 0:
        i = i + support_res
    return i


def _direction_cell_elif_lower_wrap(theta, support_res):  # Genesis 1.5.1 elif style
    i = int(math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i >= support_res:
        i = i - support_res
    elif i < 0:
        i = i + support_res
    return i


def _direction_cell_i_theta_elif_lower_wrap(theta, support_res):  # Genesis 1.6.0+ i_theta style
    i_theta = int(math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i_theta >= support_res:
        i_theta = i_theta - support_res
    elif i_theta < 0:
        i_theta = i_theta + support_res
    return i_theta


def _direction_cell_i_theta_upper_wrap_only(theta, support_res):  # Hypothetical 1.6.0+ regression
    i_theta = int(math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i_theta >= support_res:
        i_theta = i_theta - support_res
    return i_theta


def _direction_cell_commented_lower_wrap(theta, support_res):  # Commented-out lower wrap must still be rejected
    i_theta = int(math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i_theta >= support_res:
        i_theta = i_theta - support_res
    # elif i_theta < 0:
    #     i_theta = i_theta + support_res
    return i_theta


def _direction_cell_docstring_lower_wrap(theta, support_res):
    """Previously used elif i_theta < 0: for lower wrap."""
    i_theta = int(math.floor((theta + math.pi) / math.pi / 2 * support_res))
    if i_theta >= support_res:
        i_theta = i_theta - support_res
    return i_theta


def _direction_cell_commented_upper_wrap_with_modulo(theta, support_res):
    # Legacy code once used: if bogus >= support_res:
    i_theta = int(math.floor((theta + math.pi) / math.pi / 2 * support_res)) % support_res
    return i_theta


@pytest.mark.parametrize(("backend", "precision"), [("gpu", "32"), ("cpu", "64"), ("cpu", "32")])
def test_gpu_fp64_guard_ignores_fp32_and_cpu(backend: str, precision: str):
    broken = SimpleNamespace(_func_direction_cell=123)
    compat.require_gpu_fp64_support(backend, precision, support_field=broken)


@pytest.mark.parametrize(
    "func",
    [
        _direction_cell_modulo_wrap,
        _direction_cell_both_wraps,
        _direction_cell_elif_lower_wrap,
        _direction_cell_i_theta_elif_lower_wrap,
        _direction_cell_commented_upper_wrap_with_modulo,
    ],
)
def test_gpu_fp64_guard_allows_modulo_wrap_and_restored_lower_wrap(func):
    module = SimpleNamespace(_func_direction_cell=func)
    compat.require_gpu_fp64_support("gpu", "64", support_field=module)


def test_gpu_fp64_guard_allows_missing_function():
    compat.require_gpu_fp64_support("gpu", "64", support_field=SimpleNamespace())


@pytest.mark.parametrize(
    "func",
    [
        _direction_cell_upper_wrap_only,
        _direction_cell_i_theta_upper_wrap_only,
        _direction_cell_commented_lower_wrap,
        _direction_cell_docstring_lower_wrap,
    ],
)
def test_gpu_fp64_guard_rejects_unpatched_underflow_without_mutating_module(func):
    module = SimpleNamespace(_func_direction_cell=func)

    with pytest.raises(compat.GenesisCompatibilityError, match=r"precision='32'.*backend='cpu'"):
        compat.require_gpu_fp64_support("gpu", "64", support_field=module)
    assert module._func_direction_cell is func


def test_gpu_fp64_guard_matches_installed_genesis():
    pytest.importorskip("genesis")
    support_field = pytest.importorskip("genesis.engine.solvers.rigid.collider.support_field")
    if getattr(support_field, "_func_direction_cell", None) is None:
        pytest.skip("installed Genesis has no SupportField._func_direction_cell")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version >= compat.Version("1.5.1"):
        compat.require_gpu_fp64_support("gpu", "64", support_field=support_field)
    elif compat.Version("1.4.5") <= version <= compat.Version("1.5.0"):
        with pytest.raises(compat.GenesisCompatibilityError, match=r"precision='32'"):
            compat.require_gpu_fp64_support("gpu", "64", support_field=support_field)
        compat.require_gpu_fp64_support("gpu", "32", support_field=support_field)
        compat.require_gpu_fp64_support("cpu", "64", support_field=support_field)
    else:
        pytest.skip(f"no fixed expectation for Genesis {version}")


def test_runtime_manager_surfaces_gpu_fp64_compatibility_error(monkeypatch):
    from ufactory.config import load_runtime_config
    from ufactory.simulation import GenesisRuntimeManager

    sf = SimpleNamespace(_func_direction_cell=_direction_cell_upper_wrap_only)
    collider = SimpleNamespace(support_field=sf)
    rigid = SimpleNamespace(collider=collider)
    solvers = SimpleNamespace(rigid=rigid)
    engine = SimpleNamespace(solvers=solvers)
    fake_gs = SimpleNamespace(
        engine=engine,
        cpu=object(),
        gpu=object(),
        init=lambda **_kwargs: pytest.fail("gs.init should not be called"),
    )
    for name, mod in (
        ("genesis", fake_gs),
        ("genesis.engine", engine),
        ("genesis.engine.solvers", solvers),
        ("genesis.engine.solvers.rigid", rigid),
        ("genesis.engine.solvers.rigid.collider", collider),
        ("genesis.engine.solvers.rigid.collider.support_field", sf),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(compat, "require_genesis_runtime", lambda: fake_gs)

    sim_cfg = replace(load_runtime_config("xarm6").simulation, backend="gpu", precision="64")
    with pytest.raises(compat.GenesisCompatibilityError, match=r"precision='32'"):
        with GenesisRuntimeManager(sim_cfg):
            pass


def test_mesh_decimate_patch_skips_simplify_when_process_drops_faces_below_target():
    import numpy as np

    class _FakeTrimesh:
        def __init__(self, n_faces: int, n_after_process: int) -> None:
            self.vertices = np.zeros((10, 3))
            self.faces = np.zeros((n_faces, 3), dtype=int)
            self._n_after = n_after_process
            self.process_calls = 0

        def process(self, validate: bool = False) -> None:
            assert validate is True
            self.process_calls += 1
            self.faces = np.zeros((self._n_after, 3), dtype=int)

    class _FakeMesh:
        def __init__(self, tmesh: _FakeTrimesh) -> None:
            self._mesh = tmesh
            self.simplify_called = False
            self.visuals_cleared = False

        def clear_visuals(self) -> None:
            self.visuals_cleared = True

        def decimate(self, decimate_face_num: int, decimate_aggressiveness: int) -> None:
            if self._mesh.vertices.shape[0] > 3 and len(self._mesh.faces) > decimate_face_num:
                self._mesh.process(validate=True)
                if len(self._mesh.faces) <= decimate_face_num:
                    raise ValueError(f"target_count must be less than the number of faces {len(self._mesh.faces)}")
                self.simplify_called = True
            self.clear_visuals()

    assert compat.patch_mesh_decimate(_FakeMesh) is True
    assert compat.patch_mesh_decimate(_FakeMesh) is False

    # Case 1: 504 faces drop to 499 after process(validate=True) -> skips simplify, clears visuals, does not raise.
    m1 = _FakeMesh(_FakeTrimesh(504, 499))
    m1.decimate(500, 2)
    assert len(m1._mesh.faces) == 499
    assert m1._mesh.process_calls == 1
    assert m1.simplify_called is False
    assert m1.visuals_cleared is True

    # Case 2: 504 faces drop to 503 after process(validate=True) -> still simplifies.
    m2 = _FakeMesh(_FakeTrimesh(504, 503))
    m2.decimate(500, 2)
    assert len(m2._mesh.faces) == 503
    assert m2.simplify_called is True
    assert m2.visuals_cleared is True


@pytest.mark.parametrize(("version", "expected_patch"), [("1.4.7", True), ("1.5.0", False), ("1.6.0", False)])
def test_require_genesis_runtime_gates_mesh_decimate_patch_by_version(monkeypatch, version: str, expected_patch: bool):
    pytest.importorskip("genesis")
    called: list[object] = []
    monkeypatch.setattr(compat.metadata, "version", lambda _name: version)
    monkeypatch.setattr(compat, "patch_mesh_decimate", lambda cls: called.append(cls) or True)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        compat.require_genesis_runtime()
    assert bool(called) is expected_patch


def _parse_mesh_glb(path, group_by_material, scale, is_mesh_zup, surface):
    return path, group_by_material, scale, is_mesh_zup, surface


def _surface_uvs_to_trimesh_visual(surface, uvs=None, n_verts=None):
    return surface, uvs, n_verts


class _CompatibleMesh:
    @classmethod
    def from_trimesh(
        cls,
        mesh,
        scale=None,
        convexify=False,
        decimate=False,
        decimate_face_num=500,
        decimate_aggressiveness=2,
        metadata=None,
        surface=None,
        is_mesh_zup=True,
    ):
        return (
            cls,
            mesh,
            scale,
            convexify,
            decimate,
            decimate_face_num,
            decimate_aggressiveness,
            metadata,
            surface,
            is_mesh_zup,
        )


def test_pbr_hook_contract_accepts_required_signatures(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.5.0")
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=_parse_mesh_glb)
    mesh = SimpleNamespace(surface_uvs_to_trimesh_visual=_surface_uvs_to_trimesh_visual)

    with pytest.warns(RuntimeWarning, match="only 1.6.0"):
        compat.require_pbr_hooks(gs, gltf, mesh)


def test_pbr_hook_contract_requires_surface_visual_below_1_5_1(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.5.0")
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=_parse_mesh_glb)

    with pytest.warns(RuntimeWarning, match="only 1.6.0"):
        with pytest.raises(compat.GenesisCompatibilityError, match="surface_uvs_to_trimesh_visual"):
            compat.require_pbr_hooks(gs, gltf, SimpleNamespace())


@pytest.mark.parametrize(("version", "expects_warning"), [("1.5.1", True), ("1.6.0", False)])
def test_pbr_hook_contract_skips_surface_visual_hook_on_genesis_1_5_1_plus(
    monkeypatch, version: str, expects_warning: bool
):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: version)
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=_parse_mesh_glb)

    if expects_warning:
        with pytest.warns(RuntimeWarning, match="only 1.6.0"):
            compat.require_pbr_hooks(gs, gltf, SimpleNamespace())
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compat.require_pbr_hooks(gs, gltf, SimpleNamespace())
        assert caught == []


def test_pbr_hook_contract_rejects_changed_signature_before_patch(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.4.4")
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=lambda path: path)
    mesh = SimpleNamespace(surface_uvs_to_trimesh_visual=_surface_uvs_to_trimesh_visual)

    with pytest.warns(RuntimeWarning):
        with pytest.raises(compat.GenesisCompatibilityError, match="missing parameters"):
            compat.require_pbr_hooks(gs, gltf, mesh)


@pytest.mark.parametrize("style", ["legacy", "v1_5_1"])
def test_present_hold_hook_contract_accepts_required_methods(monkeypatch, style: str):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.6.0")

    class _ViewerLegacy:
        def _render(self, camera_node=None, renderer=None, normal=False):
            return ()

        def flip(self):
            return None

        def on_resize(self, width, height):
            return None

        def set_visible(self, visible=True):
            return None

        def activate(self):
            return None

    class _Viewer151:
        def _render(self, renderer, request=None):
            return ()

        def flip(self):
            return None

        def on_resize(self, width, height):
            return None

        def set_visible(self, visible=True):
            return None

        def activate(self):
            return None

    class _Renderer:
        def render(self, scene, flags, seg_node_map=None, *, is_first_pass=True, force_skip_shadows=False):
            return ()

    viewer_cls = _ViewerLegacy if style == "legacy" else _Viewer151
    monkeypatch.setitem(sys.modules, "genesis.ext.pyrender.viewer", SimpleNamespace(Viewer=viewer_cls))
    monkeypatch.setitem(sys.modules, "genesis.ext.pyrender.renderer", SimpleNamespace(Renderer=_Renderer))

    compat.require_present_hold_hooks()


def test_present_hold_hook_contract_rejects_unknown_render_signature(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.6.0")

    class _Viewer:
        def _render(self, bogus=None):
            return ()

        def flip(self):
            return None

        def on_resize(self, width, height):
            return None

        def set_visible(self, visible=True):
            return None

        def activate(self):
            return None

    class _Renderer:
        def render(self, scene, flags, seg_node_map=None, *, is_first_pass=True):
            return ()

    monkeypatch.setitem(sys.modules, "genesis.ext.pyrender.viewer", SimpleNamespace(Viewer=_Viewer))
    monkeypatch.setitem(sys.modules, "genesis.ext.pyrender.renderer", SimpleNamespace(Renderer=_Renderer))

    with pytest.raises(compat.GenesisCompatibilityError, match="Viewer._render"):
        compat.require_present_hold_hooks()


def test_present_hold_hook_contract_rejects_missing_refresh(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.6.0")

    class _Viewer:
        def _render(self, renderer, request=None):
            return ()

        def on_resize(self, width, height):
            return None

        def set_visible(self, visible=True):
            return None

        def activate(self):
            return None

    class _Renderer:
        def render(self, scene, flags, seg_node_map=None, *, is_first_pass=True, force_skip_shadows=False):
            return ()

    monkeypatch.setitem(sys.modules, "genesis.ext.pyrender.viewer", SimpleNamespace(Viewer=_Viewer))
    monkeypatch.setitem(sys.modules, "genesis.ext.pyrender.renderer", SimpleNamespace(Renderer=_Renderer))

    with pytest.raises(compat.GenesisCompatibilityError, match="flip"):
        compat.require_present_hold_hooks()


def test_viewer_contract_rejects_missing_private_registry(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.6.0")

    with pytest.raises(compat.GenesisCompatibilityError, match="_scene_registry"):
        compat.load_deferred_viewer_api(SimpleNamespace())


def test_forward_kinematics_calls_solver_query():
    calls = []
    solver = SimpleNamespace(
        forward_kinematics_query=lambda robot, qpos, envs_idx=None: (
            calls.append((robot, qpos, envs_idx)) or ("pos", "quat")
        )
    )
    robot = SimpleNamespace(solver=solver)
    result = compat.forward_kinematics(robot, "dummy_qpos", envs_idx=0)
    assert result == ("pos", "quat")
    assert calls == [(robot, "dummy_qpos", 0)]


def test_forward_kinematics_missing_solver_raises():
    robot = SimpleNamespace(solver=None, _solver=None)
    with pytest.raises(compat.GenesisCompatibilityError, match="Robot has no solver"):
        compat.forward_kinematics(robot, "dummy_qpos")


def test_installed_genesis_matches_runtime_and_hook_contracts():
    gs = pytest.importorskip("genesis")
    gltf_utils = pytest.importorskip("genesis.utils.gltf")
    mesh_utils = pytest.importorskip("genesis.utils.mesh")
    try:
        version = compat.require_genesis_version()
    except compat.GenesisCompatibilityError as exc:
        pytest.skip(f"genesis-world metadata unavailable: {exc}")
    if version != compat.VALIDATED_GENESIS_VERSION:
        pytest.skip(
            f"the full installed-contract assertion targets the reference {compat.VALIDATED_GENESIS_VERSION} baseline"
        )

    assert compat.require_genesis_runtime(gs) is gs
    compat.require_pbr_hooks(gs, gltf_utils, mesh_utils)
    compat.require_present_hold_hooks()
    viewer = compat.load_deferred_viewer_api(gs)
    assert viewer.default_aspect_ratio > 0.0
    assert viewer.default_height_ratio > 0.0


def test_start_deferred_viewer_resolves_options_from_scene_options(monkeypatch):
    pytest.importorskip("genesis")
    from ufactory.visualization.viewer import start_deferred_viewer

    viewer_options = SimpleNamespace(res=(800, 600), run_in_thread=True, realtime_factor=1.0, refresh_rate=60)
    built = False

    class DummyViewer:
        def __init__(self, opts, ctx):
            self.opts = opts
            self.lock = "dummy_lock"

        def build(self, scene):
            nonlocal built
            built = True

    monkeypatch.setattr("ufactory.visualization.viewer.install_present_hold", lambda: None)
    monkeypatch.setattr(
        "ufactory.visualization.viewer.load_deferred_viewer_api",
        lambda gs: SimpleNamespace(viewer_type=DummyViewer, default_aspect_ratio=1.33, default_height_ratio=0.8),
    )
    visualizer = SimpleNamespace(viewer=None, _context="dummy_ctx", reset=lambda: None)
    scene = SimpleNamespace(visualizer=visualizer, options=SimpleNamespace(viewer=viewer_options))

    start_deferred_viewer(scene)
    assert built is True
    assert visualizer.viewer_lock == "dummy_lock"


def test_start_deferred_viewer_primes_visual_states_before_build(monkeypatch):
    pytest.importorskip("genesis")
    from ufactory.visualization.viewer import start_deferred_viewer

    calls: list[str] = []

    class DummyContext:
        def update(self, *, force_render: bool = False):
            calls.append(f"prime:force_render={force_render}")

    class DummyViewer:
        def __init__(self, opts, ctx):
            self.lock = "dummy_lock"

        def build(self, scene):
            calls.append("build")

    monkeypatch.setattr("ufactory.visualization.viewer.install_present_hold", lambda: None)
    monkeypatch.setattr(
        "ufactory.visualization.viewer.load_deferred_viewer_api",
        lambda gs: SimpleNamespace(viewer_type=DummyViewer, default_aspect_ratio=1.33, default_height_ratio=0.8),
    )
    viewer_options = SimpleNamespace(res=(800, 600), run_in_thread=True, realtime_factor=1.0, refresh_rate=60)
    visualizer = SimpleNamespace(viewer=None, _context=DummyContext(), reset=lambda: calls.append("reset"))
    scene = SimpleNamespace(visualizer=visualizer, options=SimpleNamespace(viewer=viewer_options))

    start_deferred_viewer(scene)

    # reset() 不再由 start_deferred_viewer 显式调用，
    # 已由 viewer.build() → visualizer.build() 内部完成。
    assert calls == ["prime:force_render=True", "build"]


def test_start_deferred_viewer_primes_visual_states_for_genesis_1_5_1(monkeypatch):
    pytest.importorskip("genesis")
    from ufactory.visualization.viewer import start_deferred_viewer

    calls: list[str] = []

    class DummyContext:
        def reset(self):
            calls.append("reset")

        def update(self):
            calls.append("update")

    class DummyViewer:
        def __init__(self, opts, ctx):
            self.lock = "dummy_lock"

        def build(self, scene):
            calls.append("build")

    monkeypatch.setattr("ufactory.visualization.viewer.install_present_hold", lambda: None)
    monkeypatch.setattr(
        "ufactory.visualization.viewer.load_deferred_viewer_api",
        lambda gs: SimpleNamespace(viewer_type=DummyViewer, default_aspect_ratio=1.33, default_height_ratio=0.8),
    )
    viewer_options = SimpleNamespace(res=(800, 600), run_in_thread=True, realtime_factor=1.0, refresh_rate=60)
    visualizer = SimpleNamespace(viewer=None, _context=DummyContext(), reset=lambda: calls.append("vis_reset"))
    scene = SimpleNamespace(visualizer=visualizer, options=SimpleNamespace(viewer=viewer_options))

    start_deferred_viewer(scene)

    assert calls == ["reset", "update", "build"]


def test_start_deferred_viewer_falls_back_from_zero_display_size(monkeypatch):
    gs = pytest.importorskip("genesis")
    from ufactory.visualization.viewer import start_deferred_viewer

    class DummyViewer:
        def __init__(self, opts, ctx):
            self.lock = "dummy_lock"

        def build(self, scene):
            pass

    monkeypatch.setattr("ufactory.visualization.viewer.install_present_hold", lambda: None)
    monkeypatch.setattr(
        "ufactory.visualization.viewer.load_deferred_viewer_api",
        lambda _gs: SimpleNamespace(viewer_type=DummyViewer, default_aspect_ratio=0.75, default_height_ratio=0.5),
    )
    monkeypatch.setattr(gs.utils, "try_get_display_size", lambda: (0, 0, 1.0))
    viewer_options = SimpleNamespace(res=None, run_in_thread=True, realtime_factor=1.0, refresh_rate=60)
    visualizer = SimpleNamespace(viewer=None, _context=None, reset=lambda: None)
    scene = SimpleNamespace(visualizer=visualizer, options=SimpleNamespace(viewer=viewer_options))

    start_deferred_viewer(scene)

    assert viewer_options.res == (640, 480)


def test_start_deferred_viewer_disables_update_on_setters_for_kinematic_mirror(monkeypatch):
    pytest.importorskip("genesis")
    from ufactory.visualization.viewer import start_deferred_viewer

    class DummyViewer:
        def __init__(self, opts, ctx):
            self.lock = "dummy_lock"

        def build(self, scene):
            pass

    monkeypatch.setattr("ufactory.visualization.viewer.install_present_hold", lambda: None)
    monkeypatch.setattr(
        "ufactory.visualization.viewer.load_deferred_viewer_api",
        lambda _gs: SimpleNamespace(viewer_type=DummyViewer, default_aspect_ratio=0.75, default_height_ratio=0.5),
    )
    viewer_options = SimpleNamespace(
        res=(800, 600),
        run_in_thread=True,
        realtime_factor=1.0,
        refresh_rate=60,
        update_on_setters=True,
    )
    visualizer = SimpleNamespace(viewer=None, _context=None, reset=lambda: None)
    scene = SimpleNamespace(visualizer=visualizer, options=SimpleNamespace(viewer=viewer_options))

    start_deferred_viewer(scene, kinematic_mirror=True)

    assert viewer_options.realtime_factor is None
    assert viewer_options.refresh_rate == 15
    assert viewer_options.update_on_setters is False


@pytest.mark.gpu
def test_gpu_fp64_convex_contact_supported_on_genesis_1_5_1():
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.5.1"):
        pytest.skip(f"Genesis>=1.5.1 required for CUDA FP64; found {version}")

    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager.for_backend("gpu", precision="64", require_gpu_device=True):
        scene = gs.Scene(show_viewer=False)
        box = scene.add_entity(gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.1)))
        scene.add_entity(gs.morphs.Plane())
        scene.build()
        for _ in range(50):
            scene.step()
        z = float(box.get_pos()[2])
        assert 0.02 < z < 0.03


@pytest.mark.gpu
def test_dynamic_performance_mode_switch_in_same_process_on_genesis_1_5_1():
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.5.1"):
        pytest.skip(f"Genesis>=1.5.1 required for dynamic performance_mode switching; found {version}")

    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager.for_backend("gpu", performance_mode=False, require_gpu_device=True):
        assert gs.use_ndarray is True
    with GenesisRuntimeManager.for_backend("gpu", performance_mode=True, require_gpu_device=True):
        assert gs.use_ndarray is False


def test_diffuse_surface_and_opacity_modes_on_genesis_1_6_0():
    gs = pytest.importorskip("genesis")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.6.0"):
        pytest.skip(f"Genesis>=1.6.0 required for DiffuseSurface and OPACITY_MODE; found {version}")

    assert issubclass(gs.surfaces.Rough, gs.surfaces.DiffuseSurface)
    assert gs.OPACITY_MODE.OPAQUE == "opaque"
    assert gs.OPACITY_MODE.TRANSPARENT == "transparent"
    opaque_rough = gs.surfaces.Rough(diffuse_texture=gs.textures.ColorTexture(color=(0.2, 0.3, 0.4)))
    assert opaque_rough.opacity_mode == gs.OPACITY_MODE.OPAQUE
    default_surf = gs.surfaces.Default(double_sided=True)
    assert default_surf.opacity_mode is None
    forced_opaque = gs.surfaces.Rough(
        diffuse_texture=gs.textures.ColorTexture(color=(0.2, 0.3, 0.4)),
        opacity="opaque",
    )
    assert forced_opaque.opacity_mode == gs.OPACITY_MODE.OPAQUE


@pytest.mark.gpu
def test_get_contacts_envs_idx_and_weld_partial_reset_on_genesis_1_6_0():
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.6.0"):
        pytest.skip(f"Genesis>=1.6.0 required for get_contacts(envs_idx) and weld partial reset; found {version}")

    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene = gs.Scene(show_viewer=False, sim_options=gs.options.SimOptions(dt=0.01, substeps=2))
        plane = scene.add_entity(gs.morphs.Plane())
        box_a = scene.add_entity(gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.025)))
        box_b = scene.add_entity(gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.075)))
        scene.build(n_envs=3)
        # Differentiate environments: env 0 grounded at x=0.0, env 1 airborne, env 2 grounded at x=0.5.
        box_a.set_pos(torch.tensor([[0.25, 0.0, 1.0]], device=gs.device), envs_idx=[1], zero_velocity=True)
        box_b.set_pos(torch.tensor([[0.25, 0.0, 1.5]], device=gs.device), envs_idx=[1], zero_velocity=True)
        box_a.set_pos(torch.tensor([[0.5, 0.0, 0.025]], device=gs.device), envs_idx=[2], zero_velocity=True)
        box_b.set_pos(torch.tensor([[0.5, 0.0, 0.075]], device=gs.device), envs_idx=[2], zero_velocity=True)
        for _ in range(5):
            scene.step()

        c_rev = box_a.get_contacts(with_entity=plane, envs_idx=[2, 1, 0])
        assert c_rev is not None and c_rev["link_a"].shape[0] == 3
        assert c_rev["valid_mask"].any(dim=-1).tolist() == [True, False, True]
        env_force = (torch.linalg.norm(c_rev["force_a"], dim=-1) * c_rev["valid_mask"]).sum(dim=-1)
        assert float(env_force[0].item()) > 0.1
        assert float(env_force[1].item()) == 0.0
        assert float(env_force[2].item()) > 0.1
        pos_x_env2 = c_rev["position"][0, c_rev["valid_mask"][0], 0]
        pos_x_env0 = c_rev["position"][2, c_rev["valid_mask"][2], 0]
        assert pos_x_env2.numel() > 0 and torch.allclose(pos_x_env2, torch.full_like(pos_x_env2, 0.5), atol=0.05)
        assert pos_x_env0.numel() > 0 and torch.allclose(pos_x_env0, torch.zeros_like(pos_x_env0), atol=0.05)

        c_air = box_a.get_contacts(with_entity=plane, envs_idx=[1])
        assert c_air is not None and c_air["valid_mask"].shape[0] == 1
        assert not bool(c_air["valid_mask"].any().item())

        c_sub = box_a.get_contacts(with_entity=plane, envs_idx=[2, 1])
        assert c_sub is not None and c_sub["valid_mask"].shape[0] == 2
        assert c_sub["valid_mask"].any(dim=-1).tolist() == [True, False]
        sub_force = (torch.linalg.norm(c_sub["force_a"], dim=-1) * c_sub["valid_mask"]).sum(dim=-1)
        assert float(sub_force[0].item()) > 0.1
        assert float(sub_force[1].item()) == 0.0
        sub_pos_x = c_sub["position"][0, c_sub["valid_mask"][0], 0]
        assert sub_pos_x.numel() > 0 and torch.allclose(sub_pos_x, torch.full_like(sub_pos_x, 0.5), atol=0.05)

        solver = scene.rigid_solver
        solver.add_weld_constraint(box_a.links[0].idx, box_b.links[0].idx, envs_idx=[0, 1])
        scene.reset(envs_idx=[0])
        welds = solver.get_weld_constraints()
        assert int(welds["link_a"][0, 0].item()) == -1
        assert int(welds["link_a"][1, 0].item()) == box_a.links[0].idx
        assert int(welds["link_a"][2, 0].item()) == -1
        solver.delete_weld_constraint(box_a.links[0].idx, box_b.links[0].idx, envs_idx=[1])
        welds_after = solver.get_weld_constraints()
        assert welds_after["link_a"].shape[1] == 0 or int(welds_after["link_a"][1, 0].item()) == -1


@pytest.mark.gpu
def test_partial_reset_isolation_with_device_index_on_genesis_1_6_0():
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.6.0"):
        pytest.skip(f"Genesis>=1.6.0 required for partial reset isolation; found {version}")

    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene = gs.Scene(show_viewer=False)
        scene.add_entity(gs.morphs.Plane())
        box = scene.add_entity(gs.morphs.Box(size=(0.05, 0.05, 0.05), pos=(0.0, 0.0, 0.15)))
        scene.build(n_envs=3)
        init_state = scene.get_state()
        for _ in range(10):
            scene.step()
        mid_state = scene.get_state()
        box.set_dofs_velocity(box.get_dofs_velocity(envs_idx=[1]) + 0.2, envs_idx=[1])
        for _ in range(10):
            scene.step()
        expected_untouched = box.get_pos()[[1, 2]].clone()

        scene.reset(state=mid_state)
        box.set_dofs_velocity(box.get_dofs_velocity(envs_idx=[1]) + 0.2, envs_idx=[1])
        scene.reset(state=init_state, envs_idx=torch.tensor([0], device=gs.device, dtype=torch.int32))
        for _ in range(10):
            scene.step()
        pos_after = box.get_pos()
        assert torch.allclose(pos_after[[1, 2]], expected_untouched, atol=1e-6)
        assert float(pos_after[0, 2]) > float(expected_untouched[1, 2]) + 0.03

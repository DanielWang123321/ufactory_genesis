"""Version and private-hook contract tests for the Genesis 1.7.0 baseline."""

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
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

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
        "1.6.0",
        "1.6.0.post1",
        "1.7.0.post1",
        "2.0.0",
    ],
)
def test_unvalidated_supported_version_warns_only_once(monkeypatch, version: str):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: version)

    with pytest.warns(RuntimeWarning, match="only 1.7.0 is the project's reference baseline") as caught:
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

    with pytest.warns(RuntimeWarning, match="only 1.7.0 is the project's reference baseline") as caught:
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


@pytest.mark.parametrize(
    ("version", "expected_patch"), [("1.4.7", True), ("1.5.0", False), ("1.6.0", False), ("1.7.0", False)]
)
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

    with pytest.warns(RuntimeWarning, match="only 1.7.0"):
        compat.require_pbr_hooks(gs, gltf, mesh)


def test_pbr_hook_contract_requires_surface_visual_below_1_5_1(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.5.0")
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=_parse_mesh_glb)

    with pytest.warns(RuntimeWarning, match="only 1.7.0"):
        with pytest.raises(compat.GenesisCompatibilityError, match="surface_uvs_to_trimesh_visual"):
            compat.require_pbr_hooks(gs, gltf, SimpleNamespace())


@pytest.mark.parametrize(("version", "expects_warning"), [("1.5.1", True), ("1.6.0", True), ("1.7.0", False)])
def test_pbr_hook_contract_skips_surface_visual_hook_on_genesis_1_5_1_plus(
    monkeypatch, version: str, expects_warning: bool
):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: version)
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=_parse_mesh_glb)

    if expects_warning:
        with pytest.warns(RuntimeWarning, match="only 1.7.0"):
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
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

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
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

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
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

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
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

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


def test_require_batched_motion_planner_contract(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

    class _PlannerEntity17:
        def get_dofs_vel_limit(self, dofs_idx_local=None, envs_idx=None):
            return None

        def set_dofs_vel_limit(self, vel_limit, dofs_idx_local=None, envs_idx=None):
            return None

        def plan_path(
            self,
            qpos_goal=None,
            qpos_start=None,
            num_waypoints=None,
            max_retry=4,
            safety_margin=0.0,
            ignore_collision=False,
            envs_idx=None,
            *,
            goal_link=None,
            goal_pos=None,
            goal_quat=None,
            ee_link_name=None,
            with_entity=None,
            attach_held_entities=True,
            seed=None,
        ):
            return None

    class _LegacyEntity16:
        def plan_path(self, qpos_goal, max_nodes=2000, planner="RRTConnect", return_valid_mask=False):
            return None

    compat.require_batched_motion_planner(_PlannerEntity17)
    with pytest.raises(compat.GenesisCompatibilityError, match="get_dofs_vel_limit"):
        compat.require_batched_motion_planner(_LegacyEntity16)

    class _EntityMissingPlannerParams:
        def get_dofs_vel_limit(self, dofs_idx_local=None, envs_idx=None):
            return None

        def set_dofs_vel_limit(self, vel_limit, dofs_idx_local=None, envs_idx=None):
            return None

        def plan_path(self, qpos_goal=None):
            return None

    with pytest.raises(compat.GenesisCompatibilityError, match="missing parameters"):
        compat.require_batched_motion_planner(_EntityMissingPlannerParams)


def test_plan_entity_path_converts_quat_validates_and_restores_vel_limit(monkeypatch):
    import numpy as np

    from ufactory.simulation import plan_entity_path

    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

    class _FakeRobot:
        def __init__(self, initial_limit: np.ndarray, *, fail_plan: bool = False, n_envs: int | None = None) -> None:
            self.vel_limit = initial_limit.copy()
            self.n_qs = int(initial_limit.shape[-1])
            self.n_envs = (0 if initial_limit.ndim == 1 else int(initial_limit.shape[0])) if n_envs is None else n_envs
            self.set_calls: list[tuple[np.ndarray, object]] = []
            self.plan_calls: list[dict[str, object]] = []
            self.fail_plan = fail_plan

        def get_dofs_vel_limit(self, dofs_idx_local=None, envs_idx=None):
            del envs_idx
            if dofs_idx_local is None:
                return self.vel_limit.copy()
            return self.vel_limit[..., list(dofs_idx_local)].copy()

        def set_dofs_vel_limit(self, vel_limit, dofs_idx_local=None, envs_idx=None):
            del envs_idx
            arr = np.asarray(vel_limit, dtype=np.float32)
            self.set_calls.append((arr.copy(), dofs_idx_local))
            if dofs_idx_local is None:
                self.vel_limit = arr.copy()
            else:
                self.vel_limit[..., list(dofs_idx_local)] = arr

        def plan_path(
            self,
            qpos_goal=None,
            qpos_start=None,
            num_waypoints=None,
            max_retry=4,
            safety_margin=0.0,
            ignore_collision=False,
            envs_idx=None,
            *,
            goal_link=None,
            goal_pos=None,
            goal_quat=None,
            ee_link_name=None,
            with_entity=None,
            attach_held_entities=True,
            seed=None,
        ):
            self.plan_calls.append(
                {
                    "qpos_goal": qpos_goal,
                    "qpos_start": qpos_start,
                    "num_waypoints": num_waypoints,
                    "max_retry": max_retry,
                    "safety_margin": safety_margin,
                    "ignore_collision": ignore_collision,
                    "envs_idx": envs_idx,
                    "goal_link": goal_link,
                    "goal_pos": goal_pos,
                    "goal_quat": goal_quat,
                    "ee_link_name": ee_link_name,
                    "with_entity": with_entity,
                    "attach_held_entities": attach_held_entities,
                    "seed": seed,
                }
            )
            if self.fail_plan:
                raise RuntimeError("planner boom")
            return "planned_ok"

    init_1d = np.array([3.14, 3.14, 3.14, 2.6], dtype=np.float32)
    robot = _FakeRobot(init_1d)
    result = plan_entity_path(
        robot,
        goal_link="link6",
        goal_pos=[0.3, 0.0, 0.25],
        goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0],
        vel_limit_rad_s=1.0,
        vel_limit_dofs_idx_local=[0, 1],
        seed=7,
    )
    assert result == "planned_ok"
    np.testing.assert_allclose(robot.plan_calls[-1]["goal_quat"], np.array([0.0, 1.0, 0.0, 0.0]))
    assert robot.plan_calls[-1]["safety_margin"] == 0.005
    assert len(robot.set_calls) == 2
    np.testing.assert_allclose(robot.set_calls[0][0], np.array([1.0, 1.0], dtype=np.float32))
    assert robot.set_calls[0][1] == [0, 1]
    np.testing.assert_allclose(robot.vel_limit, init_1d)

    # 2D batch velocity limit + vector override + restore on exception.
    init_2d = np.array([[3.14, 2.5, 1.5], [3.14, 2.5, 1.5]], dtype=np.float32)
    robot_2d = _FakeRobot(init_2d, fail_plan=True)
    with pytest.raises(RuntimeError, match="planner boom"):
        plan_entity_path(
            robot_2d,
            goal_link="link6",
            goal_pos=[[0.3, 0.0, 0.25], [0.35, 0.1, 0.25]],
            goal_quat_xyzw=[[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            vel_limit_rad_s=[0.5, 0.8, 1.2],
        )
    np.testing.assert_allclose(
        robot_2d.plan_calls[-1]["goal_quat"],
        np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]),
    )
    np.testing.assert_allclose(robot_2d.set_calls[0][0], np.array([[0.5, 0.8, 1.2], [0.5, 0.8, 1.2]], dtype=np.float32))
    np.testing.assert_allclose(robot_2d.vel_limit, init_2d)

    # Torch quaternion preservation when torch is installed.
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        q_xyzw_t = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
        robot_t = _FakeRobot(init_1d)
        plan_entity_path(robot_t, goal_link="link6", goal_pos=[0.3, 0.0, 0.25], goal_quat_xyzw=q_xyzw_t)
        q_out = robot_t.plan_calls[-1]["goal_quat"]
        assert isinstance(q_out, torch.Tensor)
        torch.testing.assert_close(q_out, torch.tensor([[4.0, 1.0, 2.0, 3.0]], dtype=torch.float32))

    # Validation checks.
    q4 = [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="at most one"):
        plan_entity_path(
            robot,
            goal_link="link6",
            goal_pos=[0.3, 0.0, 0.25],
            goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0],
            goal_quat_wxyz=[0.0, 1.0, 0.0, 0.0],
        )
    with pytest.raises(ValueError, match="exactly one"):
        plan_entity_path(robot)
    with pytest.raises(ValueError, match="exactly one"):
        plan_entity_path(robot, qpos_goal=q4, goal_link="link6", goal_pos=[0.3, 0.0, 0.2])
    with pytest.raises(ValueError, match="cannot be combined"):
        plan_entity_path(robot, qpos_goal=q4, goal_link="link6")
    with pytest.raises(ValueError, match="goal_link"):
        plan_entity_path(robot, goal_pos=[0.3, 0.0, 0.2], goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0])
    # Full 6-DoF pose required (Item #1).
    with pytest.raises(ValueError, match="require both 'goal_pos' and orientation"):
        plan_entity_path(robot, goal_link="link6", goal_pos=[0.3, 0.0, 0.2])
    with pytest.raises(ValueError, match="require both 'goal_pos' and orientation"):
        plan_entity_path(robot, goal_link="link6", goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="require both 'goal_pos' and orientation"):
        plan_entity_path(robot, goal_link="link6", goal_quat_wxyz=[0.0, 1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="ee_link_name"):
        plan_entity_path(robot, qpos_goal=q4, ee_link_name="link6")
    with pytest.raises(ValueError, match="non-zero norm"):
        plan_entity_path(robot, goal_link="link6", goal_pos=[0.3, 0.0, 0.25], goal_quat_xyzw=[0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="finite"):
        plan_entity_path(
            robot, goal_link="link6", goal_pos=[0.3, 0.0, 0.25], goal_quat_xyzw=[float("nan"), 0.0, 0.0, 1.0]
        )
    with pytest.raises(ValueError, match="safety_margin"):
        plan_entity_path(robot, qpos_goal=q4, safety_margin=-0.01)
    with pytest.raises(ValueError, match="max_retry"):
        plan_entity_path(robot, qpos_goal=q4, max_retry=True)
    with pytest.raises(ValueError, match="num_waypoints"):
        plan_entity_path(robot, qpos_goal=q4, num_waypoints=1)
    with pytest.raises(ValueError, match="positive"):
        plan_entity_path(robot, qpos_goal=q4, vel_limit_rad_s=-1.0)
    with pytest.raises(ValueError, match="length 4"):
        plan_entity_path(robot, qpos_goal=q4, vel_limit_rad_s=[1.0, 2.0])

    # Strict boolean and seed validation (Item #3).
    for bad_flag in ("false", "true", "", 0, 1, None):
        with pytest.raises(ValueError, match="ignore_collision must be a bool"):
            plan_entity_path(robot, qpos_goal=q4, ignore_collision=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="attach_held_entities must be a bool"):
            plan_entity_path(robot, qpos_goal=q4, attach_held_entities=bad_flag)  # type: ignore[arg-type]
    for bad_seed in (True, False, "7", 1.5):
        with pytest.raises(ValueError, match="seed must be an integer"):
            plan_entity_path(robot, qpos_goal=q4, seed=bad_seed)  # type: ignore[arg-type]

    # Joint/batch dimension, finiteness, and dtype validation (Item #2).
    robot_batch = _FakeRobot(np.array([[3.14, 2.5, 1.5], [3.14, 2.5, 1.5]], dtype=np.float32))
    # 1D broadcast to B_plan=2 succeeds.
    plan_entity_path(
        robot_batch,
        goal_link="link6",
        goal_pos=[0.3, 0.0, 0.25],
        goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0],
        qpos_start=[0.0, 0.1, 0.2],
    )
    plan_entity_path(robot_batch, qpos_goal=[0.1, 0.2, 0.3])
    # Last-dim and 2D batch mismatches fail fast.
    with pytest.raises(ValueError, match="qpos_goal must have shape"):
        plan_entity_path(robot_batch, qpos_goal=[0.1])
    with pytest.raises(ValueError, match="qpos_start must have shape"):
        plan_entity_path(robot_batch, qpos_goal=[0.1, 0.2, 0.3], qpos_start=[0.1])
    with pytest.raises(ValueError, match="goal_pos must have shape"):
        plan_entity_path(robot_batch, goal_link="link6", goal_pos=[0.3], goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="batch size 1 does not match selected environment count 2"):
        plan_entity_path(
            robot_batch,
            goal_link="link6",
            goal_pos=[[0.3, 0.0, 0.25], [0.35, 0.1, 0.25]],
            goal_quat_xyzw=[[1.0, 0.0, 0.0, 0.0]],
        )
    with pytest.raises(ValueError, match="batch size 1 does not match selected environment count 2"):
        plan_entity_path(
            robot_batch,
            goal_link="link6",
            goal_pos=[[0.3, 0.0, 0.25]],
            goal_quat_xyzw=[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        )
    with pytest.raises(ValueError, match="batch size 1 does not match selected environment count 2"):
        plan_entity_path(robot_batch, qpos_goal=[[0.1, 0.2, 0.3]])
    for bad_arr in (
        [float("nan"), 0.0, 0.0],
        [0.0, float("inf"), 0.0],
        [True, False, False],
        [[[0.0, 0.0, 0.0]]],
    ):
        with pytest.raises(ValueError, match="qpos_goal"):
            plan_entity_path(robot_batch, qpos_goal=bad_arr)

    # Boolean mask normalization and selected-env batch validation (Item #5).
    robot_3 = _FakeRobot(np.zeros((3, 3), dtype=np.float32))
    plan_entity_path(
        robot_3,
        envs_idx=[True, False, True],
        qpos_goal=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
    )
    norm_mask = robot_3.plan_calls[-1]["envs_idx"]
    if torch is not None:
        assert isinstance(norm_mask, torch.Tensor) and norm_mask.dtype == torch.bool
        assert norm_mask.tolist() == [True, False, True]
    else:
        assert isinstance(norm_mask, np.ndarray) and norm_mask.dtype == np.bool_
        assert norm_mask.tolist() == [True, False, True]
    with pytest.raises(ValueError, match="batch size 3 does not match selected environment count 2"):
        plan_entity_path(
            robot_3,
            envs_idx=[True, False, True],
            qpos_goal=[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
        )
    with pytest.raises(ValueError, match="batch size 1 does not match selected environment count 2"):
        plan_entity_path(
            robot_3,
            envs_idx=[True, False, True],
            goal_link="link6",
            goal_pos=[0.3, 0.0, 0.25],
            goal_quat_xyzw=[[1.0, 0.0, 0.0, 0.0]],
        )
    with pytest.raises(ValueError, match="boolean scalar"):
        plan_entity_path(robot_3, envs_idx=True, qpos_goal=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="cannot mix"):
        plan_entity_path(robot_3, envs_idx=[True, 0], qpos_goal=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="must have shape \\(3,\\)"):
        plan_entity_path(robot_3, envs_idx=[True, False], qpos_goal=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="out of range"):
        plan_entity_path(robot_3, envs_idx=[3], qpos_goal=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="at least one environment"):
        plan_entity_path(robot_3, envs_idx=[], qpos_goal=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="at least one environment"):
        plan_entity_path(robot_3, envs_idx=[False, False, False], qpos_goal=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="n_envs=0"):
        plan_entity_path(robot, envs_idx=[0], qpos_goal=q4)


def test_plan_entity_path_edge_envs_idx_duplicates_and_float_precision(monkeypatch):
    import numpy as np

    from ufactory.simulation import plan_entity_path

    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")
    try:
        import torch
    except ImportError:
        torch = None

    class _FakeRobot:
        def __init__(self, initial_limit: np.ndarray, *, n_envs: int | None = None) -> None:
            self.vel_limit = initial_limit.copy()
            self.n_qs = int(initial_limit.shape[-1])
            self.n_envs = (0 if initial_limit.ndim == 1 else int(initial_limit.shape[0])) if n_envs is None else n_envs
            self.plan_calls: list[dict[str, object]] = []

        def get_dofs_vel_limit(self, dofs_idx_local=None, envs_idx=None):
            del envs_idx
            if dofs_idx_local is None:
                return self.vel_limit.copy()
            return self.vel_limit[..., list(dofs_idx_local)].copy()

        def set_dofs_vel_limit(self, vel_limit, dofs_idx_local=None, envs_idx=None):
            del envs_idx
            arr = np.asarray(vel_limit, dtype=self.vel_limit.dtype)
            if dofs_idx_local is None:
                self.vel_limit = arr.copy()
            else:
                self.vel_limit[..., list(dofs_idx_local)] = arr

        def plan_path(
            self,
            qpos_goal=None,
            qpos_start=None,
            num_waypoints=None,
            max_retry=4,
            safety_margin=0.0,
            ignore_collision=False,
            envs_idx=None,
            *,
            goal_link=None,
            goal_pos=None,
            goal_quat=None,
            ee_link_name=None,
            with_entity=None,
            attach_held_entities=True,
            seed=None,
        ):
            self.plan_calls.append(
                {
                    "qpos_goal": qpos_goal,
                    "qpos_start": qpos_start,
                    "envs_idx": envs_idx,
                    "goal_pos": goal_pos,
                    "goal_quat": goal_quat,
                    "safety_margin": safety_margin,
                }
            )
            return "planned_ok"

    robot_3 = _FakeRobot(np.ones((3, 3), dtype=np.float32))
    g2 = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    g3 = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]

    # P1-1: 0-D bool/int arrays and tensors must normalize consistently with Genesis sanitize_index.
    bool_masks: list[object] = [[np.array(True), np.array(False), np.array(True)]]
    if torch is not None:
        m = torch.tensor([True, False, True])
        bool_masks.extend([list(m), tuple(m)])
    for mask in bool_masks:
        plan_entity_path(robot_3, envs_idx=mask, qpos_goal=g2)
        plan_entity_path(
            robot_3,
            envs_idx=mask,
            goal_link="link6",
            goal_pos=[[0.3, 0.0, 0.25], [0.35, 0.1, 0.25]],
            goal_quat_xyzw=[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
        )
        with pytest.raises(ValueError, match="batch size 3 does not match selected environment count 2"):
            plan_entity_path(robot_3, envs_idx=mask, qpos_goal=g3)
        norm_idx = robot_3.plan_calls[-1]["envs_idx"]
        assert norm_idx.tolist() == [True, False, True]
        if torch is not None:
            try:
                import genesis as real_gs
                from genesis.utils.misc import sanitize_index
            except ImportError:
                real_gs = None
            if real_gs is not None:
                monkeypatch.setattr(real_gs, "tc_int", torch.int32, raising=False)
                monkeypatch.setattr(real_gs, "device", torch.device("cpu"), raising=False)
                assert sanitize_index(norm_idx, -1, 3, 0, "envs_idx").tolist() == [0, 2]

    plan_entity_path(robot_3, envs_idx=[np.array(0), np.array(2)], qpos_goal=g2)
    assert robot_3.plan_calls[-1]["envs_idx"] == [0, 2]

    scalar_bools: list[object] = [np.array(True)]
    mixed_seqs: list[object] = [[np.array(True), 0]]
    if torch is not None:
        scalar_bools.append(torch.tensor(True))
        mixed_seqs.extend([[torch.tensor(True), 0], [torch.tensor(True), torch.tensor(0)]])
    for sb in scalar_bools:
        with pytest.raises(ValueError, match="boolean scalar"):
            plan_entity_path(robot_3, envs_idx=sb, qpos_goal=[0.1, 0.2, 0.3])
    for ms in mixed_seqs:
        with pytest.raises(ValueError, match="cannot mix"):
            plan_entity_path(robot_3, envs_idx=ms, qpos_goal=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="envs_idx must be integer indices"):
        plan_entity_path(robot_3, envs_idx="01", qpos_goal=[0.1, 0.2, 0.3])

    # P1-2: Duplicate environment indices after negative-index wrap must be rejected.
    dup_cases: list[object] = [
        [0, -3],
        [0, 0],
        [0, 1, 2, 0],
        np.array([0, -3]),
        range(-3, 2),
        range(2, -4, -1),
        range(-3, 1, 3),
    ]
    if torch is not None:
        dup_cases.extend([torch.tensor([0, -3]), torch.tensor([0, 1, 2, 0])])
    for dup in dup_cases:
        with pytest.raises(ValueError, match="duplicate"):
            plan_entity_path(robot_3, envs_idx=dup, qpos_goal=[0.1, 0.2, 0.3])

    for valid_idx in ([0, -1], range(-1, 2), range(-2, 2, 2), range(-3, 0)):
        plan_entity_path(robot_3, envs_idx=valid_idx, qpos_goal=[0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="out of range"):
        plan_entity_path(robot_3, envs_idx=range(0, 10**12), qpos_goal=[0.1, 0.2, 0.3])

    robot_unknown_envs = _FakeRobot(np.ones(3, dtype=np.float32))
    robot_unknown_envs.n_envs = None  # type: ignore[assignment]
    with pytest.raises(ValueError, match="duplicate"):
        plan_entity_path(robot_unknown_envs, envs_idx=[0, 0], qpos_goal=[0.1, 0.2, 0.3])

    # P2-3: Enforce finiteness in active planning precision (default float32) without RuntimeWarning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for sign in (1.0, -1.0):
            big = sign * 1e40
            with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
                plan_entity_path(robot_3, qpos_goal=[big, 0.0, 0.0])
            with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
                plan_entity_path(robot_3, qpos_goal=[0.1, 0.2, 0.3], qpos_start=[big, 0.0, 0.0])
            with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
                plan_entity_path(
                    robot_3,
                    goal_link="link6",
                    goal_pos=[big, 0.0, 0.0],
                    goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0],
                )
            with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
                plan_entity_path(
                    robot_3,
                    goal_link="link6",
                    goal_pos=[0.3, 0.0, 0.25],
                    goal_quat_xyzw=[big, 0.0, 0.0, 0.0],
                )
            with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
                plan_entity_path(
                    robot_3,
                    goal_link="link6",
                    goal_pos=[0.3, 0.0, 0.25],
                    goal_quat_wxyz=[big, 0.0, 0.0, 0.0],
                )
        with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
            plan_entity_path(robot_3, qpos_goal=[0.1, 0.2, 0.3], safety_margin=1e40)
        for bad_vel in (1e40, [1e40, 1.0, 1.0], 1e-50, [1e-50, 1.0, 1.0]):
            with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
                plan_entity_path(robot_3, qpos_goal=[0.1, 0.2, 0.3], vel_limit_rad_s=bad_vel)
        if torch is not None:
            with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
                plan_entity_path(robot_3, qpos_goal=torch.tensor([1e40, 0.0, 0.0], dtype=torch.float64))
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # Trust float64 only while Genesis is initialized; destroyed state falls back to float32.
    monkeypatch.setitem(
        sys.modules,
        "genesis",
        SimpleNamespace(_initialized=True, tc_float="torch.float64", np_float=np.float64),
    )
    assert plan_entity_path(robot_3, qpos_goal=[1e40, 0.0, 0.0]) == "planned_ok"

    monkeypatch.setitem(
        sys.modules,
        "genesis",
        SimpleNamespace(_initialized=False, tc_float="torch.float64", np_float=np.float64),
    )
    with pytest.raises(ValueError, match="planning precision \\(float32\\)"):
        plan_entity_path(robot_3, qpos_goal=[1e40, 0.0, 0.0])


@pytest.mark.gpu
def test_sensor_read_sensors_and_checkpoint_persistence_on_genesis_1_7_0():
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.7.0"):
        pytest.skip(f"Genesis>=1.7.0 required for structured read_sensors/checkpoint; found {version}")

    from ufactory.simulation import GenesisRuntimeManager, add_contact_force_sensor, add_contact_sensor

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01, substeps=2), show_viewer=False)
        plane = scene.add_entity(gs.morphs.Plane())
        cube = scene.add_entity(gs.morphs.Box(size=(0.04, 0.04, 0.04), pos=(0.0, 0.0, 0.02)))
        s_force = add_contact_force_sensor(scene, cube.links[0], keep_entities=(plane,), gs_module=gs, random_walk=0.05)
        s_contact = add_contact_sensor(scene, plane.links[0], keep_entities=(cube,), gs_module=gs)
        scene.build(n_envs=2)

        for _ in range(3):
            scene.step()

        measured = scene.read_sensors(is_ground_truth=False)
        gt = scene.read_sensors(is_ground_truth=True)
        assert torch.equal(measured[gs.sensors.types.ContactForce][:, 0], s_force.read())
        assert torch.equal(gt[gs.sensors.types.ContactForce][:, 0], s_force.read_ground_truth())
        assert torch.equal(measured[gs.sensors.types.Contact][:, 0], s_contact.read())

        snap_force = s_force.read().clone()
        snap_contact = s_contact.read().clone()
        ckpt = scene.__getstate__()
        assert "ContactForceSensor" in ckpt.sim.solvers
        assert "ContactSensor" in ckpt.sim.solvers

        for _ in range(5):
            scene.step()
        assert not torch.equal(s_force.read(), snap_force)

        scene.__setstate__(ckpt)
        torch.testing.assert_close(s_force.read(), snap_force)
        torch.testing.assert_close(s_contact.read(), snap_contact)


@pytest.mark.gpu
def test_batched_detect_collision_force_update_and_zero_friction_on_genesis_1_7_0():
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.7.0"):
        pytest.skip(f"Genesis>=1.7.0 required for batched detect_collision and friction=0.0; found {version}")

    from ufactory.simulation import GenesisRuntimeManager

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01, substeps=2), show_viewer=False)
        plane = scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.0))
        obs = scene.add_entity(gs.morphs.Box(size=(0.08, 0.08, 0.08), pos=(0.30, 0.0, 0.04), fixed=True))
        box = scene.add_entity(gs.morphs.Box(size=(0.06, 0.06, 0.06), pos=(0.30, 0.25, 0.04)))
        slide_box = scene.add_entity(
            gs.morphs.Box(size=(0.06, 0.06, 0.06), pos=(0.0, 0.50, 0.03)),
            material=gs.materials.Rigid(friction=0.0),
        )
        scene.build(n_envs=2)

        # Move env 0 into overlap with obs and keep env 1 separated without calling scene.step().
        box.set_pos(torch.tensor([[0.30, 0.0, 0.04]], device=gs.device), envs_idx=[0], zero_velocity=True)
        pairs = box.detect_collision(envs_idx=[0, 1], with_entity=obs, exclude_self_contact=True, is_padded=True)
        assert pairs.dtype == torch.int32
        assert pairs.device.type == "cuda"
        assert pairs.ndim == 3 and pairs.shape[0] == 2 and pairs.shape[2] == 2
        assert bool((pairs[0] >= 0).all(dim=-1).any().item()) is True
        assert bool((pairs[1] < 0).all().item()) is True

        contacts = box.get_contacts(with_entity=obs, envs_idx=[0, 1], force_update=True)
        assert contacts is not None
        assert contacts["valid_mask"].any(dim=-1).tolist() == [True, False]
        assert contacts["force_a"] is None

        # Zero sliding friction requires friction=0.0 on BOTH contacting bodies (Genesis takes max).
        for _ in range(5):
            scene.step()
        c_settle = slide_box.get_contacts(with_entity=plane)
        assert c_settle is not None and c_settle["valid_mask"].any(dim=-1).tolist() == [True, True]
        x0 = slide_box.get_pos()[:, 0].clone()
        vel = slide_box.get_dofs_velocity()
        vel[:, 0] = 0.5
        slide_box.set_dofs_velocity(vel)
        for _ in range(20):
            scene.step()
        c_after = slide_box.get_contacts(with_entity=plane)
        assert c_after is not None and c_after["valid_mask"].any(dim=-1).tolist() == [True, True]
        assert bool(torch.isfinite(slide_box.get_pos()).all().item())
        assert bool(torch.isfinite(slide_box.get_dofs_velocity()).all().item())
        torch.testing.assert_close(
            slide_box.get_pos()[:, 0] - x0,
            torch.full((2,), 0.10, device=gs.device, dtype=slide_box.get_pos().dtype),
            atol=5e-3,
            rtol=0.0,
        )
        torch.testing.assert_close(
            slide_box.get_dofs_velocity()[:, 0],
            torch.full((2,), 0.5, device=gs.device, dtype=slide_box.get_dofs_velocity().dtype),
            atol=1e-2,
            rtol=0.0,
        )


@pytest.mark.gpu
def test_nonconvex_closed_solid_collision_and_defect_rejection_on_genesis_1_7_0(tmp_path):
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    trimesh = pytest.importorskip("trimesh")
    pytest.importorskip("manifold3d")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.7.0"):
        pytest.skip(f"Genesis>=1.7.0 required for closed-solid non-convex collision checks; found {version}")

    from ufactory.simulation import GenesisRuntimeManager

    b1 = trimesh.creation.box(extents=(0.20, 0.20, 0.02))
    b2 = trimesh.creation.box(extents=(0.02, 0.20, 0.10))
    b2.apply_translation((-0.09, 0.0, 0.06))
    l_mesh = trimesh.boolean.union([b1, b2], engine="manifold")
    closed_path = tmp_path / "l_closed.stl"
    l_mesh.export(closed_path)

    open_box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    open_box.faces = open_box.faces[:-2]
    open_path = tmp_path / "open.stl"
    open_box.export(open_path)

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01, substeps=2), show_viewer=False)
        scene.add_entity(
            gs.morphs.Mesh(file=str(closed_path), pos=(0, 0, 0.01), fixed=True, convexify=False, watertighten=0)
        )
        ball = scene.add_entity(gs.morphs.Sphere(radius=0.02, pos=(0.03, 0.0, 0.08)))
        scene.build()
        for _ in range(40):
            scene.step()
        z = float(ball.get_pos()[2])
        assert 0.038 < z < 0.042

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        bad_scene = gs.Scene(show_viewer=False)
        bad_scene.add_entity(gs.morphs.Mesh(file=str(open_path), convexify=False, watertighten=0))
        try:
            with pytest.raises(Exception, match="not the surface of solids"):
                bad_scene.build()
        finally:
            del bad_scene


@pytest.mark.gpu
@pytest.mark.slow
def test_dofs_vel_limit_and_plan_entity_path_on_genesis_1_7_0():
    gs = pytest.importorskip("genesis")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        version = compat.require_genesis_version()
    if version < compat.Version("1.7.0"):
        pytest.skip(f"Genesis>=1.7.0 required for batched motion planner; found {version}")

    from ufactory.robots.paths import robot_urdf
    from ufactory.simulation import GenesisRuntimeManager, plan_entity_path

    with GenesisRuntimeManager.for_backend("gpu", require_gpu_device=True):
        scene = gs.Scene(sim_options=gs.options.SimOptions(dt=0.01, substeps=2), show_viewer=False)
        scene.add_entity(gs.morphs.Plane())
        scene.add_entity(gs.morphs.Box(size=(0.08, 0.08, 0.20), pos=(0.35, 0.0, 0.10), fixed=True))
        robot = scene.add_entity(gs.morphs.URDF(file=robot_urdf("xarm6", "assembly:gripper_g2:stl"), fixed=True))
        scene.build(n_envs=2)

        orig_vel = robot.get_dofs_vel_limit().clone()
        assert torch.allclose(orig_vel[:6], torch.full((6,), 3.14, device=gs.device), atol=1e-3)
        assert torch.allclose(orig_vel[6:], torch.full((6,), 2.608, device=gs.device), atol=1e-2)

        ee = robot.get_link("link6")
        arm_idx = list(range(6))
        goal_pos = [[0.30, 0.15, 0.25], [0.35, 0.18, 0.28]]
        goal_quat_xyzw = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
        path = plan_entity_path(
            robot,
            goal_link=ee,
            goal_pos=goal_pos,
            goal_quat_xyzw=goal_quat_xyzw,
            vel_limit_rad_s=1.0,
            vel_limit_dofs_idx_local=arm_idx,
            safety_margin=0.005,
            seed=7,
        )
        assert bool(path.is_valid.all().item()) is True
        assert path.qpos.ndim == 3
        assert int(path.qpos.shape[0]) >= 2
        assert int(path.qpos.shape[1]) == 2
        assert int(path.qpos.shape[-1]) == int(robot.n_qs)
        assert bool(torch.isfinite(path.qpos).all().item())
        grip_delta = float((path.qpos[:, :, 6:] - path.qpos[:1, :, 6:]).abs().max().item())
        assert grip_delta < 1e-5
        torch.testing.assert_close(robot.get_dofs_vel_limit(), orig_vel)

        # Verify actual non-trivial motion, terminal FK pose accuracy, and arm peak velocity (Item #8).
        arm_disp = (path.qpos[-1, :, :6] - path.qpos[0, :, :6]).abs().amax(dim=-1)
        assert float(arm_disp.min().item()) > 0.1
        peak_vel = path.dofs_vel[:, :, :6].abs().amax(dim=(0, 2))
        fd_vel = ((path.qpos[1:, :, :6] - path.qpos[:-1, :, :6]).abs() / path.dt[None, :, None]).amax(dim=(0, 2))
        assert float(peak_vel.min().item()) > 0.1 and float(peak_vel.max().item()) <= 1.0 + 1e-2
        assert float(fd_vel.min().item()) > 0.1 and float(fd_vel.max().item()) <= 1.0 + 1e-2

        lpos, lquat = compat.forward_kinematics(robot, path.qpos[-1])
        ee_pos = lpos[:, ee.idx_local, :]
        ee_quat = lquat[:, ee.idx_local, :]
        target_pos = torch.tensor(goal_pos, device=gs.device, dtype=ee_pos.dtype)
        target_wxyz = torch.tensor([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], device=gs.device, dtype=ee_quat.dtype)
        pos_err = torch.linalg.norm(ee_pos - target_pos, dim=-1)
        dot = (ee_quat * target_wxyz).sum(dim=-1).abs().clamp(max=1.0)
        rot_err = 2.0 * torch.acos(dot)
        assert float(pos_err.max().item()) < 5e-3, pos_err.tolist()
        assert float(rot_err.max().item()) < 5e-2, rot_err.tolist()

        # Verify Python boolean mask subset planning targets env 0 (Item #5).
        path_sub = plan_entity_path(
            robot,
            envs_idx=[True, False],
            goal_link=ee,
            goal_pos=[0.30, 0.15, 0.25],
            goal_quat_xyzw=[1.0, 0.0, 0.0, 0.0],
            vel_limit_rad_s=1.0,
            vel_limit_dofs_idx_local=arm_idx,
            safety_margin=0.005,
            seed=7,
        )
        assert int(path_sub.qpos.shape[1]) == 1
        assert bool(path_sub.is_valid.all().item()) is True
        lpos_sub, _lquat_sub = compat.forward_kinematics(robot, path_sub.qpos[-1], envs_idx=[0])
        sub_err = float(torch.linalg.norm(lpos_sub[0, ee.idx_local, :] - target_pos[0]).item())
        assert sub_err < 5e-3, sub_err

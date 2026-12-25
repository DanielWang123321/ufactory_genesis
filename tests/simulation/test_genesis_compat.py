"""Version and private-hook contract tests for the Genesis 1.7.0 baseline."""

from __future__ import annotations

import sys
import warnings
from types import SimpleNamespace

import pytest

import ufactory.simulation.compat as compat


@pytest.fixture(autouse=True)
def reset_unvalidated_warning(monkeypatch):
    monkeypatch.setattr(compat, "_WARNED_UNVALIDATED", False)


def test_version_below_minimum_is_rejected(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.5.0")

    with pytest.raises(compat.GenesisCompatibilityError, match=r"Genesis>=1\.5\.1 is required"):
        compat.require_genesis_version()


def test_validated_version_is_accepted_without_warning(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert compat.require_genesis_version() == compat.VALIDATED_GENESIS_VERSION
    assert caught == []


def test_older_version_is_rejected(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.4.2")

    with pytest.raises(compat.GenesisCompatibilityError, match=r"Genesis>=1\.5\.1 is required"):
        compat.require_genesis_version()


@pytest.mark.parametrize(
    "version",
    [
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
    (trimesh_req,) = [r for r in core_reqs if r.name == "trimesh"]
    assert not any(r.name in {"torch", "pin", "coal"} for r in core_reqs)
    assert "sim" not in pyproject["project"]["optional-dependencies"]
    assert "dynamics" not in pyproject["project"]["optional-dependencies"]
    assert genesis.specifier.contains(compat.VALIDATED_GENESIS_VERSION)
    assert genesis.specifier.contains(compat.MIN_GENESIS_VERSION)
    assert genesis.specifier.contains("1.5.1")
    assert genesis.specifier.contains("2.0.0")
    assert not genesis.specifier.contains("1.5.0")
    assert trimesh_req.specifier.contains("5.0.0")
    assert not trimesh_req.specifier.contains("4.9.9")


def test_unvalidated_version_with_complete_capabilities_passes_and_warns(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.5.1")
    gs = pytest.importorskip("genesis")

    with pytest.warns(RuntimeWarning, match="only 1.7.0 is the project's reference baseline") as caught:
        assert compat.require_genesis_capabilities(gs, pbr=True, deferred_viewer=True) is gs
    assert len(caught) == 1


def test_invalid_version_is_rejected(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "not-a-version")

    with pytest.raises(compat.GenesisCompatibilityError, match="Cannot parse"):
        compat.require_genesis_version()


def _parse_mesh_glb(path, group_by_material, scale, is_mesh_zup, surface):
    return path, group_by_material, scale, is_mesh_zup, surface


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


@pytest.mark.parametrize(("version", "expects_warning"), [("1.5.1", True), ("1.6.0", True), ("1.7.0", False)])
def test_pbr_hook_contract_accepts_required_signatures(monkeypatch, version: str, expects_warning: bool):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: version)
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=_parse_mesh_glb)

    if expects_warning:
        with pytest.warns(RuntimeWarning, match="only 1.7.0"):
            compat.require_pbr_hooks(gs, gltf)
    else:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compat.require_pbr_hooks(gs, gltf)
        assert caught == []


def test_pbr_hook_contract_rejects_changed_signature_before_patch(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.5.1")
    gs = SimpleNamespace(Mesh=_CompatibleMesh)
    gltf = SimpleNamespace(parse_mesh_glb=lambda path: path)

    with pytest.warns(RuntimeWarning):
        with pytest.raises(compat.GenesisCompatibilityError, match="missing parameters"):
            compat.require_pbr_hooks(gs, gltf)


def test_present_hold_hook_contract_accepts_required_methods(monkeypatch):
    monkeypatch.setattr(compat.metadata, "version", lambda _name: "1.7.0")

    class _Viewer:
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

    monkeypatch.setitem(sys.modules, "genesis.ext.pyrender.viewer", SimpleNamespace(Viewer=_Viewer))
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
    try:
        version = compat.require_genesis_version()
    except compat.GenesisCompatibilityError as exc:
        pytest.skip(f"genesis-world metadata unavailable: {exc}")
    if version != compat.VALIDATED_GENESIS_VERSION:
        pytest.skip(
            f"the full installed-contract assertion targets the reference {compat.VALIDATED_GENESIS_VERSION} baseline"
        )

    assert compat.require_genesis_runtime(gs) is gs
    compat.require_pbr_hooks(gs, gltf_utils)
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


def test_normalize_envs_idx_handles_bool_masks_zero_dim_arrays_and_rejects_invalid():
    import numpy as np

    try:
        import torch
    except ImportError:
        torch = None

    assert compat.normalize_envs_idx(None) is None
    assert compat.normalize_envs_idx([0, 2]) == [0, 2]
    assert compat.normalize_envs_idx([np.array(0), np.array(2)]) == [0, 2]
    assert compat.normalize_envs_idx((np.array(1), 2)) == (1, 2)

    bool_inputs: list[object] = [
        [True, False, True],
        [np.array(True), np.array(False), np.array(True)],
    ]
    if torch is not None:
        m = torch.tensor([True, False, True])
        bool_inputs.extend([list(m), tuple(m)])
    for mask in bool_inputs:
        out = compat.normalize_envs_idx(mask)
        if torch is not None:
            assert isinstance(out, torch.Tensor) and out.dtype == torch.bool
        else:
            assert isinstance(out, np.ndarray) and out.dtype == np.bool_
        assert out.tolist() == [True, False, True]

    scalar_bools: list[object] = [True, False, np.bool_(True), np.array(True)]
    mixed_seqs: list[object] = [[True, 0], [np.array(True), 0]]
    if torch is not None:
        scalar_bools.append(torch.tensor(True))
        mixed_seqs.extend([[torch.tensor(True), 0], [torch.tensor(True), torch.tensor(0)]])
    for sb in scalar_bools:
        with pytest.raises(ValueError, match="boolean scalar"):
            compat.normalize_envs_idx(sb)
    for ms in mixed_seqs:
        with pytest.raises(ValueError, match="cannot mix"):
            compat.normalize_envs_idx(ms)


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

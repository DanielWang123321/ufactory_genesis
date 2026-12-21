from __future__ import annotations

from types import SimpleNamespace

import pytest

from ufactory.simulation.compat import GenesisCompatibilityError
from ufactory.simulation.physics import make_rigid_options, make_rigid_vis_options, validate_rigid_physics


class _RigidOptions:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _RigidVisOptions151:
    model_fields = {
        "link_frames": None,
        "link_frame_size": None,
        "constraints": None,
        "contact_force_scale": None,
        "islands": None,
        "hibernation": None,
        "external_forces": None,
        "collision_wireframe": None,
    }

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _RigidVisOptions150:
    model_fields = {
        "link_frames": None,
        "link_frame_size": None,
        "constraints": None,
        "contact_force_scale": None,
    }

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _fake_genesis(*, rigid_vis_cls=_RigidVisOptions151):
    return SimpleNamespace(
        constraint_solver=SimpleNamespace(Newton="NEWTON"),
        friction_cone=SimpleNamespace(pyramidal="PYRAMIDAL", elliptic="ELLIPTIC"),
        contact_resolution=SimpleNamespace(convex="CONVEX", signorini="SIGNORINI"),
        options=SimpleNamespace(RigidOptions=_RigidOptions, RigidVisOptions=rigid_vis_cls),
    )


def test_make_rigid_options_resolves_project_defaults() -> None:
    options = make_rigid_options(_fake_genesis())
    assert options.kwargs == {
        "constraint_solver": "NEWTON",
        "friction_cone": "PYRAMIDAL",
        "contact_resolution": "CONVEX",
        "iterations": 100,
        "noslip_iterations": 0,
        "constraint_timeconst": 0.005,
        "impratio": 100.0,
    }


def test_make_rigid_vis_options_passes_all_1_5_1_fields_and_integrates_with_rigid_options() -> None:
    gs = _fake_genesis()
    vis = make_rigid_vis_options(
        gs,
        link_frames=True,
        link_frame_size=0.15,
        constraints=True,
        contact_force_scale=0.02,
        islands=True,
        hibernation=True,
        external_forces=False,
        collision_wireframe=True,
    )
    assert vis.kwargs == {
        "link_frames": True,
        "link_frame_size": 0.15,
        "constraints": True,
        "contact_force_scale": 0.02,
        "islands": True,
        "hibernation": True,
        "external_forces": False,
        "collision_wireframe": True,
    }
    rigid = make_rigid_options(gs, vis=vis)
    assert rigid.kwargs["vis"] is vis


def test_make_rigid_vis_options_omits_unsupported_defaults_on_older_genesis_and_rejects_explicit_1_5_1_flags() -> None:
    gs = _fake_genesis(rigid_vis_cls=_RigidVisOptions150)
    vis = make_rigid_vis_options(gs, constraints=True)
    assert vis.kwargs == {
        "link_frames": False,
        "link_frame_size": 0.2,
        "constraints": True,
        "contact_force_scale": 0.01,
    }
    with pytest.raises(GenesisCompatibilityError, match="collision_wireframe"):
        make_rigid_vis_options(gs, collision_wireframe=True)


def test_make_rigid_vis_options_rejects_missing_class_and_invalid_scales() -> None:
    with pytest.raises(GenesisCompatibilityError, match="RigidVisOptions"):
        make_rigid_vis_options(_fake_genesis(rigid_vis_cls=None))
    with pytest.raises(ValueError, match="link_frame_size"):
        make_rigid_vis_options(_fake_genesis(), link_frame_size=0.0)
    with pytest.raises(ValueError, match="contact_force_scale"):
        make_rigid_vis_options(_fake_genesis(), contact_force_scale=-0.1)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"iterations": 0}, "iterations"),
        ({"constraint_timeconst": 0.0}, "constraint_timeconst"),
        ({"constraint_timeconst": float("nan")}, "constraint_timeconst"),
        ({"constraint_timeconst": float("inf")}, "constraint_timeconst"),
        ({"impratio": 0.0}, "impratio"),
        ({"impratio": float("nan")}, "impratio"),
        ({"impratio": float("inf")}, "impratio"),
    ],
)
def test_make_rigid_options_rejects_invalid_numeric_defaults(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        make_rigid_options(_fake_genesis(), **kwargs)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"constraint_solver": "cg"}, "constraint_solver"),
        ({"friction_cone": "future"}, "friction_cone"),
        ({"contact_resolution": "future"}, "contact_resolution"),
        ({"friction_cone": "elliptic", "noslip_iterations": 5}, "noslip"),
        ({"friction_cone": "pyramidal", "contact_resolution": "signorini"}, "signorini"),
    ],
)
def test_invalid_rigid_physics_is_rejected(kwargs: dict, match: str) -> None:
    values = {
        "constraint_solver": "newton",
        "friction_cone": "elliptic",
        "contact_resolution": "signorini",
        "noslip_iterations": 0,
    }
    values.update(kwargs)
    with pytest.raises(ValueError, match=match):
        validate_rigid_physics(**values)

"""Genesis version and private-hook compatibility checks.

Genesis 1.5.1 is the minimum supported version with no upper version cap;
newer releases run and are checked fail-fast against the required runtime
capabilities and hook signatures. Genesis 1.7.0 is the reference baseline with
maintainer simulation checks. Other versions >= 1.5.1 still run and emit one
warning; their contact results are not part of that verification.
"""

from __future__ import annotations

import inspect
import threading
import warnings
from dataclasses import dataclass
from importlib import metadata
from numbers import Integral
from types import ModuleType
from typing import Any, Callable, cast

from packaging.version import InvalidVersion, Version

MIN_GENESIS_VERSION = Version("1.5.1")
VALIDATED_GENESIS_VERSION = Version("1.7.0")  # reference / verified baseline alias

_WARNING_LOCK = threading.Lock()
_WARNED_UNVALIDATED = False


class GenesisCompatibilityError(RuntimeError):
    """Genesis is missing or does not satisfy the project's version and hook requirements."""


@dataclass(frozen=True)
class DeferredViewerAPI:
    viewer_type: type
    default_aspect_ratio: float
    default_height_ratio: float


def require_genesis_version() -> Version:
    """Return the installed Genesis version after enforcing the minimum supported version."""

    try:
        raw_version = metadata.version("genesis-world")
    except metadata.PackageNotFoundError as exc:
        raise GenesisCompatibilityError(
            f"Genesis is not installed; install genesis-world>={MIN_GENESIS_VERSION}."
        ) from exc
    try:
        version = Version(raw_version)
    except InvalidVersion as exc:
        raise GenesisCompatibilityError(f"Cannot parse installed Genesis version: {raw_version!r}.") from exc
    if version < MIN_GENESIS_VERSION:
        raise GenesisCompatibilityError(f"Genesis>={MIN_GENESIS_VERSION} is required; found {raw_version}.")
    if version != VALIDATED_GENESIS_VERSION:
        _warn_unvalidated_version(version)
    return version


def _warn_unvalidated_version(version: Version) -> None:
    global _WARNED_UNVALIDATED
    with _WARNING_LOCK:
        if _WARNED_UNVALIDATED:
            return
        warnings.warn(
            f"Genesis {version} satisfies the minimum version, but only {VALIDATED_GENESIS_VERSION} "
            "is the project's reference baseline with maintainer sim/hardware verification. "
            "Compatibility hooks will be checked before use.",
            RuntimeWarning,
            stacklevel=3,
        )
        _WARNED_UNVALIDATED = True


def _require_callable(owner: Any, name: str, context: str) -> Callable[..., Any]:
    value = getattr(owner, name, None)
    if not callable(value):
        raise GenesisCompatibilityError(f"Genesis {context} requires callable {name!r}.")
    return cast(Callable[..., Any], value)


def _require_parameters(function: Callable[..., Any], required: set[str], context: str) -> None:
    try:
        parameters = set(inspect.signature(function).parameters)
    except (TypeError, ValueError) as exc:
        raise GenesisCompatibilityError(f"Cannot inspect Genesis {context} signature.") from exc
    missing = sorted(required - parameters)
    if missing:
        raise GenesisCompatibilityError(f"Genesis {context} is incompatible; missing parameters: {', '.join(missing)}.")


def require_genesis_runtime(gs_module: ModuleType | Any | None = None) -> Any:
    """Validate the public runtime and kinematics entry points used by the project."""

    require_genesis_version()
    if gs_module is None:
        try:
            import genesis as _gs_module
        except ImportError as exc:
            raise GenesisCompatibilityError("The genesis package cannot be imported.") from exc
        resolved_gs: Any = _gs_module
    else:
        resolved_gs = gs_module

    for name in ("init", "destroy", "Scene"):
        _require_callable(resolved_gs, name, "runtime")
    for name in ("options", "morphs", "surfaces"):
        if getattr(resolved_gs, name, None) is None:
            raise GenesisCompatibilityError(f"Genesis runtime requires module attribute {name!r}.")
    for name in ("constraint_solver", "friction_cone", "contact_resolution"):
        if getattr(resolved_gs, name, None) is None:
            raise GenesisCompatibilityError(f"Genesis runtime requires module attribute {name!r}.")
    rigid_options = _require_callable(resolved_gs.options, "RigidOptions", "rigid options")
    _require_parameters(
        rigid_options,
        {"constraint_solver", "friction_cone", "contact_resolution", "noslip_iterations"},
        "RigidOptions",
    )

    try:
        from genesis.engine.entities.rigid_entity.rigid_entity import RigidEntity
        from genesis.engine.solvers.rigid.rigid_solver import RigidSolver
    except ImportError as exc:
        raise GenesisCompatibilityError("Genesis rigid-entity kinematics API is unavailable.") from exc
    forward = _require_callable(RigidSolver, "forward_kinematics_query", "forward kinematics")
    inverse = _require_callable(RigidEntity, "inverse_kinematics", "inverse kinematics")
    _require_parameters(forward, {"entity", "qpos"}, "RigidSolver.forward_kinematics_query")
    _require_parameters(
        inverse,
        {
            "link",
            "pos",
            "quat",
            "init_qpos",
            "dofs_idx_local",
            "damping",
            "respect_joint_limit",
            "return_error",
            "max_solver_iters",
            "max_samples",
            "pos_tol",
            "rot_tol",
        },
        "RigidEntity.inverse_kinematics",
    )
    return resolved_gs


def require_genesis_capabilities(
    gs_module: ModuleType | Any | None = None,
    *,
    pbr: bool = False,
    deferred_viewer: bool = False,
) -> Any:
    """Validate requested Genesis capabilities without initializing a scene.

    Hardware-facing commands call this before connecting to a controller so a
    future Genesis release cannot fail late after external state is involved.
    """

    gs_module = require_genesis_runtime(gs_module)
    if pbr:
        try:
            import genesis.utils.gltf as gltf_utils
        except ImportError as exc:
            raise GenesisCompatibilityError("Genesis GLB PBR utility module is unavailable.") from exc
        require_pbr_hooks(gs_module, gltf_utils)
    if deferred_viewer:
        load_deferred_viewer_api(gs_module)
        require_present_hold_hooks()
    return gs_module


def require_pbr_hooks(gs_module: Any, gltf_utils: Any) -> None:
    """Validate every Genesis hook patched by the scoped GLB PBR integration."""

    require_genesis_version()
    parse_mesh_glb = _require_callable(gltf_utils, "parse_mesh_glb", "GLB parser")
    mesh_class = getattr(gs_module, "Mesh", None)
    from_trimesh = getattr(mesh_class, "from_trimesh", None) if mesh_class is not None else None
    if not callable(from_trimesh) or "from_trimesh" not in getattr(mesh_class, "__dict__", {}):
        raise GenesisCompatibilityError("Genesis Mesh.from_trimesh classmethod hook is unavailable.")
    _require_parameters(
        parse_mesh_glb,
        {"path", "group_by_material", "scale", "is_mesh_zup", "surface"},
        "parse_mesh_glb",
    )
    _require_parameters(
        from_trimesh,
        {
            "mesh",
            "scale",
            "convexify",
            "decimate",
            "decimate_face_num",
            "decimate_aggressiveness",
            "metadata",
            "surface",
            "is_mesh_zup",
        },
        "Mesh.from_trimesh",
    )


def require_present_hold_hooks() -> None:
    """Validate every Genesis hook patched by the present-hold viewer integration."""

    require_genesis_version()
    try:
        from genesis.ext.pyrender.renderer import Renderer
        from genesis.ext.pyrender.viewer import Viewer
    except ImportError as exc:
        raise GenesisCompatibilityError("Genesis pyrender viewer/renderer modules are unavailable.") from exc
    viewer_render = _require_callable(Viewer, "_render", "present-hold")
    _require_parameters(viewer_render, {"renderer", "request"}, "Viewer._render")
    _require_callable(Viewer, "flip", "present-hold")
    _require_callable(Viewer, "on_resize", "present-hold")
    _require_callable(Viewer, "set_visible", "present-hold")
    _require_callable(Viewer, "activate", "present-hold")
    render = _require_callable(Renderer, "render", "present-hold")
    _require_parameters(render, {"scene", "flags", "is_first_pass"}, "Renderer.render")


def load_deferred_viewer_api(gs_module: Any) -> DeferredViewerAPI:
    """Load and validate the private Viewer entry points used for late startup."""

    require_genesis_version()
    if not isinstance(getattr(gs_module, "_scene_registry", None), list):
        raise GenesisCompatibilityError("Genesis deferred Viewer requires the private _scene_registry list.")
    try:
        from genesis.vis.rasterizer_context import RasterizerContext
        from genesis.vis.viewer import Viewer
        from genesis.vis.visualizer import VIEWER_DEFAULT_ASPECT_RATIO, VIEWER_DEFAULT_HEIGHT_RATIO
    except ImportError as exc:
        raise GenesisCompatibilityError("Genesis deferred Viewer modules are unavailable.") from exc
    _require_parameters(Viewer, {"options", "context"}, "Viewer")
    _require_callable(RasterizerContext, "update", "RasterizerContext")
    _require_callable(RasterizerContext, "reset", "RasterizerContext")
    try:
        aspect_ratio = float(VIEWER_DEFAULT_ASPECT_RATIO)
        height_ratio = float(VIEWER_DEFAULT_HEIGHT_RATIO)
    except (TypeError, ValueError) as exc:
        raise GenesisCompatibilityError("Genesis Viewer default ratios are invalid.") from exc
    if aspect_ratio <= 0.0 or height_ratio <= 0.0:
        raise GenesisCompatibilityError("Genesis Viewer default ratios must be positive.")
    return DeferredViewerAPI(Viewer, aspect_ratio, height_ratio)


_INT_DTYPE_NAMES = frozenset(
    {
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "torch.int8",
        "torch.int16",
        "torch.int32",
        "torch.int64",
        "torch.uint8",
    }
)


def _is_bool_dtype(dtype: Any) -> bool:
    return dtype is bool or getattr(dtype, "kind", None) == "b" or str(dtype) in {"bool", "bool_", "torch.bool"}


def _is_int_dtype(dtype: Any) -> bool:
    return dtype is int or getattr(dtype, "kind", None) in {"i", "u"} or str(dtype) in _INT_DTYPE_NAMES


def _is_bool_scalar(value: Any) -> bool:
    if isinstance(value, bool) or (type(value).__module__ == "numpy" and type(value).__name__ in {"bool", "bool_"}):
        return True
    return getattr(value, "ndim", None) == 0 and _is_bool_dtype(getattr(value, "dtype", None))


def _bool_scalar_value(value: Any) -> bool:
    item = getattr(value, "item", None)
    return bool(item() if callable(item) else value)


def _is_zero_dim_int_array(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and getattr(value, "ndim", None) == 0
        and _is_int_dtype(getattr(value, "dtype", None))
        and callable(getattr(value, "item", None))
    )


def normalize_envs_idx(envs_idx: Any) -> Any:
    """Convert non-empty Python boolean sequences into boolean masks for Genesis.

    Genesis' ``Simulator.sanitize_envs_idx`` and ``SensorManager.reset`` coerce
    Python boolean sequences (including lists of 0-D boolean tensors/arrays) into integer
    indices instead of boolean masks, and treat scalar booleans as integer environment
    indices. Reject scalar booleans (including 0-D bool tensors/arrays) and mixed
    boolean/integer sequences, convert pure boolean lists/tuples to ``torch.bool`` tensors
    (falling back to ``numpy.bool_`` arrays when Torch is unavailable), and unwrap pure
    integer sequences containing 0-D integer tensors/arrays into Python ``int`` values.
    """

    if envs_idx is None:
        return None
    if _is_bool_scalar(envs_idx):
        raise ValueError(
            "envs_idx must not be a boolean scalar; pass a boolean mask sequence/tensor or integer indices"
        )
    if isinstance(envs_idx, (list, tuple)) and envs_idx:
        bool_flags = [_is_bool_scalar(v) for v in envs_idx]
        if all(bool_flags):
            values = [_bool_scalar_value(v) for v in envs_idx]
            try:
                import torch
            except ImportError:
                import numpy as np

                return np.asarray(values, dtype=np.bool_)
            return torch.tensor(values, dtype=torch.bool)
        if any(bool_flags):
            raise ValueError("envs_idx cannot mix boolean masks and integer indices")
        if any(_is_zero_dim_int_array(v) for v in envs_idx) and all(
            (not isinstance(v, bool) and isinstance(v, Integral)) or _is_zero_dim_int_array(v) for v in envs_idx
        ):
            unwrapped = [int(v.item()) if _is_zero_dim_int_array(v) else int(v) for v in envs_idx]
            return tuple(unwrapped) if isinstance(envs_idx, tuple) else unwrapped
    return envs_idx


def forward_kinematics(
    robot: Any,
    qpos: Any,
    envs_idx: Any | None = None,
) -> tuple[Any, Any]:
    """Evaluate link positions and orientations for an entity at the specified configuration.

    Wraps Genesis solver forward_kinematics_query. Returns (links_pos, links_quat).
    """
    solver = getattr(robot, "solver", None)
    if solver is None:
        solver = getattr(robot, "_solver", None)
    if solver is not None and hasattr(solver, "forward_kinematics_query"):
        return cast(tuple[Any, Any], solver.forward_kinematics_query(robot, qpos, envs_idx=envs_idx))
    if hasattr(robot, "forward_kinematics"):
        return cast(tuple[Any, Any], robot.forward_kinematics(qpos=qpos))
    raise GenesisCompatibilityError("Robot has no solver with forward_kinematics_query; build the scene first.")

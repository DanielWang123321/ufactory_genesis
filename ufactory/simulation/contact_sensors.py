"""Thin helpers for Genesis native ``ContactForce`` and ``Contact`` sensors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ufactory.simulation.compat import GenesisCompatibilityError


def _add_filtered_sensor(
    scene: Any,
    link: Any,
    sensor_attr: str,
    *,
    keep_entities: Sequence[Any] = (),
    exclude_links: Sequence[Any] = (),
    gs_module: Any = None,
    **options: Any,
) -> Any:
    """Attach a ``ContactForce`` or ``Contact`` sensor excluding non-target entities/links."""

    if gs_module is None:
        import genesis as _gs

        gs = _gs
    else:
        gs = gs_module

    sensor_cls = getattr(gs.sensors, sensor_attr)
    keep_ids = {id(entity) for entity in keep_entities}
    excluded_entities = [entity for entity in scene.entities if id(entity) not in keep_ids]

    add_sensor = getattr(link, "add_sensor", None)
    indices = getattr(gs, "indices", None)
    entity_cls = getattr(indices, "Entity", None)
    link_cls = getattr(indices, "Link", None)
    entity_named = getattr(entity_cls, "named", None)
    link_named = getattr(link_cls, "named", None)
    if callable(add_sensor) and callable(entity_named) and callable(link_named):
        selectors: list[Any] = []
        if excluded_entities:
            selectors.append(entity_named(*(entity.name for entity in excluded_entities)))
        grouped_links: dict[int, tuple[Any, list[str]]] = {}
        for excluded_link in exclude_links:
            owner = getattr(excluded_link, "entity", None)
            if owner is None or id(owner) not in keep_ids:
                continue
            bucket = grouped_links.setdefault(id(owner), (owner, []))
            if excluded_link.name not in bucket[1]:
                bucket[1].append(excluded_link.name)
        for owner, link_names in grouped_links.values():
            selectors.append(entity_named(owner.name).select(link_named(*link_names)))
        return add_sensor(sensor_cls(filter_link_idx=tuple(selectors), **options))

    excluded_link_ids = tuple(
        dict.fromkeys(
            [int(entity_link.idx) for entity in excluded_entities for entity_link in entity.links]
            + [int(excluded_link.idx) for excluded_link in exclude_links]
        )
    )
    return scene.add_sensor(
        sensor_cls(
            entity_idx=int(link.entity.idx),
            link_idx_local=int(link.idx_local),
            filter_link_idx=excluded_link_ids,
            **options,
        )
    )


def add_contact_force_sensor(
    scene: Any,
    link: Any,
    *,
    keep_entities: Sequence[Any] = (),
    exclude_links: Sequence[Any] = (),
    gs_module: Any = None,
    **options: Any,
) -> Any:
    """Attach a ``gs.sensors.ContactForce`` sensor before ``scene.build()``."""

    return _add_filtered_sensor(
        scene,
        link,
        "ContactForce",
        keep_entities=keep_entities,
        exclude_links=exclude_links,
        gs_module=gs_module,
        **options,
    )


def add_contact_sensor(
    scene: Any,
    link: Any,
    *,
    keep_entities: Sequence[Any] = (),
    exclude_links: Sequence[Any] = (),
    gs_module: Any = None,
    **options: Any,
) -> Any:
    """Attach a ``gs.sensors.Contact`` sensor before ``scene.build()``."""

    return _add_filtered_sensor(
        scene,
        link,
        "Contact",
        keep_entities=keep_entities,
        exclude_links=exclude_links,
        gs_module=gs_module,
        **options,
    )


def contact_sensor_filter_link_ids(sensor: Any) -> tuple[int, ...]:
    """Return non-negative counterpart link indices excluded by a Contact/ContactForce sensor.

    Supports both Genesis >= 1.7.0 (``_array.filter_info.filter_links_idx`` indexed by
    ``_idx_local``) and Genesis 1.4.2-1.6.0 (``_shared_metadata.filter_links_idx`` indexed
    by ``_idx``).
    """

    array = getattr(sensor, "_array", None)
    filter_info = getattr(array, "filter_info", None)
    table = getattr(filter_info, "filter_links_idx", None)
    if table is not None:
        idx_local = getattr(sensor, "_idx_local", None)
        if idx_local is None:
            raise GenesisCompatibilityError(
                "Genesis 1.7.0+ contact sensor exposes _array.filter_info.filter_links_idx but lacks _idx_local."
            )
        to_numpy = getattr(table, "to_numpy", None)
        raw = to_numpy() if callable(to_numpy) else table
        row = raw[int(idx_local)]
        values = row.tolist() if hasattr(row, "tolist") else list(row)
        return tuple(int(v) for v in values if int(v) >= 0)

    metadata = getattr(sensor, "_shared_metadata", None)
    legacy_table = getattr(metadata, "filter_links_idx", None)
    if legacy_table is not None:
        idx = int(getattr(sensor, "_idx", 0))
        to_numpy = getattr(legacy_table, "to_numpy", None)
        raw = to_numpy() if callable(to_numpy) else legacy_table
        row = raw[idx]
        values = row.tolist() if hasattr(row, "tolist") else list(row)
        return tuple(int(v) for v in values if int(v) >= 0)

    raise GenesisCompatibilityError(
        "Contact sensor exposes neither Genesis 1.7.0+ _array.filter_info.filter_links_idx "
        "nor legacy _shared_metadata.filter_links_idx."
    )


def _clear_sensor_random_walk(sim: Any, manager: Any, envs_idx: Any) -> None:
    """Work around Genesis SimpleSensor.reset fancy-indexing copy bug on ``_cur_random_walk``.

    Effective on Genesis 1.4.2-1.6.0 (``base_sensor.py`` writes to a copy via
    ``_cur_random_walk[envs_idx, ...].fill_(0.0)``). Genesis >= 1.7.0 fixed this natively
    in ``SimpleSensorArray.reset()`` and removed ``_sensors_metadata``, so this helper is
    a safe no-op on 1.7.0+. Use device-side indexing to avoid CUDA host-scalar
    synchronization on partial resets.
    """

    metadata_map = getattr(manager, "_sensors_metadata", None)
    if not isinstance(metadata_map, Mapping) or not metadata_map:
        return
    sanitize = getattr(sim, "sanitize_envs_idx", None)
    resolved_idx = sanitize(envs_idx) if callable(sanitize) else envs_idx
    for metadata in metadata_map.values():
        cur_rw = getattr(metadata, "_cur_random_walk", None)
        if cur_rw is None:
            continue
        numel = getattr(cur_rw, "numel", None)
        if callable(numel) and numel() == 0:
            continue
        if resolved_idx is None:
            cur_rw.zero_()
        else:
            idx = (
                resolved_idx.to(device=cur_rw.device)
                if hasattr(resolved_idx, "to") and hasattr(cur_rw, "device")
                else resolved_idx
            )
            idx_dtype = getattr(idx, "dtype", None)
            is_bool_dtype = idx_dtype is not None and (idx_dtype is bool or str(idx_dtype) in {"torch.bool", "bool"})
            is_float_dtype = bool(getattr(idx_dtype, "is_floating_point", False))
            if (
                hasattr(cur_rw, "index_fill_")
                and hasattr(idx, "ndim")
                and idx.ndim == 1
                and idx_dtype is not None
                and not is_bool_dtype
                and not is_float_dtype
                and hasattr(idx, "long")
            ):
                cur_rw.index_fill_(0, idx.long(), 0.0)
            elif hasattr(cur_rw, "new_zeros"):
                cur_rw[idx] = cur_rw.new_zeros(())
            else:
                cur_rw[idx] = 0.0


def _is_bool_scalar(value: Any) -> bool:
    return isinstance(value, bool) or (type(value).__module__ == "numpy" and type(value).__name__ in {"bool", "bool_"})


def _normalize_envs_idx(envs_idx: Any) -> Any:
    """Convert non-empty Python boolean sequences into ``torch.bool`` masks for Genesis.

    Still required on Genesis 1.7.0: native ``SensorManager.reset(envs_idx=[True, False])``
    coerces Python bool sequences into integer indices instead of boolean masks.
    """

    if (
        isinstance(envs_idx, (list, tuple))
        and envs_idx
        and _is_bool_scalar(envs_idx[0])
        and all(_is_bool_scalar(v) for v in envs_idx[1:])
    ):
        try:
            import torch
        except ImportError:
            return envs_idx
        return torch.tensor([bool(v) for v in envs_idx], dtype=torch.bool)
    return envs_idx


def reset_scene_sensors(scene: Any, envs_idx: Any = None) -> None:
    """Reset sensor buffers for ``envs_idx`` without invoking a full ``scene.reset()``."""

    sim = getattr(scene, "_sim", None)
    manager = getattr(sim, "_sensor_manager", None)
    reset_fn = getattr(manager, "reset", None)
    if not callable(reset_fn):
        raise GenesisCompatibilityError(
            "Genesis scene does not expose _sim._sensor_manager.reset for partial sensor reset."
        )
    normalized_idx = _normalize_envs_idx(envs_idx)
    reset_fn(envs_idx=normalized_idx)
    _clear_sensor_random_walk(sim, manager, normalized_idx)


__all__ = [
    "add_contact_force_sensor",
    "add_contact_sensor",
    "contact_sensor_filter_link_ids",
    "reset_scene_sensors",
]

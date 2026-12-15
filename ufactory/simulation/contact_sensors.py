"""Thin helpers for Genesis native ``ContactForce`` and ``Contact`` sensors."""

from __future__ import annotations

from collections.abc import Sequence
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


def reset_scene_sensors(scene: Any, envs_idx: Any = None) -> None:
    """Reset sensor buffers for ``envs_idx`` without invoking a full ``scene.reset()``."""

    manager = getattr(getattr(scene, "_sim", None), "_sensor_manager", None)
    reset_fn = getattr(manager, "reset", None)
    if not callable(reset_fn):
        raise GenesisCompatibilityError(
            "Genesis scene does not expose _sim._sensor_manager.reset for partial sensor reset."
        )
    reset_fn(envs_idx=envs_idx)


__all__ = [
    "add_contact_force_sensor",
    "add_contact_sensor",
    "reset_scene_sensors",
]

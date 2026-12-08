"""Table loads from entity-filtered Genesis contact arrays, including padding."""

from __future__ import annotations

from typing import Any, Mapping

import torch


def table_contact_loads(
    contacts: Mapping[str, Any] | None, *, table_link_idx: int, object_link_idx: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return upward object support and total robot load on the table (N).

    The caller passes table.get_contacts(). Select the force on the non-table
    side, independent of A/B ordering, and separate object and robot pairs.
    """
    if contacts is None:
        raise ValueError("table contacts unavailable before stepping the scene")
    a, b = contacts["link_a"], contacts["link_b"]
    raw_fa, raw_fb = contacts.get("force_a"), contacts.get("force_b")
    fa = torch.zeros((*a.shape, 3), device=a.device) if raw_fa is None else raw_fa
    fb = -fa if raw_fb is None else raw_fb
    raw_valid = contacts.get("valid_mask")
    valid = torch.ones_like(a, dtype=torch.bool) if raw_valid is None else raw_valid
    if a.ndim == 1:
        a, b, fa, fb, valid = (x.unsqueeze(0) for x in (a, b, fa, fb, valid))
    table_a, table_b = a == table_link_idx, b == table_link_idx
    valid = valid & (table_a | table_b)
    other = torch.where(table_a, b, a)
    force = torch.where(table_a[..., None], fb, fa)
    obj_mask = valid & (other == object_link_idx)
    robot_mask = valid & (other != object_link_idx)
    support = torch.where(obj_mask, force[..., 2], 0).sum(-1).clamp(min=0)
    robot_load = torch.where(robot_mask, torch.linalg.vector_norm(force, dim=-1), 0).sum(-1)
    return support, robot_load

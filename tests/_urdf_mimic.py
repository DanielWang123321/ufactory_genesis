"""Independent URDF ``<mimic>`` parser and MuJoCo qpos expander for test suites.

Provides an independent oracle against MuJoCo's native ``mjEQ_JOINT`` compilation
used by ``MujocoCollisionBackend``.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def parse_urdf_mimic_joints(urdf_source: ET.Element | str | Path) -> tuple[tuple[str, str, float, float], ...]:
    """Return ``(child_joint, parent_joint, multiplier, offset)`` tuples from URDF ``<mimic>`` tags."""
    root = ET.parse(urdf_source).getroot() if isinstance(urdf_source, (str, Path)) else urdf_source
    mimics: list[tuple[str, str, float, float]] = []
    for joint in root.findall("joint"):
        name = joint.get("name") or ""
        mimic = joint.find("mimic")
        if mimic is not None and name:
            driver = mimic.get("joint") or ""
            if driver:
                mimics.append(
                    (
                        name,
                        driver,
                        float(mimic.get("multiplier", "1")),
                        float(mimic.get("offset", "0")),
                    )
                )
    return tuple(mimics)


def resolve_urdf_mimic_qpos(
    mujoco: Any,
    model: Any,
    urdf_source: ET.Element | str | Path,
) -> tuple[tuple[int, int, float, float], ...]:
    """Resolve URDF ``<mimic>`` couplings into ``(child_qadr, parent_qadr, multiplier, offset)``."""
    resolved: list[tuple[int, int, float, float]] = []
    for child, parent, multiplier, offset in parse_urdf_mimic_joints(urdf_source):
        cid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, child))
        pid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, parent))
        if cid >= 0 and pid >= 0:
            resolved.append((int(model.jnt_qposadr[cid]), int(model.jnt_qposadr[pid]), multiplier, offset))
    return tuple(resolved)


def apply_urdf_mimics(
    mujoco: Any,
    model: Any,
    data: Any,
    urdf_source: ET.Element | str | Path,
) -> None:
    """Expand URDF ``<mimic>`` joints directly into ``data.qpos``."""
    for child_adr, parent_adr, multiplier, offset in resolve_urdf_mimic_qpos(mujoco, model, urdf_source):
        data.qpos[child_adr] = multiplier * data.qpos[parent_adr] + offset

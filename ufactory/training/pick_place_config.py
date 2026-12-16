"""Dependency-free contract for the end-to-end pick-place policy."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

PICK_PLACE_ENV_VERSION = 5
PICK_PLACE_NUM_OBS = 70
PICK_PLACE_NUM_ACTIONS = 4
PICK_PLACE_CONTROL = "cartesian_and_g2_gap_increment"
PICK_PLACE_ACTION_CONTRACT = "cartesian_and_g2_gap_delta_v5"
PICK_PLACE_CONTACT_FORCE_SENSOR_FIELDS = frozenset(
    {
        "delay",
        "jitter",
        "noise",
        "bias",
        "random_walk",
        "resolution",
    }
)
_SCALAR_NONNEGATIVE_SENSOR_FIELDS = frozenset({"delay", "jitter"})
_VECTOR3_NONNEGATIVE_SENSOR_FIELDS = frozenset({"noise", "random_walk", "resolution"})
_VECTOR3_SIGNED_SENSOR_FIELDS = frozenset({"bias"})


def _parse_sensor_float(value: Any, *, field: str, allow_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if not allow_negative and number < 0.0:
        raise ValueError(f"{field} must be non-negative")
    return number


def validate_pick_place_contact_force_sensor_config(
    raw: Any,
    *,
    ctrl_dt: float | None = None,
) -> dict[str, float | list[float]]:
    """Validate and normalize pick-place ``contact_force_sensor`` options."""

    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError("pick-place contact_force_sensor must be a mapping when set")

    unsupported = sorted(str(key) for key in raw if key not in PICK_PLACE_CONTACT_FORCE_SENSOR_FIELDS)
    if unsupported:
        raise ValueError(f"unsupported pick-place contact_force_sensor fields: {', '.join(unsupported)}")

    validated: dict[str, float | list[float]] = {}
    for key, value in raw.items():
        key_str = str(key)
        field = f"pick-place contact_force_sensor.{key_str}"
        if key_str in _SCALAR_NONNEGATIVE_SENSOR_FIELDS:
            validated[key_str] = _parse_sensor_float(value, field=field, allow_negative=False)
        else:
            allow_negative = key_str in _VECTOR3_SIGNED_SENSOR_FIELDS
            if isinstance(value, list | tuple):
                if len(value) != 3:
                    raise ValueError(f"{field} sequence must have length 3")
                validated[key_str] = [
                    _parse_sensor_float(item, field=field, allow_negative=allow_negative) for item in value
                ]
            else:
                validated[key_str] = _parse_sensor_float(value, field=field, allow_negative=allow_negative)

    delay_val = validated.get("delay")
    jitter_val = validated.get("jitter")
    delay = delay_val if isinstance(delay_val, float) else 0.0
    jitter = jitter_val if isinstance(jitter_val, float) else 0.0
    if jitter > delay:
        raise ValueError(f"pick-place contact_force_sensor.jitter ({jitter}) must not exceed delay ({delay})")
    if ctrl_dt is not None and jitter > float(ctrl_dt):
        raise ValueError(
            f"pick-place contact_force_sensor.jitter ({jitter}) must not exceed ctrl_dt ({float(ctrl_dt)})"
        )
    return validated


# Fixed scene in robot-base coordinates, shared by configuration and metrics.
SPAWN_X, SPAWN_Y = 0.300, 0.000
SPAWN_XY_LOWER = (0.300, -0.200)
SPAWN_XY_UPPER = (0.500, 0.200)
TARGET_X, TARGET_Y = 0.300, 0.300
CUBE_SIZE = 0.030
CUBE_REST_Z = CUBE_SIZE / 2
SAFE_LIFT_Z = 0.080
PRE_LIFT_PAD_FLOOR_Z = 0.02908
TOUCHDOWN_REF_MARGIN_Z = 0.0022
HOME_EE_POS = (0.30, 0.0, 0.30)
TABLE_SIZE = (0.60, 0.90, 0.04)
TABLE_POS = (0.35, 0.15, -0.02)
TARGET_PAD_SIZE = (0.05, 0.05, 0.001)
TARGET_PAD_POS = (TARGET_X, TARGET_Y, 0.0005)
PICK_PLACE_ROBOT = "xarm6"
# xArm6 + Gripper G2 with STL visuals, composed at runtime (see ufactory.robots.assembly).
PICK_PLACE_URDF = "assembly:gripper_g2:stl"

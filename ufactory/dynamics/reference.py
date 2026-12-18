"""Independent rigid-body reference backend (MuJoCo) for dynamics validation.

Holds :class:`MujocoReference` and the gravity default vector. This module
imports ``mujoco`` lazily inside the constructor so that merely importing the
report/analysis layer never hard-requires MuJoCo; ``load_reference_backend``
controls the ``--require-reference`` CLI option.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

# Align with the common Genesis scene gravity magnitude (m/s^2).
DEFAULT_GRAVITY_VECTOR = (0.0, 0.0, -9.81)


def _full_mass_matrix(mujoco: Any, model: Any, data: Any) -> np.ndarray:
    """Populate a dense symmetric mass matrix across MuJoCo 3.x and 4.x signatures."""
    mat = np.zeros((model.nv, model.nv), dtype=np.float64)
    if hasattr(data, "qM"):
        mujoco.mj_fullM(model, mat, data.qM)
    else:
        mujoco.mj_fullM(model, data, mat)
    return np.asarray((mat + mat.T) * 0.5, dtype=np.float64)


class MujocoReference:
    """Optional independent rigid-body dynamics reference backend."""

    def __init__(
        self,
        urdf_path: str | Any,
        *,
        gravity_vector: Sequence[float] | npt.NDArray[Any] | None = None,
    ):
        try:
            import mujoco
        except ImportError as exc:
            raise ImportError(
                "MuJoCo reference backend is unavailable. Install with: pip install ufactory-genesis"
            ) from exc

        self.mujoco = mujoco
        spec = mujoco.MjSpec.from_file(str(urdf_path))
        spec.compiler.fusestatic = False
        g = np.asarray(gravity_vector if gravity_vector is not None else DEFAULT_GRAVITY_VECTOR, dtype=np.float64)
        spec.option.gravity = [float(v) for v in g]
        self.model = spec.compile()
        # Strip damping, frictionloss, armature, and contact/limit forces so G/M/RNEA
        # represent pure rigid-body URDF inertia matching the simulator dynamics layer.
        self.model.dof_damping[:] = 0.0
        self.model.dof_frictionloss[:] = 0.0
        self.model.dof_armature[:] = 0.0
        self.model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT)
        self.data = mujoco.MjData(self.model)

    def mass_matrix(self, q: Sequence[float] | npt.NDArray[Any]) -> np.ndarray:
        self.data.qpos[:] = np.asarray(q, dtype=np.float64)
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        return _full_mass_matrix(self.mujoco, self.model, self.data)

    def gravity(self, q: Sequence[float] | npt.NDArray[Any]) -> np.ndarray:
        self.data.qpos[:] = np.asarray(q, dtype=np.float64)
        self.data.qvel[:] = 0.0
        self.data.qacc[:] = 0.0
        self.mujoco.mj_forward(self.model, self.data)
        return np.asarray(self.data.qfrc_bias, dtype=np.float64).copy()

    def rnea(
        self,
        q: Sequence[float] | npt.NDArray[Any],
        qd: Sequence[float] | npt.NDArray[Any],
        qdd: Sequence[float] | npt.NDArray[Any],
    ) -> np.ndarray:
        self.data.qpos[:] = np.asarray(q, dtype=np.float64)
        self.data.qvel[:] = np.asarray(qd, dtype=np.float64)
        self.data.qacc[:] = np.asarray(qdd, dtype=np.float64)
        self.mujoco.mj_kinematics(self.model, self.data)
        self.mujoco.mj_comPos(self.model, self.data)
        self.mujoco.mj_comVel(self.model, self.data)
        out = np.zeros(self.model.nv, dtype=np.float64)
        self.mujoco.mj_rne(self.model, self.data, 1, out)
        return out


def load_reference_backend(
    urdf_path: str | Any,
    *,
    required: bool = False,
    gravity_vector: Sequence[float] | None = None,
) -> MujocoReference | None:
    try:
        return MujocoReference(urdf_path, gravity_vector=gravity_vector)
    except ImportError:
        if required:
            raise
        return None


def armature_aligned_mass(mass_genesis: np.ndarray, armature: Sequence[float] | np.ndarray | None) -> np.ndarray:
    """Return ``mass_genesis`` with the reflected rotor armature removed.

    Genesis adds a reflected rotor inertia (``armature``) inboard of each joint
    on top of the link CRBA. To compare apples-to-apples with an independent
    URDF CRBA we subtract ``diag(armature)``. URDFs without an ``<armature>``
    tag should read back zero armature, making this a no-op (the call sites
    additionally assert/record the readback so a hidden implicit default is
    visible).
    """
    m = np.asarray(mass_genesis, dtype=np.float64).copy()
    if armature is None:
        return m
    arm = np.asarray(armature, dtype=np.float64).reshape(-1)
    k = min(len(arm), m.shape[0])
    if k > 0:
        m[:k, :k] -= np.diag(arm[:k])
    return m

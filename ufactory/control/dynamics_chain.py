"""Pure-NumPy rigid-body and joint electromechanical dynamics chain.

Reuses the calibrated kinematic geometry from :class:`CalibratedKinematicsChain`
and URDF inertial properties (folding rigidly fixed end-effector/accessory links
onto their parent arm link while tracking articulated tool subtrees such as
gripper fingers). Zero runtime dependency on Pinocchio, Genesis, Torch, or
xArm SDK.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np

from ufactory.config.assets import RepositoryAssetStore
from ufactory.config.loader import load_arm_dynamics_spec
from ufactory.config.models import DYNAMICS_PROFILE_RAW, VALID_DYNAMICS_PROFILES
from ufactory.control.kinematics_chain import CalibratedKinematicsChain
from ufactory.kinematics.controller_fk import axis_angle_matrix, load_nominal_chain
from ufactory.kinematics.tcp_offset import rpy_matrix
from ufactory.types import FloatArray

DEFAULT_GRAVITY_DIRECTION: tuple[float, float, float] = (0.0, 0.0, -1.0)
STANDARD_GRAVITY_M_S2 = 9.81
DEFAULT_FRICTION_VEL_EPS_RAD_S = 0.05


def _parse_vec3(text: str | None, default: tuple[float, float, float]) -> FloatArray:
    if text is None or not text.strip():
        return np.asarray(default, dtype=np.float64)
    vals: FloatArray = np.asarray([float(v) for v in text.split()], dtype=np.float64)
    if vals.shape != (3,) or not np.all(np.isfinite(vals)):
        raise ValueError(f"expected 3 finite floats in URDF vector, got {text!r}")
    return vals


def _origin_matrix_from_node(node: ET.Element | None) -> FloatArray:
    mat: FloatArray = np.eye(4, dtype=np.float64)
    if node is None:
        return mat
    xyz = _parse_vec3(node.get("xyz"), (0.0, 0.0, 0.0))
    rpy = _parse_vec3(node.get("rpy"), (0.0, 0.0, 0.0))
    mat[:3, :3] = rpy_matrix(float(rpy[0]), float(rpy[1]), float(rpy[2]))
    mat[:3, 3] = xyz
    return mat


def _normalize_gravity_direction(direction: Sequence[float] | FloatArray) -> FloatArray:
    vec: FloatArray = np.asarray(direction, dtype=np.float64).reshape(-1)
    if vec.shape != (3,) or not np.all(np.isfinite(vec)):
        raise ValueError(f"gravity_direction must contain 3 finite values, got {vec!r}")
    norm = float(np.linalg.norm(vec))
    if norm < 1e-9:
        raise ValueError("gravity_direction must have non-zero norm")
    return np.asarray(vec / norm, dtype=np.float64)


@dataclass(frozen=True)
class BodyInertia:
    """Rigid-body inertial properties expressed in the owning link frame."""

    mass: float
    com: FloatArray  # (3,) m
    inertia: FloatArray  # (3, 3) kg*m^2 about COM, expressed in owning link frame

    @classmethod
    def zero(cls) -> BodyInertia:
        return cls(
            mass=0.0,
            com=np.zeros(3, dtype=np.float64),
            inertia=np.zeros((3, 3), dtype=np.float64),
        )


def combine_body_inertias(
    base: BodyInertia,
    child: BodyInertia,
    transform_base_to_child: FloatArray,
) -> BodyInertia:
    """Combine ``base`` with ``child`` expressed via rigid transform ``T_base_child``."""

    m_a = float(base.mass)
    m_b = float(child.mass)
    t = np.asarray(transform_base_to_child, dtype=np.float64).reshape(4, 4)
    r_ab = t[:3, :3]
    p_ab = t[:3, 3]
    i_b_in_a = r_ab @ child.inertia @ r_ab.T

    m_tot = m_a + m_b
    if m_tot <= 0.0:
        combined = base.inertia + i_b_in_a
        return BodyInertia(
            mass=0.0,
            com=np.zeros(3, dtype=np.float64),
            inertia=np.asarray(0.5 * (combined + combined.T), dtype=np.float64),
        )

    c_b_in_a = r_ab @ child.com + p_ab
    c_tot = (m_a * base.com + m_b * c_b_in_a) / m_tot
    d_a = base.com - c_tot
    d_b = c_b_in_a - c_tot
    eye3: FloatArray = np.eye(3, dtype=np.float64)
    i_a_shifted = base.inertia + m_a * (float(np.dot(d_a, d_a)) * eye3 - np.outer(d_a, d_a))
    i_b_shifted = i_b_in_a + m_b * (float(np.dot(d_b, d_b)) * eye3 - np.outer(d_b, d_b))
    i_tot = i_a_shifted + i_b_shifted
    i_sym: FloatArray = np.asarray(0.5 * (i_tot + i_tot.T), dtype=np.float64)
    return BodyInertia(mass=m_tot, com=np.asarray(c_tot, dtype=np.float64), inertia=i_sym)


@dataclass(frozen=True)
class SubtreeSegment:
    """Single non-arm joint segment along a descendant tool link's kinematic path."""

    joint_name: str
    joint_type: str  # "fixed" | "revolute" | "continuous" | "prismatic"
    origin_transform: FloatArray  # (4, 4)
    axis: FloatArray  # (3,) unit vector


@dataclass(frozen=True)
class ArticulatedSubtreeLink:
    """Movable non-arm link (e.g. gripper finger) attached downstream of an arm link."""

    owner_arm_index: int
    link_name: str
    inertia: BodyInertia
    segments: tuple[SubtreeSegment, ...]

    def transform_from_owner(self, extra_joint_positions: Mapping[str, float] | None = None) -> FloatArray:
        """Compute 4x4 transform from the owning arm link frame to this link frame."""

        t: FloatArray = np.eye(4, dtype=np.float64)
        positions = extra_joint_positions or {}
        for seg in self.segments:
            t = t @ seg.origin_transform
            val = float(positions.get(seg.joint_name, 0.0))
            if seg.joint_type in ("revolute", "continuous"):
                t[:3, :3] = t[:3, :3] @ axis_angle_matrix(seg.axis, val)
            elif seg.joint_type == "prismatic":
                t[:3, 3] = t[:3, 3] + t[:3, :3] @ (seg.axis * val)
        return t


@dataclass(frozen=True)
class TcpLoad:
    """Tool payload attached to the flange frame (``link{dof}``), matching XArmAPI ``set_tcp_load``."""

    mass_kg: float = 0.0
    com_m: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    inertia_kg_m2: FloatArray | None = None

    def __post_init__(self) -> None:
        m = float(self.mass_kg)
        if not math.isfinite(m) or m < 0.0:
            raise ValueError(f"TcpLoad.mass_kg must be finite and non-negative, got {self.mass_kg!r}")
        com = np.asarray(self.com_m, dtype=np.float64).reshape(-1)
        if com.shape != (3,) or not np.all(np.isfinite(com)):
            raise ValueError("TcpLoad.com_m must contain 3 finite values")
        object.__setattr__(self, "mass_kg", m)
        object.__setattr__(self, "com_m", com.copy())
        if self.inertia_kg_m2 is not None:
            iner = np.asarray(self.inertia_kg_m2, dtype=np.float64).reshape(3, 3)
            if not np.all(np.isfinite(iner)):
                raise ValueError("TcpLoad.inertia_kg_m2 must contain finite values")
            sym = np.asarray(0.5 * (iner + iner.T), dtype=np.float64)
            object.__setattr__(self, "inertia_kg_m2", sym)

    def to_body_inertia(self) -> BodyInertia:
        iner = np.zeros((3, 3), dtype=np.float64) if self.inertia_kg_m2 is None else self.inertia_kg_m2.copy()
        return BodyInertia(mass=self.mass_kg, com=self.com_m.copy(), inertia=iner)


@dataclass(frozen=True)
class TorqueCheckResult:
    """Result of checking a planned/streamed torque profile against ``effort_limits``."""

    passed: bool
    peak_torque_nm: FloatArray
    effort_limits_nm: FloatArray
    overload_joint: int | None
    max_overload_duration_s: float
    first_overload_tick: int | None


def _parse_link_inertias(root: ET.Element) -> dict[str, BodyInertia]:
    out: dict[str, BodyInertia] = {}
    for link in root.findall("link"):
        name = link.get("name")
        if not name:
            continue
        inertial = link.find("inertial")
        if inertial is None:
            out[name] = BodyInertia.zero()
            continue
        mass_node = inertial.find("mass")
        mass = float(mass_node.get("value", "0.0")) if mass_node is not None else 0.0
        origin = _origin_matrix_from_node(inertial.find("origin"))
        com = origin[:3, 3].copy()
        r_in = origin[:3, :3]
        iner_node = inertial.find("inertia")
        i_local: FloatArray
        if iner_node is None:
            i_local = np.zeros((3, 3), dtype=np.float64)
        else:
            ixx = float(iner_node.get("ixx", "0.0"))
            ixy = float(iner_node.get("ixy", "0.0"))
            ixz = float(iner_node.get("ixz", "0.0"))
            iyy = float(iner_node.get("iyy", "0.0"))
            iyz = float(iner_node.get("iyz", "0.0"))
            izz = float(iner_node.get("izz", "0.0"))
            i_local = np.array(
                [
                    [ixx, ixy, ixz],
                    [ixy, iyy, iyz],
                    [ixz, iyz, izz],
                ],
                dtype=np.float64,
            )
        i_link = r_in @ i_local @ r_in.T
        i_sym = np.asarray(0.5 * (i_link + i_link.T), dtype=np.float64)
        out[name] = BodyInertia(mass=mass, com=com, inertia=i_sym)
    return out


def _resolve_electromechanical_params(
    robot_key: str,
    dof: int,
    *,
    dynamics_profile: str,
    dynamics_calibration: Any | None,
    asset_store: RepositoryAssetStore | None,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    if dynamics_profile not in VALID_DYNAMICS_PROFILES:
        raise ValueError(f"unknown dynamics_profile: {dynamics_profile!r}; expected one of {VALID_DYNAMICS_PROFILES}")
    zeros: FloatArray = np.zeros(dof, dtype=np.float64)
    try:
        loaded = load_arm_dynamics_spec(robot_key, asset_store=asset_store)
    except (KeyError, ValueError):
        loaded = None
    if loaded is None:
        return zeros, zeros.copy(), zeros.copy()
    _default_name, spec = loaded
    values = spec.profile(dynamics_profile)
    armature: FloatArray = np.asarray(values.armature, dtype=np.float64).copy()
    damping: FloatArray = np.asarray(values.damping, dtype=np.float64).copy()
    frictionloss: FloatArray = np.asarray(values.frictionloss, dtype=np.float64).copy()
    if dynamics_calibration is not None:
        joint_overrides = getattr(dynamics_calibration, "joints", {})
        cal_names = tuple(getattr(dynamics_calibration, "joint_names", ()))
        for idx, jname in enumerate(cal_names[:dof]):
            ov = joint_overrides.get(jname)
            if ov is None:
                continue
            ov_arm = getattr(ov, "armature", None)
            ov_dmp = getattr(ov, "damping", None)
            ov_frc = getattr(ov, "frictionloss", None)
            if ov_arm is not None:
                armature[idx] = float(ov_arm)
            if ov_dmp is not None:
                damping[idx] = float(ov_dmp)
            if dynamics_profile == DYNAMICS_PROFILE_RAW and ov_frc is not None:
                frictionloss[idx] = float(ov_frc)
    return armature, damping, frictionloss


@dataclass(frozen=True)
class ArmDynamicsChain:
    """Pure-NumPy inverse dynamics and torque checker bound to a :class:`CalibratedKinematicsChain`."""

    chain: CalibratedKinematicsChain
    link_inertias: tuple[BodyInertia, ...]  # (dof,) rigid folded inertia per arm link
    extra_links: tuple[ArticulatedSubtreeLink, ...]
    effort_limits: FloatArray  # (dof,) Nm
    armature: FloatArray  # (dof,) kg*m^2
    damping: FloatArray  # (dof,) Nm*s/rad
    frictionloss: FloatArray  # (dof,) Nm
    gravity_direction: FloatArray  # (3,) unit vector
    gravity_vector: FloatArray  # (3,) m/s^2
    tcp_load: TcpLoad
    dynamics_profile: str = DYNAMICS_PROFILE_RAW
    base_mass_kg: float = 0.0

    @property
    def dof(self) -> int:
        return len(self.link_inertias)

    def with_tcp_load(
        self,
        mass_kg: float,
        com_m: Sequence[float] | FloatArray = (0.0, 0.0, 0.0),
        inertia_kg_m2: FloatArray | None = None,
    ) -> ArmDynamicsChain:
        """Return a new dynamics chain with updated flange ``TcpLoad``."""

        load = TcpLoad(
            mass_kg=float(mass_kg),
            com_m=np.asarray(com_m, dtype=np.float64),
            inertia_kg_m2=inertia_kg_m2,
        )
        return ArmDynamicsChain(
            chain=self.chain,
            link_inertias=self.link_inertias,
            extra_links=self.extra_links,
            effort_limits=self.effort_limits,
            armature=self.armature,
            damping=self.damping,
            frictionloss=self.frictionloss,
            gravity_direction=self.gravity_direction,
            gravity_vector=self.gravity_vector,
            tcp_load=load,
            dynamics_profile=self.dynamics_profile,
            base_mass_kg=self.base_mass_kg,
        )

    def with_gravity_direction(self, direction: Sequence[float] | FloatArray) -> ArmDynamicsChain:
        """Return a new dynamics chain with updated gravity direction (normalized unit vector)."""

        g_dir = _normalize_gravity_direction(direction)
        g_vec: FloatArray = np.asarray(g_dir * STANDARD_GRAVITY_M_S2, dtype=np.float64)
        return ArmDynamicsChain(
            chain=self.chain,
            link_inertias=self.link_inertias,
            extra_links=self.extra_links,
            effort_limits=self.effort_limits,
            armature=self.armature,
            damping=self.damping,
            frictionloss=self.frictionloss,
            gravity_direction=g_dir,
            gravity_vector=g_vec,
            tcp_load=self.tcp_load,
            dynamics_profile=self.dynamics_profile,
            base_mass_kg=self.base_mass_kg,
        )

    def total_moving_mass_kg(self) -> float:
        """Return total mass of moving arm links, attached tools, and ``tcp_load``."""

        return (
            sum(b.mass for b in self.link_inertias)
            + sum(e.inertia.mass for e in self.extra_links)
            + self.tcp_load.mass_kg
        )

    def total_urdf_mass_kg(self) -> float:
        """Return total mass including fixed base links and ``tcp_load``."""

        return self.base_mass_kg + self.total_moving_mass_kg()

    def _effective_link_inertias(
        self,
        extra_joint_positions: Mapping[str, float] | None = None,
    ) -> list[BodyInertia]:
        bodies = list(self.link_inertias)
        for extra in self.extra_links:
            t_extra = extra.transform_from_owner(extra_joint_positions)
            bodies[extra.owner_arm_index] = combine_body_inertias(
                bodies[extra.owner_arm_index],
                extra.inertia,
                t_extra,
            )
        if self.tcp_load.mass_kg > 0.0 or self.tcp_load.inertia_kg_m2 is not None:
            bodies[-1] = combine_body_inertias(
                bodies[-1],
                self.tcp_load.to_body_inertia(),
                np.eye(4, dtype=np.float64),
            )
        return bodies

    def rnea_rigid(
        self,
        q_rad: Sequence[float] | FloatArray,
        qd_rad_s: Sequence[float] | FloatArray | None = None,
        qdd_rad_s2: Sequence[float] | FloatArray | None = None,
        *,
        extra_joint_positions: Mapping[str, float] | None = None,
    ) -> FloatArray:
        """Compute rigid-body inverse dynamics ``M(q) qdd + C(q, qd) qd + G(q)`` via RNEA (Nm)."""

        q = self.chain.validate_q(q_rad)
        n = self.dof
        qd = np.zeros(n, dtype=np.float64) if qd_rad_s is None else self.chain.validate_q(qd_rad_s)
        qdd = np.zeros(n, dtype=np.float64) if qdd_rad_s2 is None else self.chain.validate_q(qdd_rad_s2)

        bodies = self._effective_link_inertias(extra_joint_positions)
        r_local_steps: list[FloatArray] = []
        w_list: list[FloatArray] = []
        f_body: list[FloatArray] = []
        n_body: list[FloatArray] = []

        w_prev: FloatArray = np.zeros(3, dtype=np.float64)
        alpha_prev: FloatArray = np.zeros(3, dtype=np.float64)
        a_prev: FloatArray = -self.gravity_vector.copy()

        for i in range(n):
            t_orig = self.chain.origin_transforms[i]
            p_orig = t_orig[:3, 3]
            axis_i = self.chain.axes[i]
            r_step = np.asarray(t_orig[:3, :3] @ axis_angle_matrix(axis_i, float(q[i])), dtype=np.float64)
            r_local_steps.append(r_step)
            r_parent_to_i = r_step.T

            w_parent_i = r_parent_to_i @ w_prev
            qd_vec = axis_i * float(qd[i])
            qdd_vec = axis_i * float(qdd[i])
            w_i = np.asarray(w_parent_i + qd_vec, dtype=np.float64)
            alpha_i = np.asarray(
                r_parent_to_i @ alpha_prev + np.cross(w_parent_i, qd_vec) + qdd_vec,
                dtype=np.float64,
            )
            a_i_prev = a_prev + np.cross(alpha_prev, p_orig) + np.cross(w_prev, np.cross(w_prev, p_orig))
            a_i = np.asarray(r_parent_to_i @ a_i_prev, dtype=np.float64)

            body = bodies[i]
            com_i = body.com
            a_com = a_i + np.cross(alpha_i, com_i) + np.cross(w_i, np.cross(w_i, com_i))
            f_i = np.asarray(body.mass * a_com, dtype=np.float64)
            i_w = body.inertia @ w_i
            n_i = np.asarray(body.inertia @ alpha_i + np.cross(w_i, i_w), dtype=np.float64)

            w_list.append(w_i)
            f_body.append(f_i)
            n_body.append(n_i)
            w_prev = w_i
            alpha_prev = alpha_i
            a_prev = a_i

        tau: FloatArray = np.empty(n, dtype=np.float64)
        f_next: FloatArray = np.zeros(3, dtype=np.float64)
        n_next: FloatArray = np.zeros(3, dtype=np.float64)

        for i in range(n - 1, -1, -1):
            body = bodies[i]
            f_tot = f_body[i].copy()
            n_tot = n_body[i] + np.cross(body.com, f_body[i])
            if i < n - 1:
                r_i_to_child = r_local_steps[i + 1]
                p_next = self.chain.origin_transforms[i + 1, :3, 3]
                f_child = r_i_to_child @ f_next
                n_child = r_i_to_child @ n_next + np.cross(p_next, f_child)
                f_tot = f_tot + f_child
                n_tot = n_tot + n_child
            tau[i] = float(np.dot(self.chain.axes[i], n_tot))
            f_next = f_tot
            n_next = n_tot

        return tau

    def gravity_and_potential(
        self,
        q_rad: Sequence[float] | FloatArray,
        *,
        extra_joint_positions: Mapping[str, float] | None = None,
    ) -> tuple[FloatArray, float]:
        """Return ``(gravity_torque_nm, gravitational_potential_j)`` for static pose ``q_rad``."""

        q = self.chain.validate_q(q_rad)
        tau = self.rnea_rigid(q, extra_joint_positions=extra_joint_positions)
        bodies = self._effective_link_inertias(extra_joint_positions)
        pose: FloatArray = np.eye(4, dtype=np.float64)
        potential = 0.0
        for i in range(self.dof):
            pose = pose @ self.chain.origin_transforms[i]
            rot = axis_angle_matrix(self.chain.axes[i], float(q[i]))
            pose[:3, :3] = pose[:3, :3] @ rot
            body = bodies[i]
            if body.mass > 0.0:
                com_world = pose[:3, :3] @ body.com + pose[:3, 3]
                potential -= body.mass * float(np.dot(self.gravity_vector, com_world))
        return tau, potential

    def gravity(
        self,
        q_rad: Sequence[float] | FloatArray,
        *,
        extra_joint_positions: Mapping[str, float] | None = None,
    ) -> FloatArray:
        """Return static gravity holding torque ``G(q)`` (Nm)."""

        tau, _ = self.gravity_and_potential(q_rad, extra_joint_positions=extra_joint_positions)
        return tau

    def joint_electromechanical_torque(
        self,
        qd_rad_s: Sequence[float] | FloatArray,
        qdd_rad_s2: Sequence[float] | FloatArray | None = None,
        *,
        include_armature: bool = True,
        include_damping: bool = True,
        include_friction: bool = True,
        friction_vel_eps: float = DEFAULT_FRICTION_VEL_EPS_RAD_S,
    ) -> FloatArray:
        """Compute motor-side reflected inertia, viscous damping, and smoothed Coulomb friction."""

        qd = self.chain.validate_q(qd_rad_s)
        qdd = np.zeros(self.dof, dtype=np.float64) if qdd_rad_s2 is None else self.chain.validate_q(qdd_rad_s2)
        tau: FloatArray = np.zeros(self.dof, dtype=np.float64)
        if include_armature:
            tau = tau + self.armature * qdd
        if include_damping:
            tau = tau + self.damping * qd
        if include_friction:
            eps = max(float(friction_vel_eps), 1e-6)
            tau = tau + self.frictionloss * np.tanh(qd / eps)
        return np.asarray(tau, dtype=np.float64)

    def inverse_dynamics(
        self,
        q_rad: Sequence[float] | FloatArray,
        qd_rad_s: Sequence[float] | FloatArray | None = None,
        qdd_rad_s2: Sequence[float] | FloatArray | None = None,
        *,
        include_armature: bool = True,
        include_damping: bool = True,
        include_friction: bool = True,
        friction_vel_eps: float = DEFAULT_FRICTION_VEL_EPS_RAD_S,
        extra_joint_positions: Mapping[str, float] | None = None,
    ) -> FloatArray:
        """Compute total required joint torque (rigid RNEA + joint electromechanical terms)."""

        q = self.chain.validate_q(q_rad)
        qd = np.zeros(self.dof, dtype=np.float64) if qd_rad_s is None else self.chain.validate_q(qd_rad_s)
        qdd = np.zeros(self.dof, dtype=np.float64) if qdd_rad_s2 is None else self.chain.validate_q(qdd_rad_s2)
        tau_rigid = self.rnea_rigid(q, qd, qdd, extra_joint_positions=extra_joint_positions)
        tau_joint = self.joint_electromechanical_torque(
            qd,
            qdd,
            include_armature=include_armature,
            include_damping=include_damping,
            include_friction=include_friction,
            friction_vel_eps=friction_vel_eps,
        )
        return np.asarray(tau_rigid + tau_joint, dtype=np.float64)

    def feedforward(
        self,
        q_rad: Sequence[float] | FloatArray,
        qd_rad_s: Sequence[float] | FloatArray | None = None,
        *,
        include_gravity: bool = True,
        include_damping: bool = True,
        include_friction: bool = False,
        friction_vel_eps: float = DEFAULT_FRICTION_VEL_EPS_RAD_S,
        extra_joint_positions: Mapping[str, float] | None = None,
    ) -> FloatArray:
        """Compute controller-side feedforward torque (default ``G(q) + b * qd``)."""

        q = self.chain.validate_q(q_rad)
        qd = np.zeros(self.dof, dtype=np.float64) if qd_rad_s is None else self.chain.validate_q(qd_rad_s)
        tau: FloatArray = np.zeros(self.dof, dtype=np.float64)
        if include_gravity:
            tau = tau + self.gravity(q, extra_joint_positions=extra_joint_positions)
        if include_damping or include_friction:
            tau = tau + self.joint_electromechanical_torque(
                qd,
                include_armature=False,
                include_damping=include_damping,
                include_friction=include_friction,
                friction_vel_eps=friction_vel_eps,
            )
        return np.asarray(tau, dtype=np.float64)

    def check_torque_limits(
        self,
        torques_nm: FloatArray,
        *,
        dt_s: float,
        overload_duration_s: float = 0.0,
    ) -> TorqueCheckResult:
        """Check ``torques_nm`` against ``effort_limits`` with configurable sustained duration."""

        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")
        if not math.isfinite(overload_duration_s) or overload_duration_s < 0.0:
            raise ValueError("overload_duration_s must be finite and non-negative")

        arr = np.asarray(torques_nm, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape[1] != self.dof or arr.shape[0] < 1:
            raise ValueError(f"torques_nm must have shape (N, {self.dof}), got {arr.shape}")

        abs_tau = np.abs(arr)
        peak: FloatArray = np.asarray(np.max(abs_tau, axis=0), dtype=np.float64)
        exceeded = abs_tau > self.effort_limits[None, :]

        max_run_ticks = 0
        first_trigger_tick: int | None = None
        trigger_joint: int | None = None
        req_ticks = 1 if overload_duration_s <= 0.0 else (int(math.floor(overload_duration_s / dt_s + 1e-12)) + 1)

        for j in range(self.dof):
            run = 0
            for k in range(arr.shape[0]):
                if bool(exceeded[k, j]):
                    run += 1
                    if run > max_run_ticks:
                        max_run_ticks = run
                    if run >= req_ticks:
                        if first_trigger_tick is None or k < first_trigger_tick:
                            first_trigger_tick = k
                            trigger_joint = j
                else:
                    run = 0

        if trigger_joint is None and bool(np.any(exceeded)):
            # Record worst exceeding joint for diagnostics even if below sustained duration threshold.
            ratios = peak / np.maximum(self.effort_limits, 1e-9)
            max_idx = int(np.argmax(ratios))
            if ratios[max_idx] > 1.0:
                trigger_joint = max_idx

        max_duration = float(max_run_ticks) * float(dt_s)
        passed = first_trigger_tick is None
        return TorqueCheckResult(
            passed=passed,
            peak_torque_nm=peak,
            effort_limits_nm=self.effort_limits.copy(),
            overload_joint=None if passed else trigger_joint,
            max_overload_duration_s=max_duration,
            first_overload_tick=first_trigger_tick,
        )

    @classmethod
    def from_urdf(
        cls,
        urdf_path: str | Path,
        joint_names: Sequence[str],
        *,
        robot_key: str = "custom",
        dynamics_profile: str = DYNAMICS_PROFILE_RAW,
        dynamics_calibration: Any | None = None,
        effort_limits: Sequence[float] | FloatArray | None = None,
        tcp_load: TcpLoad | None = None,
        gravity_direction: Sequence[float] | FloatArray = DEFAULT_GRAVITY_DIRECTION,
        asset_store: RepositoryAssetStore | None = None,
    ) -> ArmDynamicsChain:
        """Build an :class:`ArmDynamicsChain` directly from any URDF and joint name sequence."""

        resolved = Path(urdf_path).expanduser().resolve()
        nominal = load_nominal_chain(resolved, joint_names)
        chain = CalibratedKinematicsChain.from_nominal_chain(robot_key, nominal)
        return load_dynamics_chain(
            resolved,
            chain,
            dynamics_profile=dynamics_profile,
            dynamics_calibration=dynamics_calibration,
            effort_limits=effort_limits,
            tcp_load=tcp_load,
            gravity_direction=gravity_direction,
            asset_store=asset_store,
        )


def load_dynamics_chain(
    urdf_path: str | Path,
    chain: CalibratedKinematicsChain,
    *,
    dynamics_profile: str = DYNAMICS_PROFILE_RAW,
    dynamics_calibration: Any | None = None,
    effort_limits: Sequence[float] | FloatArray | None = None,
    tcp_load: TcpLoad | None = None,
    gravity_direction: Sequence[float] | FloatArray = DEFAULT_GRAVITY_DIRECTION,
    asset_store: RepositoryAssetStore | None = None,
) -> ArmDynamicsChain:
    """Parse URDF inertias and electromechanical parameters onto ``chain``."""

    resolved = Path(urdf_path).expanduser().resolve()
    root = ET.parse(str(resolved)).getroot()
    link_inertials = _parse_link_inertias(root)

    children_by_parent: dict[str, list[tuple[str, str, str, FloatArray, FloatArray]]] = {}
    joints_by_name: dict[str, ET.Element] = {}
    child_links: set[str] = set()
    for joint in root.findall("joint"):
        jname = joint.get("name", "")
        joints_by_name[jname] = joint
        parent_el = joint.find("parent")
        child_el = joint.find("child")
        if parent_el is None or child_el is None:
            continue
        parent = parent_el.get("link", "")
        child = child_el.get("link", "")
        child_links.add(child)
        jtype = joint.get("type", "fixed")
        origin = _origin_matrix_from_node(joint.find("origin"))
        axis_el = joint.find("axis")
        axis_raw = _parse_vec3(None if axis_el is None else axis_el.get("xyz"), (1.0, 0.0, 0.0))
        axis_norm = float(np.linalg.norm(axis_raw))
        axis = axis_raw / axis_norm if axis_norm > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        children_by_parent.setdefault(parent, []).append((jname, child, jtype, origin, axis))

    arm_joint_set = set(chain.joint_names)
    urdf_efforts: list[float] = []
    arm_child_links: list[str] = []
    for idx, jname in enumerate(chain.joint_names):
        jnode = joints_by_name.get(jname)
        if jnode is None:
            raise ValueError(f"{resolved}: arm joint {jname!r} not found")
        child_el = jnode.find("child")
        if child_el is None or not child_el.get("link"):
            raise ValueError(f"{resolved}: arm joint {jname!r} has no child link")
        arm_child_links.append(str(child_el.get("link")))
        limit_el = jnode.find("limit")
        effort_val: float | None = None
        if limit_el is not None and limit_el.get("effort") is not None:
            cand = abs(float(limit_el.get("effort", "0.0")))
            if math.isfinite(cand) and cand > 0.0:
                effort_val = cand
        if effort_val is None:
            if effort_limits is not None and idx < len(effort_limits):
                effort_val = abs(float(effort_limits[idx]))
            else:
                effort_val = math.inf
        urdf_efforts.append(effort_val)

    link_inertias: list[BodyInertia] = []
    extra_links: list[ArticulatedSubtreeLink] = []
    visited_links: set[str] = set()

    for arm_idx, root_child in enumerate(arm_child_links):
        folded = link_inertials.get(root_child, BodyInertia.zero())
        visited_links.add(root_child)

        def _walk_fixed(link_name: str, transform: FloatArray) -> None:
            nonlocal folded
            for jname, child_link, jtype, origin, axis in children_by_parent.get(link_name, []):
                if jname in arm_joint_set:
                    continue
                visited_links.add(child_link)
                child_transform = transform @ origin
                if jtype == "fixed":
                    child_iner = link_inertials.get(child_link, BodyInertia.zero())
                    if child_iner.mass > 0.0 or np.any(child_iner.inertia != 0.0):
                        folded = combine_body_inertias(folded, child_iner, child_transform)
                    _walk_fixed(child_link, child_transform)
                else:
                    seg = SubtreeSegment(
                        joint_name=jname,
                        joint_type=jtype,
                        origin_transform=child_transform,
                        axis=axis,
                    )
                    _walk_articulated(child_link, (seg,))

        def _walk_articulated(link_name: str, path: tuple[SubtreeSegment, ...]) -> None:
            iner = link_inertials.get(link_name, BodyInertia.zero())
            if iner.mass > 0.0 or np.any(iner.inertia != 0.0):
                extra_links.append(
                    ArticulatedSubtreeLink(
                        owner_arm_index=arm_idx,
                        link_name=link_name,
                        inertia=iner,
                        segments=path,
                    )
                )
            for jname, child_link, jtype, origin, axis in children_by_parent.get(link_name, []):
                if jname in arm_joint_set:
                    continue
                visited_links.add(child_link)
                seg = SubtreeSegment(
                    joint_name=jname,
                    joint_type=jtype,
                    origin_transform=origin,
                    axis=axis,
                )
                _walk_articulated(child_link, (*path, seg))

        _walk_fixed(root_child, np.eye(4, dtype=np.float64))
        link_inertias.append(folded)

    base_mass = sum(iner.mass for name, iner in link_inertials.items() if name not in visited_links)
    armature, damping, frictionloss = _resolve_electromechanical_params(
        chain.robot_key,
        chain.dof,
        dynamics_profile=dynamics_profile,
        dynamics_calibration=dynamics_calibration,
        asset_store=asset_store,
    )
    g_dir = _normalize_gravity_direction(gravity_direction)
    g_vec: FloatArray = np.asarray(g_dir * STANDARD_GRAVITY_M_S2, dtype=np.float64)

    return ArmDynamicsChain(
        chain=chain,
        link_inertias=tuple(link_inertias),
        extra_links=tuple(extra_links),
        effort_limits=np.asarray(urdf_efforts, dtype=np.float64),
        armature=armature,
        damping=damping,
        frictionloss=frictionloss,
        gravity_direction=g_dir,
        gravity_vector=g_vec,
        tcp_load=TcpLoad() if tcp_load is None else tcp_load,
        dynamics_profile=dynamics_profile,
        base_mass_kg=float(base_mass),
    )


__all__ = [
    "ArmDynamicsChain",
    "ArticulatedSubtreeLink",
    "BodyInertia",
    "DEFAULT_FRICTION_VEL_EPS_RAD_S",
    "DEFAULT_GRAVITY_DIRECTION",
    "STANDARD_GRAVITY_M_S2",
    "SubtreeSegment",
    "TcpLoad",
    "TorqueCheckResult",
    "combine_body_inertias",
    "load_dynamics_chain",
]

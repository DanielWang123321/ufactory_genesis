"""Genesis integration and symmetric split-drive servo adapter for Bio Gripper G2."""

from __future__ import annotations

from typing import Any

import numpy as np

from ufactory.simulation.bio_g2_controller import (
    DEFAULT_SERVO_PARAMETERS,
    BioG2ControlOutput,
    BioGripperG2Controller,
    ResolvedServoParameters,
    ServoParameters,
)
from ufactory.simulation.bio_g2_model import (
    BIO_G2_DT,
    LEFT_JOINT,
    RIGHT_JOINT,
    BioGripperG2Model,
    gap_to_q,
)
from ufactory.simulation.gripper_protocol import (
    GripperSetpointCommand,
    GripperSimCapabilities,
    GripperSimCommand,
    GripperSimSample,
    sim_capabilities_for,
)

DT = BIO_G2_DT
# Genesis solver tuple: (timeconst, dampratio, dmin, dmax, width, mid, power)
BIO_G2_CONTACT_SOL_PARAMS: tuple[float, ...] = (0.005, 1.0, 0.99, 0.99, 0.001, 0.5, 2.0)
BIO_G2_MIMIC_SOL_PARAMS: tuple[float, ...] = (0.005, 1.0, 0.95, 0.98, 0.001, 0.5, 2.0)

CONTACT_SOL_PARAMS = list(BIO_G2_CONTACT_SOL_PARAMS)
MIMIC_SOL_PARAMS = list(BIO_G2_MIMIC_SOL_PARAMS)

BIO_G2_MIMIC_EQUALITY_NAMES = frozenset(
    {
        "mimic_bio_gripper_g2_left_finger_joint_to_bio_gripper_g2_right_finger_joint",
    }
)


def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    if hasattr(value, "cpu"):
        return value.cpu().numpy()
    return np.asarray(value)


def configure_bio_g2_mimic_constraints(
    robot: Any,
    *,
    sol_params: tuple[float, ...] | list[float] = BIO_G2_MIMIC_SOL_PARAMS,
    contact_sol_params: tuple[float, ...] | list[float] | None = BIO_G2_CONTACT_SOL_PARAMS,
) -> int:
    """Configure mimic equality and optional gripper link contact solver parameters."""
    sol = np.asarray(sol_params, dtype=np.float64)
    count = 0
    for equality in getattr(robot, "equalities", ()):
        name = str(getattr(equality, "name", ""))
        if name in BIO_G2_MIMIC_EQUALITY_NAMES or "bio_gripper_g2" in name or not name:
            equality.set_sol_params(sol)
            count += 1
    if contact_sol_params is not None:
        c_sol = np.asarray(contact_sol_params, dtype=np.float64)
        for link in getattr(robot, "links", ()):
            if str(getattr(link, "name", "")).split("/")[-1].startswith("bio_gripper_g2_"):
                for geom in getattr(link, "geoms", ()):
                    geom.set_sol_params(c_sol)
    return count


def _resolve_joint(robot: Any, name: str) -> Any:
    joint_map = {j.name.split("/")[-1]: j for j in getattr(robot, "joints", ())}
    if name in joint_map:
        return joint_map[name]
    return robot.get_joint(name)


def configure_bio_g2_drive(
    robot: Any,
    parameters: ServoParameters | ResolvedServoParameters = DEFAULT_SERVO_PARAMETERS,
    *,
    damping: float = 0.0,
    frictionloss: float = 0.0,
    armature: float = 0.0,
) -> tuple[list[int], list[int]]:
    """Configure symmetric split-drive PD actuation across right and left fingers with mimic sync."""
    resolved = parameters if isinstance(parameters, ResolvedServoParameters) else parameters.resolved()
    right_idx = int(_resolve_joint(robot, RIGHT_JOINT).dofs_idx_local[0])
    left_idx = int(_resolve_joint(robot, LEFT_JOINT).dofs_idx_local[0])
    indices = [right_idx, left_idx]
    half_kp = 0.5 * float(resolved.kp_n_m)
    half_kv = 0.5 * float(resolved.kv_n_s_m)
    robot.set_dofs_kp([half_kp, half_kp], indices)
    robot.set_dofs_kv([half_kv, half_kv], indices)
    robot.set_dofs_damping([damping, damping], indices)
    robot.set_dofs_frictionloss([frictionloss, frictionloss], indices)
    if hasattr(robot, "set_dofs_armature"):
        robot.set_dofs_armature([armature, armature], indices)
    return list(indices), indices


class BioG2GenesisAdapter:
    """Low-level Genesis adapter for Bio Gripper G2 symmetric split-drive servo."""

    def __init__(
        self,
        entity: Any,
        parameters: ServoParameters | ResolvedServoParameters = DEFAULT_SERVO_PARAMETERS,
    ) -> None:
        resolved = parameters if isinstance(parameters, ResolvedServoParameters) else parameters.resolved()
        self.entity = entity
        self.parameters = resolved
        drive_idx, indices = configure_bio_g2_drive(entity, resolved)
        self.right = indices[0]
        self.left = indices[1]
        self.indices = indices
        self.drive_idx = drive_idx
        self.position_resets = 0
        self.last_servo = (gap_to_q(150.0), 0.0)
        self._fallback_q = (gap_to_q(150.0), -gap_to_q(150.0))

    def state(self) -> tuple[float, float, float, float]:
        if not hasattr(self.entity, "get_dofs_position"):
            return self._fallback_q[0], 0.0, self._fallback_q[1], 0.0
        q = to_numpy(self.entity.get_dofs_position(self.indices)).reshape(-1)
        v = to_numpy(self.entity.get_dofs_velocity(self.indices)).reshape(-1)
        return float(q[0]), float(v[0]), float(q[1]), float(v[1])

    def set_force_limit(self, limit_n: float) -> None:
        finger_limit = 0.5 * float(limit_n)
        self.entity.set_dofs_force_range([-finger_limit, -finger_limit], [finger_limit, finger_limit], self.indices)

    def servo(self, position_m: float, velocity_m_s: float) -> None:
        pos = float(position_m)
        vel = float(velocity_m_s)
        self.last_servo = (pos, vel)
        self._fallback_q = (pos, -pos)
        if hasattr(self.entity, "control_dofs_position_velocity"):
            self.entity.control_dofs_position_velocity([pos, -pos], [vel, -vel], self.indices)
        elif hasattr(self.entity, "control_dofs_position"):
            self.entity.control_dofs_position([pos, -pos], self.indices)

    def initialize(self, q_m: float) -> None:
        self.position_resets += 1
        self._fallback_q = (float(q_m), -float(q_m))
        self.entity.set_dofs_position([q_m, -q_m], self.indices)
        if hasattr(self.entity, "set_dofs_velocity"):
            self.entity.set_dofs_velocity([0.0, 0.0], self.indices)

    def drive_force(self) -> tuple[float, float]:
        values = to_numpy(self.entity.get_dofs_control_force(self.indices)).reshape(-1)
        return float(values[0]), float(values[1])


GenesisAdapter = BioG2GenesisAdapter


class BioG2GenesisController:
    """High-level single-environment Bio Gripper G2 controller aligned with G2GenesisController."""

    def __init__(
        self,
        robot: Any,
        *,
        initial_position_mm: float = 150.0,
        parameters: ServoParameters = DEFAULT_SERVO_PARAMETERS,
    ) -> None:
        self.robot = robot
        self.model = BioGripperG2Model.load()
        self.adapter = BioG2GenesisAdapter(robot, parameters)
        self.controller = BioGripperG2Controller(self.adapter, parameters)
        self.drive_idx = list(self.adapter.indices)
        self.all_dof_idx = list(self.adapter.indices)
        self.output: BioG2ControlOutput | None = None
        self.reset(initial_position_mm)

    @property
    def capabilities(self) -> GripperSimCapabilities:
        """Static lead-screw parallel simulation capability descriptor."""
        return sim_capabilities_for("bio_gripper_g2")

    def gap_mm(self) -> float:
        return float(self.controller.telemetry()["gap_mm"])

    def reset(self, position_mm: float | GripperSimCommand | None = 150.0) -> None:
        if position_mm is None:
            gap_mm = 150.0
        elif isinstance(position_mm, GripperSetpointCommand):
            gap_mm = float(position_mm.gap_mm)
        elif isinstance(position_mm, (int, float)) and not isinstance(position_mm, bool):
            gap_mm = float(position_mm)
        else:
            raise TypeError(
                "BioG2GenesisController.reset expects gap_mm or GripperSetpointCommand "
                f"(ContinuousGripperCommand), got {type(position_mm).__name__}"
            )
        self.controller.reset(gap_mm)
        self.output = None

    def send_command(self, cmd: GripperSimCommand) -> None:
        if not isinstance(cmd, GripperSetpointCommand):
            raise TypeError(
                f"{type(self).__name__} requires GripperSetpointCommand (ContinuousGripperCommand), "
                f"got {type(cmd).__name__}"
            )
        # Route through self.command so fault-injection tests monkeypatching .command() continue working.
        self.command(
            cmd.gap_mm,
            speed_percent=cmd.speed_percent,
            force_percent=cmd.force_percent,
            speed_mm_s=cmd.speed_mm_s,
        )

    def command(
        self,
        position_mm: float,
        speed_percent: float | None = None,
        force_percent: float = 50.0,
        *,
        speed_mm_s: float | None = None,
        speed_rpm: float | None = None,
    ) -> None:
        self.controller.command(
            position_mm,
            speed_mm_s=speed_mm_s,
            force_percent=force_percent,
            speed_percent=speed_percent,
            speed_rpm=speed_rpm,
        )

    def pause(self) -> None:
        self.controller.pause()

    def resume(self) -> None:
        self.controller.resume()

    def apply(self, dt: float = BIO_G2_DT) -> BioG2ControlOutput:
        self.output = self.controller.apply(dt)
        return self.output

    def telemetry(self) -> dict:
        return self.controller.telemetry()

    def sample_state(self) -> GripperSimSample:
        """Read current simulated Bio G2 gap and servo telemetry."""
        telemetry = self.telemetry()
        return GripperSimSample(
            actuation_kind=self.capabilities.actuation_kind,
            gap_mm=float(telemetry["gap_mm"]),
            extra=telemetry,
        )

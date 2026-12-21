"""Shared pure-CPU fake collaborators for manipulation workflow tests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ufactory.kinematics.orientation import GRIPPER_DOWN_QUAT_XYZW
from ufactory.kinematics.tcp_offset import pose_flange_to_tcp, pose_tcp_to_flange
from ufactory.safety.interfaces import CollisionResult


class _StubCollision:
    """Pure-CPU MuJoCo-free CollisionBackend stub returning safe clearances."""

    def check(self, q_rad: np.ndarray, *, stage: str, gripper_drive: float | None = None) -> CollisionResult:
        del q_rad, stage, gripper_drive
        return CollisionResult(colliding=False, min_distance_m=0.08)

    def check_all(
        self, q_rad: np.ndarray, *, stage: str, gripper_drive: float | None = None
    ) -> tuple[CollisionResult, ...]:
        del q_rad, stage, gripper_drive
        return (CollisionResult(colliding=False, min_distance_m=0.08),)


class _FastStepClock:
    """Deterministic clock advancing by each wait deadline so real loops finish immediately."""

    def __init__(self) -> None:
        self._now_ns = 1_000_000_000

    def monotonic_ns(self) -> int:
        return self._now_ns

    def wait_until_ns(self, deadline_ns: int) -> None:
        if deadline_ns > self._now_ns:
            self._now_ns = deadline_ns


class _FakeControllerArm:
    """Fake XArmAPI tracking controller calls, mode transitions, TCP offset, and virtual simulation."""

    def __init__(
        self,
        *,
        kinematics: Any,
        q_start: np.ndarray,
        tcp_offset_mm_rad: np.ndarray,
        device_type: int = 6,
        serial: str = "XI130606XXXXXX",
        events: list[str] | None = None,
    ) -> None:
        self.kinematics = kinematics
        self.physical_q = np.asarray(q_start, dtype=np.float64).copy()
        self.virtual_q = self.physical_q.copy()
        self.connected = True
        self.error_code = 0
        self.warn_code = 0
        self.state = 2
        self.mode = 0
        self.axis = int(self.physical_q.size)
        self.device_type = device_type
        self.serial = serial
        self.tcp_offset = np.asarray(tcp_offset_mm_rad, dtype=np.float64).tolist()
        self.is_simulation_robot = False
        self.allow_approx_motion = False
        self.events = events if events is not None else []
        self.fail_on_servo_angle_j = False
        self.drift_after_sdk_sim = False
        self.fail_on_execute_sample: int | None = None
        self._servo_sample_counter = 0

    def _active_q(self) -> np.ndarray:
        return self.virtual_q if self.is_simulation_robot else self.physical_q

    def _set_active_q(self, value: np.ndarray) -> None:
        arr = np.asarray(value, dtype=np.float64).copy()
        if self.is_simulation_robot:
            self.virtual_q = arr
        else:
            self.physical_q = arr

    def get_robot_sn(self) -> tuple[int, str]:
        self.events.append("arm.get_robot_sn")
        return 0, self.serial

    def get_tcp_offset(self) -> tuple[int, list[float]]:
        self.events.append("arm.get_tcp_offset")
        return 0, list(self.tcp_offset)

    def get_err_warn_code(self) -> tuple[int, list[int]]:
        return 0, [self.error_code, self.warn_code]

    def get_state(self) -> tuple[int, int]:
        return 0, self.state

    def get_servo_angle(self, is_radian: bool = True) -> tuple[int, list[float]]:
        del is_radian
        return 0, self._active_q().tolist()

    def get_position(self, is_radian: bool = True) -> tuple[int, list[float]]:
        del is_radian
        q = self._active_q()
        flange_m = np.asarray(self.kinematics.forward(q), dtype=np.float64).reshape(7)[:3]
        tcp_pose = pose_flange_to_tcp([*(flange_m * 1000.0).tolist(), np.pi, 0.0, 0.0], self.tcp_offset)
        return 0, tcp_pose.tolist()

    def get_allow_approx_motion(self) -> tuple[int, bool]:
        self.events.append("arm.get_allow_approx_motion")
        return 0, self.allow_approx_motion

    def set_allow_approx_motion(self, enabled: bool) -> int:
        self.allow_approx_motion = bool(enabled)
        self.events.append(f"arm.set_allow_approx_motion({self.allow_approx_motion})")
        return 0

    def motion_enable(self, enable: bool = True) -> int:
        self.events.append(f"arm.motion_enable({bool(enable)})")
        return 0

    def set_mode(self, mode: int) -> int:
        self.mode = int(mode)
        self.events.append(f"arm.set_mode({self.mode})")
        return 0

    def set_state(self, state: int) -> int:
        requested = int(state)
        self.state = 2 if requested == 0 else requested
        self.events.append(f"arm.set_state({requested})")
        return 0

    def set_simulation_robot(self, enabled: bool) -> int:
        self.is_simulation_robot = bool(enabled)
        self.events.append(f"arm.set_simulation_robot({self.is_simulation_robot})")
        if not self.is_simulation_robot and self.drift_after_sdk_sim:
            self.physical_q = self.physical_q + 0.05
        return 0

    def set_servo_angle(self, angle: Any, speed: float, mvacc: float, wait: bool = True, is_radian: bool = True) -> int:
        del speed, mvacc, wait, is_radian
        self.events.append("arm.set_servo_angle")
        self._set_active_q(np.asarray(angle, dtype=np.float64))
        return 0

    def set_position(
        self,
        *pose: float,
        speed: float = 100.0,
        mvacc: float = 500.0,
        wait: bool = True,
        is_radian: bool = True,
    ) -> int:
        del speed, mvacc, wait, is_radian
        self.events.append("arm.set_position")
        flange_pose = pose_tcp_to_flange(pose[:6], self.tcp_offset)
        target = np.concatenate((np.asarray(flange_pose[:3]) / 1000.0, np.asarray(GRIPPER_DOWN_QUAT_XYZW)))
        q_sol = np.asarray(self.kinematics.inverse(target, self._active_q()), dtype=np.float64)
        self._set_active_q(q_sol)
        return 0

    def set_servo_angle_j(
        self,
        angles: Any,
        speed: float = 0,
        mvacc: float = 0,
        mvtime: float = 0,
        is_radian: bool = True,
    ) -> int:
        del speed, mvacc, mvtime, is_radian
        if not self.is_simulation_robot:
            self._servo_sample_counter += 1
            if self.fail_on_execute_sample is not None and self._servo_sample_counter >= self.fail_on_execute_sample:
                return 9
        else:
            if self.fail_on_servo_angle_j:
                return 9
        self._set_active_q(np.asarray(angles, dtype=np.float64))
        return 0

    def set_servo_cartesian(
        self,
        mvpose: Any,
        speed: float = 0,
        mvacc: float = 0,
        mvtime: float = 0,
        is_radian: bool = True,
    ) -> int:
        del speed, mvacc, mvtime, is_radian
        if not self.is_simulation_robot:
            self._servo_sample_counter += 1
            if self.fail_on_execute_sample is not None and self._servo_sample_counter >= self.fail_on_execute_sample:
                return 9
        else:
            if self.fail_on_servo_angle_j:
                return 9
        flange_pose = pose_tcp_to_flange(mvpose, self.tcp_offset)
        target = np.concatenate((np.asarray(flange_pose[:3]) / 1000.0, np.asarray(GRIPPER_DOWN_QUAT_XYZW)))
        q_sol = np.asarray(self.kinematics.inverse(target, self._active_q()), dtype=np.float64)
        self._set_active_q(q_sol)
        return 0

    def get_gripper_err_code(self) -> tuple[int, int]:
        return 0, 0

    def set_gripper_enable(self, enable: bool) -> int:
        del enable
        self.events.append("arm.set_gripper_enable")
        return 0

    def set_gripper_mode(self, mode: int) -> int:
        del mode
        return 0

    def set_gripper_g2_position(self, pos: float, wait: bool = False) -> int:
        del pos, wait
        return 0

    def disconnect(self) -> None:
        self.events.append("arm.disconnect")
        self.connected = False


@dataclass
class _MirrorProbe:
    started: int = 0
    primed: int = 0
    ticks: int = 0
    held: int = 0
    closed: int = 0
    events: list[str] | None = None

    def make_session(self) -> Any:
        probe = self
        events = self.events if self.events is not None else []
        probe.started += 1
        events.append("mirror.start")

        class _Session:
            @property
            def on_tick(self) -> Callable[..., Any]:
                def _tick(_segment: Any, _idx: int) -> None:
                    probe.ticks += 1

                return _tick

            def after_prime(self, program: Any) -> None:
                del program
                probe.primed += 1
                events.append("mirror.after_prime")

            def hold_after_execution(self) -> None:
                probe.held += 1
                events.append("mirror.hold_after_execution")

            def close(self) -> None:
                probe.closed += 1
                events.append("mirror.close")

        return _Session()

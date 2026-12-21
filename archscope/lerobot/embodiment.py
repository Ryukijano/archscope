"""The robot adapter for a LeRobot simulator: a LeRobot policy's actions go to the simulator unchanged.

The state and action kinds name the column counts, so a policy trained for a different robot is refused before
it runs. The station names this adapter in its ``StationInfo``; the app builds it from that description alone.
"""

from __future__ import annotations

import math

import numpy as np

from archscope.lerobot.robots import ROBOTS, SimRobot
from archscope.robot.interfaces import Embodiment
from archscope.robot.types import ArmPose, StationInfo

JOG_STEP_M = 0.006  # gripper travel per control step while jogging, about half the controller's top speed
SETTLE_STEPS = 4
GRIP_STEPS = 12  # LIBERO's gripper needs about half a second to open or close


def state_kind(n: int) -> str:
    return f"lerobot.state.{n}"


def action_kind(n: int) -> str:
    return f"lerobot.action.{n}"


class LeRobotRobot(Embodiment):
    def __init__(self, station: StationInfo) -> None:
        super().__init__(station)
        env = station.simulator.removeprefix("LeRobot ").split(" ", 1)[0]
        self.robot: SimRobot | None = ROBOTS.get(env)
        self.state_kind = state_kind(len(station.dof_names))
        self.action_kinds = (action_kind(len(station.actions)),)
        self.state_meaning = ", ".join(station.dof_names)
        self.can_jog = self.robot is not None and self.robot.position is not None
        self.arms = ("arm",) if self.can_jog else ()
        self.last_action: np.ndarray | None = None

    def state(self, joints: np.ndarray) -> np.ndarray:
        return np.asarray(joints, np.float32)

    def plan(
        self, chunk: np.ndarray, kind: str, state: np.ndarray, joints: np.ndarray, previous: np.ndarray | None
    ) -> np.ndarray:
        chunk = np.asarray(chunk, np.float32)
        self.last_action = chunk[-1]
        return chunk

    def hold(self, joints: np.ndarray) -> np.ndarray:
        if self.robot is None or not self.robot.hold:
            raise NotImplementedError(f"holding still is not defined for {self.info.simulator}")
        return self.robot.hold_action(joints, self.last_action)[None]

    def poses(self, joints: np.ndarray) -> dict[str, ArmPose]:
        if self.robot is None or self.robot.position is None:
            return {}
        state = np.asarray(joints, np.float64)
        position = tuple(round(float(state[i]), 4) for i in self.robot.position)
        return {"arm": ArmPose(pos=position, gripper=round(self.robot.opening(state), 3))}  # type: ignore[arg-type]

    def jog(self, joints: np.ndarray, arm: str, delta: np.ndarray, grip: float | None) -> np.ndarray:
        if not self.can_jog or self.robot is None:
            raise NotImplementedError(f"jogging is not defined for {self.info.simulator}")
        robot = self.robot
        assert robot.gripper_action is not None
        hold = robot.hold_action(joints, self.last_action)
        if grip is not None:
            hold[robot.gripper_action] = 1.0 if grip < 0.5 else -1.0
        steps = max(1, math.ceil(float(np.abs(delta).max()) / JOG_STEP_M))
        rows = np.repeat(hold[None], steps + (GRIP_STEPS if grip is not None else SETTLE_STEPS), axis=0)
        rows[:steps, :3] = np.asarray(delta, np.float32) / steps / robot.delta_scale_m
        self.last_action = rows[-1]
        return rows

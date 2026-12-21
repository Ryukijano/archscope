"""What each LeRobot simulator's state and action columns mean, for display, holding still and jogging.

Kept free of LeRobot imports, so the app's robot adapter can read it in a process without LeRobot installed.
A simulator missing here still runs: its columns are numbered, and holding still and jogging are unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimRobot:
    """``hold`` is how to keep the robot still: ``delta`` sends zero motion with the gripper unchanged (end-effector
    delta control), ``state`` sends the current state back as the target (joint position control)."""

    robot: str
    state_names: tuple[str, ...]
    action_names: tuple[str, ...]
    hold: str
    gripper_action: int | None = None  # the action column that opens (-1) and closes (+1) the gripper
    position: tuple[int, int, int] | None = None  # state columns of the gripper's position, metres
    fingers: tuple[int, int] | None = None  # state columns of the two finger joints
    finger_span_m: float = 0.08
    # How far the gripper moves per control step while a unit position action is held. LIBERO's controller
    # follows a delta command partway each step; measured there, a held action of 1 moves it about 1.2 cm.
    delta_scale_m: float = 0.012

    def hold_action(self, state: np.ndarray, last_action: np.ndarray | None) -> np.ndarray:
        state = np.asarray(state, np.float32)
        if self.hold == "state":
            return state[: len(self.action_names)].copy()
        if self.hold == "delta":
            action = np.zeros(len(self.action_names), np.float32)
            if self.gripper_action is not None:
                action[self.gripper_action] = -1.0 if last_action is None else last_action[self.gripper_action]
            return action
        raise NotImplementedError(f"holding still is not defined for {self.robot}")

    def opening(self, state: np.ndarray) -> float:
        """How open the gripper is, 0 closed to 1 open, from its finger joints."""
        if self.fingers is None:
            return 0.0
        left, right = (float(state[i]) for i in self.fingers)
        return float(np.clip((left - right) / self.finger_span_m, 0.0, 1.0))


_ALOHA_JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")
_ALOHA = tuple(f"{side}_{joint}" for side in ("left", "right") for joint in _ALOHA_JOINTS)

ROBOTS: dict[str, SimRobot] = {
    "libero": SimRobot(
        robot="Franka Panda, end-effector delta control (LIBERO)",
        state_names=("x", "y", "z", "rot_x", "rot_y", "rot_z", "finger_left", "finger_right"),
        action_names=("dx", "dy", "dz", "drot_x", "drot_y", "drot_z", "gripper"),
        hold="delta",
        gripper_action=6,
        position=(0, 1, 2),
        fingers=(6, 7),
    ),
    "aloha": SimRobot(
        robot="ALOHA: two ViperX arms, joint position control",
        state_names=_ALOHA,
        action_names=_ALOHA,
        hold="state",
    ),
}


def numbered(env: str, state_dim: int, action_dim: int) -> SimRobot:
    """Column names for a simulator not in ``ROBOTS``."""
    return SimRobot(
        robot=f"LeRobot {env} simulator",
        state_names=tuple(f"state[{i}]" for i in range(state_dim)),
        action_names=tuple(f"action[{i}]" for i in range(action_dim)),
        hold="",
    )

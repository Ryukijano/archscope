"""The YAM bimanual robot, using Ora's own kinematics (``omni_yam.kinematics`` from Ora's ``serving/sglang``).

Joints (14): left joint1..6, left gripper, right joint1..6, right gripper; grippers 0..1.
State and action (20): per arm, gripper position (3), Rot6D rotation (6), opening (1).
"""

from __future__ import annotations

import numpy as np

from archscope.robot.interfaces import Embodiment
from archscope.robot.types import ArmPose, StationInfo

IDENTITY_ROT6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
ARM_OFFSETS = {"left": 0, "right": 10}
STATE_KIND = "yam_bimanual_eef_rot6d_20"
JOG_STEPS = 5


class YamBimanual(Embodiment):
    state_kind = STATE_KIND
    action_kinds = (f"{STATE_KIND}_chunk_relative",)
    arms = tuple(ARM_OFFSETS)
    state_meaning = "per arm: gripper position (3), rotation (6), opening (1)"
    can_jog = True

    def __init__(self, station: StationInfo) -> None:
        super().__init__(station)
        from omni_yam.kinematics import YamKinematics

        self.kinematics = YamKinematics(control_dt=station.control_dt)

    def state(self, joints):
        return np.asarray(self.kinematics.encoder.encode(np.asarray(joints, np.float64)), np.float32)

    def plan(self, chunk, kind, state, joints, previous):
        knots, _ = self.kinematics.plan(
            np.asarray(chunk, np.float64), np.asarray(state, np.float64), np.asarray(joints, np.float64), previous
        )
        return np.asarray(knots, np.float64)

    def poses(self, joints):
        state = self.state(joints)
        return {
            arm: ArmPose(pos=tuple(state[o : o + 3].round(4).tolist()), gripper=round(float(state[o + 9]), 3))
            for arm, o in ARM_OFFSETS.items()
        }

    def jog(self, joints, arm, delta, grip):
        if arm not in ARM_OFFSETS:
            raise ValueError(f"unknown arm {arm!r}")
        joints = np.asarray(joints, np.float64)
        state = np.asarray(self.state(joints), np.float64)
        chunk = np.zeros((JOG_STEPS, 20))
        for o in ARM_OFFSETS.values():  # positions and rotations are relative to the current pose, grippers absolute
            chunk[:, o + 3 : o + 9] = IDENTITY_ROT6D
            chunk[:, o + 9] = state[o + 9]
        o = ARM_OFFSETS[arm]
        chunk[:, o : o + 3] = np.linspace(1 / JOG_STEPS, 1.0, JOG_STEPS)[:, None] * np.asarray(delta, np.float64)
        if grip is not None:
            chunk[:, o + 9] = float(np.clip(grip, 0.0, 1.0))
        return self.plan(chunk, self.action_kinds[0], state, joints, None)

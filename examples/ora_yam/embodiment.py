"""The YAM bimanual robot for archscope, using Ora's own kinematics (``omni_yam.kinematics``).

Joint vector (14): ``[left joint1..6, left gripper, right joint1..6, right gripper]``, gripper 0..1.
State and action (20): per arm, gripper position (3), Rot6D rotation (6), opening (1).
Needs Ora's ``serving/sglang`` on the path (``run.sh app`` sets it).
"""

from __future__ import annotations

import numpy as np

from archscope.robot.interfaces import Embodiment

IDENTITY_ROT6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
ARMS = {"left": 0, "right": 10}  # offset of each arm in the 20-D state
STATE_KIND = "yam_bimanual_eef_rot6d_20"


class YamBimanual(Embodiment):
    state_kind = STATE_KIND
    action_kinds = (f"{STATE_KIND}_chunk_relative",)

    def __init__(self, station_info: dict) -> None:
        super().__init__(station_info)
        from omni_yam.kinematics import YamKinematics

        self.kin = YamKinematics(control_dt=station_info["control_dt"])

    def describe(self) -> dict:
        robot = self.info.get("robot", {})
        return {"name": robot.get("name", "YAM"), "summary": robot.get("summary", ""),
                "arms": [{"name": a} for a in ARMS], "state": "per arm: gripper position (3), rotation (6), opening (1)"}

    def state(self, joints):
        return np.asarray(self.kin.encoder.encode(np.asarray(joints, np.float64)), np.float32)

    def plan(self, chunk, kind, state, joints, previous):
        knots, _stationary = self.kin.plan(np.asarray(chunk, np.float64), np.asarray(state, np.float64),
                                           np.asarray(joints, np.float64), previous)
        return np.asarray(knots, np.float64)

    def hold(self, joints):
        return np.asarray(joints, np.float64)[None].repeat(5, 0)

    def arms(self, joints):
        s = self.state(joints)
        return {a: {"pos": s[o:o + 3].round(4).tolist(), "gripper": round(float(s[o + 9]), 3)} for a, o in ARMS.items()}

    def jog(self, joints, arm, delta, grip):
        if arm not in ARMS:
            raise RuntimeError(f"unknown arm {arm!r}")
        joints = np.asarray(joints, np.float64)
        state = np.asarray(self.state(joints), np.float64)
        chunk = np.zeros((5, 20))
        for o in ARMS.values():  # chunk values are relative to the current pose, grippers absolute
            chunk[:, o + 3:o + 9] = IDENTITY_ROT6D
            chunk[:, o + 9] = state[o + 9]
        o = ARMS[arm]
        chunk[:, o:o + 3] = np.linspace(np.asarray(delta, float) / 5, np.asarray(delta, float), 5)
        if grip is not None:
            chunk[:, o + 9] = float(np.clip(grip, 0.0, 1.0))
        return self.plan(chunk, self.action_kinds[0], state, joints, None)

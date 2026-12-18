"""The two things you write to bring a new model or a new robot: a ``Policy`` and an ``Embodiment``.

A **policy** turns an observation (camera frames, a state vector, a prompt)
into a turn: an action chunk, some text, or "done". It declares what it
needs in ``describe()``: camera keys and sizes, the state it expects, the
action it emits. If it is a torch model, ``module()`` hands it to archscope,
which then shows its architecture and per-step activations with no extra code.

An **embodiment** is the robot side of the bridge: how joint positions become
the state the policy reads, and how the policy's action becomes joint targets
the simulator plays. Inverse kinematics, gripper scaling and pose
conventions live here.

Kinds are free-form strings that must match between the two
(e.g. ``joint_pos`` or ``eef_rot6d_bimanual``); the app refuses to start an
episode when they do not.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class Policy:
    """Subclass and implement ``describe``, ``reset`` and ``act``; ``module`` is optional."""

    def describe(self) -> dict:
        """What the policy is and what it needs. Required keys:

        ``name``; ``inputs.cameras``: list of ``{"key", "height", "width"}``;
        ``inputs.state``: ``{"kind", "dim"}``; ``action``: ``{"kind", "dim", "chunk_steps"}``.
        Optional: ``runtime``, ``backbone``, ``parameters``, ``action.meaning``,
        ``action.paths`` (``[{"name", "x", "y"}]`` columns to draw as a top-down path),
        ``turns`` (a sentence for each of ``action``/``text``/``done``).
        """
        raise NotImplementedError

    def reset(self) -> None:
        """A new episode starts; forget any history."""

    def act(self, images: dict[str, np.ndarray], state: np.ndarray, prompt: str) -> dict:
        """One turn. Return ``{"turn": "action"|"text"|"done", "chunk": (steps, dim) array or None}`` plus any of:

        ``text`` (what the model wrote), ``tokens`` (list of str, e.g. action token ids),
        ``boxes`` (``[{"camera", "label", "box": [x0, y0, x1, y1] in 0..1}]``),
        ``input`` (dict of counts to show, e.g. prompt tokens), ``timings`` (ms).
        """
        raise NotImplementedError

    def module(self) -> Any:
        """The torch.nn.Module to explain, or None."""
        return None


class Embodiment:
    """Subclass for a robot. ``station_info`` is what the simulator reported about itself."""

    state_kind: str = "joint_pos"
    action_kinds: tuple[str, ...] = ("joint_pos",)

    def __init__(self, station_info: dict) -> None:
        self.info = station_info

    def describe(self) -> dict:
        """``{"name", "summary", "arms": [{"name"}], "state": "<what the state vector holds>"}`` for the page."""
        return {"name": self.info.get("robot", {}).get("name", "robot"), "summary": "", "arms": [], "state": self.state_kind}

    def state(self, joints: np.ndarray) -> np.ndarray:
        """The policy's state vector for these joint positions."""
        raise NotImplementedError

    def plan(self, chunk: np.ndarray, kind: str, state: np.ndarray, joints: np.ndarray, previous) -> np.ndarray:
        """Joint targets, one row per control step, for this action chunk."""
        raise NotImplementedError

    def hold(self, joints: np.ndarray) -> np.ndarray:
        """Joint targets that keep the robot where it is for one chunk (used on text and done turns)."""
        return np.asarray(joints, dtype=np.float64)[None]

    def arms(self, joints: np.ndarray) -> dict[str, dict]:
        """``{arm: {"pos": [x, y, z] metres, "gripper": 0..1}}`` for display. Empty if not meaningful."""
        return {}

    def jog(self, joints: np.ndarray, arm: str, delta, grip) -> np.ndarray | None:
        """Joint targets that move one arm's gripper by ``delta`` metres and/or set its opening; None if unsupported."""
        return None


def check_compatible(policy: dict, embodiment: Embodiment, cameras: list[dict]) -> list[str]:
    """Reasons this policy cannot drive this robot, or an empty list."""
    problems = []
    have = {c["key"] for c in cameras}
    for cam in policy.get("inputs", {}).get("cameras", []):
        if cam["key"] not in have:
            problems.append(f"policy needs camera {cam['key']!r}; the station has {sorted(have)}")
    state = policy.get("inputs", {}).get("state", {})
    if state.get("kind") and state["kind"] != embodiment.state_kind:
        problems.append(f"policy reads state {state['kind']!r}; the robot provides {embodiment.state_kind!r}")
    action = policy.get("action", {})
    if action.get("kind") and action["kind"] not in embodiment.action_kinds:
        problems.append(f"policy emits {action['kind']!r}; the robot accepts {list(embodiment.action_kinds)}")
    return problems

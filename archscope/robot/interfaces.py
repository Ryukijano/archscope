"""The three things that plug into archscope: a policy, a robot adapter (embodiment) and a station (simulator).

A **policy** turns camera frames, a state vector and a prompt into a ``Turn``.
If it is a torch model, ``module()`` hands it to archscope, which then shows its
architecture and per-step activations.

An **embodiment** converts between the simulator's joint positions and the
policy's state and actions: inverse kinematics, gripper scaling and pose
conventions live here.

A **station** simulates and renders. Physics should advance only inside
``play`` and ``step`` (or while free-run is on), so a slow policy pauses the
world instead of letting it drift.

Kinds are free-form strings that must match between policy and embodiment;
``check_compatible`` refuses a pairing that does not.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from archscope.robot.types import (
    ArmPose,
    Body,
    CameraGeometry,
    Observation,
    PolicySpec,
    RobotState,
    StationInfo,
    Turn,
)


class Policy:
    def describe(self) -> PolicySpec:
        raise NotImplementedError

    def reset(self) -> None:
        """A new episode starts: forget any history."""

    def act(self, images: dict[str, np.ndarray], state: np.ndarray, prompt: str) -> Turn:
        """Decide one turn. A policy that marks any of its cameras ``depth=True`` is called with two more keyword
        arguments: ``depth`` (camera key -> float32 metres) and ``geometry`` (camera key -> ``CameraGeometry``)."""
        raise NotImplementedError

    def module(self) -> Any:
        """The torch.nn.Module to explain, or None."""
        return None


class Embodiment:
    state_kind: str
    action_kinds: tuple[str, ...]
    arms: tuple[str, ...] = ()
    state_meaning: str = ""
    can_jog: bool = False

    def __init__(self, station: StationInfo) -> None:
        self.info = station

    def state(self, joints: np.ndarray) -> np.ndarray:
        """The policy's state vector for these joint positions."""
        raise NotImplementedError

    def plan(
        self, chunk: np.ndarray, kind: str, state: np.ndarray, joints: np.ndarray, previous: np.ndarray | None
    ) -> np.ndarray:
        """Joint targets, one row per control step, for an action chunk."""
        raise NotImplementedError

    def hold(self, joints: np.ndarray) -> np.ndarray:
        """Joint targets that keep the robot still for one chunk (used on text and done turns)."""
        return np.repeat(np.asarray(joints, np.float64)[None], 5, axis=0)

    def poses(self, joints: np.ndarray) -> dict[str, ArmPose]:
        """Each arm's gripper position (metres) and opening, for display."""
        return {}

    def jog(self, joints: np.ndarray, arm: str, delta: np.ndarray, grip: float | None) -> np.ndarray:
        """Joint targets that move one gripper by ``delta`` metres and/or set its opening. Requires ``can_jog``."""
        raise NotImplementedError


class Station:
    def info(self) -> StationInfo:
        raise NotImplementedError

    def reset(self, full: bool = False) -> RobotState:
        """Robot to its home pose; ``full`` also restores every object."""
        raise NotImplementedError

    def observe(self, depth: tuple[str, ...] = ()) -> Observation:
        """Camera frames and joints now. Depth is rendered only for the cameras named in ``depth``; camera geometry
        is included for every camera that has it."""
        raise NotImplementedError

    def play(self, knots: np.ndarray) -> RobotState:
        """Track ``knots`` (one joint vector per control step), advancing physics as it goes."""
        raise NotImplementedError

    def state(self) -> RobotState:
        raise NotImplementedError

    def step(self, seconds: float) -> RobotState:
        """Advance physics with the joint targets held."""
        raise NotImplementedError

    def set_free_run(self, on: bool) -> None:
        raise NotImplementedError

    def bodies(self) -> list[Body]:
        raise NotImplementedError

    def set_body(self, name: str, pos: list[float]) -> None:
        raise NotImplementedError

    def view(self, quality: int = 80) -> bytes:
        """A JPEG from a third-person camera, for people (the policy never sees it)."""
        raise NotImplementedError

    def set_view(self, eye: list[float], target: list[float]) -> None:
        raise NotImplementedError

    def view_geometry(self) -> CameraGeometry | None:
        """The third-person camera's intrinsics and pose, so the app can draw on its image; None if unknown."""
        return None


class PolicyService(Protocol):
    """A hosted policy as the app uses it, in this process (``PolicyHost``) or another (``RemotePolicy``)."""

    def info(self) -> PolicySpec: ...

    def graph(self) -> dict[str, Any] | None: ...

    def reset(self) -> None: ...

    def act(
        self,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        prompt: str,
        depth: dict[str, np.ndarray] | None = None,
        geometry: dict[str, CameraGeometry] | None = None,
    ) -> Turn: ...


STATION_METHODS = (
    "info",
    "reset",
    "observe",
    "play",
    "state",
    "step",
    "set_free_run",
    "bodies",
    "set_body",
    "view",
    "set_view",
    "view_geometry",
)


def check_compatible(policy: PolicySpec, embodiment: Embodiment, station: StationInfo) -> list[str]:
    """Reasons this policy cannot drive this robot, or an empty list."""
    problems = []
    have = {c.key: c for c in station.cameras}
    for c in policy.cameras:
        if c.key not in have:
            problems.append(f"policy needs camera {c.key!r}; the station has {sorted(have)}")
        elif c.depth and not have[c.key].depth:
            problems.append(f"policy needs depth from camera {c.key!r}; the station cannot render depth there")
    if policy.state_kind != embodiment.state_kind:
        problems.append(f"policy reads state {policy.state_kind!r}; the robot provides {embodiment.state_kind!r}")
    if policy.action_kind not in embodiment.action_kinds:
        problems.append(f"policy emits {policy.action_kind!r}; the robot accepts {list(embodiment.action_kinds)}")
    return problems

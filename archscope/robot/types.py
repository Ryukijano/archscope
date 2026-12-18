"""The values that cross between policy, robot, simulator and web app.

Each type checks its own invariants on construction, so a value that exists is
valid. ``from_wire`` rebuilds a value from the dict the RPC layer delivers.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Literal, TypeVar

import numpy as np

TurnKind = Literal["action", "text", "done"]
TURN_KINDS: tuple[str, ...] = typing.get_args(TurnKind)
T = TypeVar("T")


@dataclass(frozen=True)
class Camera:
    key: str
    height: int
    width: int
    label: str = ""


@dataclass(frozen=True)
class Path2D:
    """Two action columns to draw as a top-down path, e.g. a gripper's x and y."""

    name: str
    x: int
    y: int


@dataclass(frozen=True)
class PolicySpec:
    """What a policy reads and emits. ``state_kind``/``action_kind`` must match the robot adapter's."""

    name: str
    cameras: tuple[Camera, ...]
    state_kind: str
    state_dim: int
    action_kind: str
    action_dim: int
    chunk_steps: int
    runtime: str = ""
    backbone: str = ""
    parameters: int | None = None
    action_meaning: str = ""
    paths: tuple[Path2D, ...] = ()
    turns: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.cameras:
            raise ValueError("a policy needs at least one camera")
        for p in self.paths:
            if not (0 <= p.x < self.action_dim and 0 <= p.y < self.action_dim):
                raise ValueError(f"path {p.name!r} names columns outside the {self.action_dim}-wide action")
        unknown = set(self.turns) - set(TURN_KINDS)
        if unknown:
            raise ValueError(f"turn descriptions for unknown kinds {sorted(unknown)}")


@dataclass(frozen=True)
class StationInfo:
    robot: str
    cameras: tuple[Camera, ...]
    dof_names: tuple[str, ...]
    control_dt: float
    simulator: str
    robot_summary: str = ""
    task: str = ""
    suggested_prompt: str = ""
    embodiment: str = ""
    view: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RobotState:
    joints: np.ndarray
    sim_time: float
    free_run: bool = False


@dataclass(frozen=True)
class Observation:
    joints: np.ndarray
    sim_time: float
    frames: dict[str, np.ndarray]


@dataclass(frozen=True)
class Body:
    name: str
    pos: tuple[float, float, float]
    quat_wxyz: tuple[float, float, float, float]


@dataclass(frozen=True)
class ArmPose:
    pos: tuple[float, float, float]
    gripper: float


@dataclass(frozen=True)
class Box:
    """An object the policy pointed at: ``box`` is (x0, y0, x1, y1) as fractions of the image."""

    label: str
    box: tuple[float, float, float, float]
    camera: str = ""


@dataclass(frozen=True)
class Turn:
    """One policy decision: move (``chunk`` of shape steps × action_dim), say something, or finish."""

    kind: TurnKind
    chunk: np.ndarray | None = None
    text: str = ""
    tokens: tuple[str, ...] = ()
    boxes: tuple[Box, ...] = ()
    inputs: dict[str, float | int | str] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)
    activations: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.kind not in TURN_KINDS:
            raise ValueError(f"turn kind must be one of {TURN_KINDS}, got {self.kind!r}")
        if (self.chunk is not None) != (self.kind == "action"):
            raise ValueError("an action turn carries a chunk and other turns do not")
        if self.chunk is not None:
            chunk = np.asarray(self.chunk, np.float32)
            if chunk.ndim != 2 or not np.isfinite(chunk).all():
                raise ValueError(f"chunk must be a finite (steps, dims) array, got shape {chunk.shape}")
            object.__setattr__(self, "chunk", chunk)


def from_wire(cls: type[T], data: Any) -> T:
    """Rebuild a dataclass (and the dataclasses, tuples and arrays inside it) from its RPC dict."""
    return _convert(cls, data)


def _convert(hint: Any, data: Any) -> Any:
    if data is None:
        return None
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        hints = typing.get_type_hints(hint)
        known = {f.name for f in dataclasses.fields(hint)}
        return hint(**{k: _convert(hints[k], v) for k, v in data.items() if k in known})
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(hint) if a is not type(None)]
        return _convert(options[0], data) if len(options) == 1 else data
    if origin is tuple:
        args = typing.get_args(hint)
        item = args[0] if len(args) == 2 and args[1] is Ellipsis else Any
        return tuple(_convert(item, v) for v in data)
    if origin is dict:
        _, value = typing.get_args(hint)
        return {k: _convert(value, v) for k, v in data.items()}
    if hint is np.ndarray:
        return np.asarray(data)
    return data

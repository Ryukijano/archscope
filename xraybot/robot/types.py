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
    """A camera: on a station, ``depth`` means it can render depth; on a policy, that the policy needs it."""

    key: str
    height: int
    width: int
    label: str = ""
    depth: bool = False


@dataclass(frozen=True)
class CameraGeometry:
    """Where a camera is and how it projects, at the moment of one observation.

    ``K`` is the 3×3 pinhole intrinsic matrix in pixels. ``world_from_camera`` is a 4×4 rigid transform whose camera
    axes follow OpenCV: +X right, +Y down, +Z forward along the optical axis. Lengths are metres in the station's
    world frame. A world point ``p`` lands at pixel ``K @ (R.T @ (p - t))`` after dividing by its third coordinate.
    """

    K: np.ndarray
    world_from_camera: np.ndarray

    def __post_init__(self) -> None:
        k, pose = np.asarray(self.K, np.float64), np.asarray(self.world_from_camera, np.float64)
        if k.shape != (3, 3) or pose.shape != (4, 4) or not (np.isfinite(k).all() and np.isfinite(pose).all()):
            raise ValueError(f"K must be 3×3 and world_from_camera 4×4, finite; got {k.shape} and {pose.shape}")
        object.__setattr__(self, "K", k)
        object.__setattr__(self, "world_from_camera", pose)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel coordinates (…, 2) of world points (…, 3), and each point's depth along the optical axis."""
        rotation, t = self.world_from_camera[:3, :3], self.world_from_camera[:3, 3]
        cam = (np.asarray(points, np.float64) - t) @ rotation
        z = cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = (cam @ self.K.T)[..., :2] / z[..., None]
        return uv, z

    def unproject(self, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """World points (…, 3) for pixels (…, 2) at the given distances to the image plane."""
        uv1 = np.concatenate([np.asarray(uv, np.float64), np.ones((*np.shape(uv)[:-1], 1))], axis=-1)
        cam = (uv1 @ np.linalg.inv(self.K).T) * np.asarray(depth, np.float64)[..., None]
        return cam @ self.world_from_camera[:3, :3].T + self.world_from_camera[:3, 3]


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
    actions: tuple[str, ...] = ()  # what each action column means, when the station knows
    can_free_run: bool = True  # physics can run on its own; LeRobot simulators advance only when given actions
    can_hold: bool = True  # the station can step time with the robot held still


@dataclass(frozen=True)
class RobotState:
    joints: np.ndarray
    sim_time: float
    free_run: bool = False
    success: bool = False  # the simulator reports the task solved in this episode
    ended: bool = False  # the episode is over; the station needs a reset before it moves again


@dataclass(frozen=True)
class Observation:
    """What the station saw. ``depth`` holds float32 metres to the image plane (NaN where nothing was hit), only for
    cameras whose depth was asked for; ``geometry`` holds each camera's intrinsics and pose at this moment."""

    joints: np.ndarray
    sim_time: float
    frames: dict[str, np.ndarray]
    depth: dict[str, np.ndarray] = field(default_factory=dict)
    geometry: dict[str, CameraGeometry] = field(default_factory=dict)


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
class Tracks:
    """Points the policy predicts will move: ``points`` is (tracks, steps, 3), in metres in the station's world frame.

    One ``Tracks`` is one labelled group, e.g. "object", "destination" or "gripper"; step 0 is where each point is
    now. The app draws them over the camera frames it can project into."""

    label: str
    points: np.ndarray

    def __post_init__(self) -> None:
        points = np.asarray(self.points, np.float32)
        if points.ndim != 3 or points.shape[2] != 3 or not np.isfinite(points).all():
            raise ValueError(f"tracks must be a finite (tracks, steps, 3) array, got shape {points.shape}")
        object.__setattr__(self, "points", points)


@dataclass(frozen=True)
class Turn:
    """One policy decision: move (``chunk`` of shape steps × action_dim), say something, or finish."""

    kind: TurnKind
    chunk: np.ndarray | None = None
    text: str = ""
    tokens: tuple[str, ...] = ()
    boxes: tuple[Box, ...] = ()
    tracks: tuple[Tracks, ...] = ()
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

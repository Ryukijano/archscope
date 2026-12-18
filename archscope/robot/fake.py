"""A station and robot that need only numpy and Pillow: two planar three-joint arms over a table, drawn top-down.

It lets anyone run the whole app without a GPU or simulator, and gives the tests something real to drive.
A closed gripper within 4 cm of a block carries it.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw

from archscope.robot.interfaces import Embodiment, Station
from archscope.robot.types import ArmPose, Body, Camera, Observation, RobotState, StationInfo

LINKS = (0.22, 0.18, 0.08)
BASES = {"left": (0.0, 0.25), "right": (0.0, -0.25)}
HOME = np.array([0.5, -1.0, 0.5, 1.0] * 2)
OBJECTS = {
    "red_block": (0.32, 0.12, "#c8553d"),
    "blue_block": (0.36, -0.08, "#3d6fc8"),
    "yellow_block": (0.22, 0.0, "#d9a521"),
}
EXTENT = ((-0.1, 0.6), (-0.5, 0.5))  # table x and y range, metres
CAMERA = Camera(key="top", height=240, width=320, label="overhead")


def tip(base: tuple[float, float], q: np.ndarray) -> np.ndarray:
    return np.array(chain(base, q)[-1])


def chain(base: tuple[float, float], q: np.ndarray) -> list[tuple[float, float]]:
    """Joint and tip positions of one arm, top-down."""
    x, y = base
    points, angle = [(x, y)], 0.0
    for length, qi in zip(LINKS, q[:3], strict=True):
        angle += qi
        x, y = x + length * math.cos(angle), y + length * math.sin(angle)
        points.append((x, y))
    return points


class FakeStation(Station):
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self.control_dt = 1 / 30
        self.view_center, self.view_scale = np.array([0.25, 0.0]), 1.0
        self.free_run = False
        self.reset(full=True)

    def info(self) -> StationInfo:
        return StationInfo(
            robot="planar arms (fake station)",
            robot_summary="two three-joint arms over a table, drawn top-down",
            cameras=(CAMERA,),
            dof_names=tuple(f"{a}_{j}" for a in BASES for j in ("shoulder", "elbow", "wrist", "gripper")),
            control_dt=self.control_dt,
            simulator="archscope fake station (numpy, no physics)",
            task="blocks",
            suggested_prompt="push the red block to the right",
            embodiment="archscope.robot.fake:PlanarArms",
            view={"target": [0.25, 0.0, 0.0], "dist": 1.2, "yaw": 0.0, "pitch": 86.0},
        )

    def reset(self, full: bool = False) -> RobotState:
        self.joints = HOME.copy()
        self.held: dict[str, str] = {}
        if full:
            rng = np.random.default_rng(self.seed)
            self.objects = {n: np.array([x, y]) + rng.normal(0, 0.01, 2) for n, (x, y, _) in OBJECTS.items()}
            self.time = 0.0
        return self.state()

    def state(self) -> RobotState:
        return RobotState(joints=self.joints.copy(), sim_time=self.time, free_run=self.free_run)

    def observe(self) -> Observation:
        return Observation(
            joints=self.joints.copy(), sim_time=self.time, frames={CAMERA.key: self.render(CAMERA.height, CAMERA.width)}
        )

    def play(self, knots: np.ndarray) -> RobotState:
        for knot in np.asarray(knots, np.float64):
            self._advance(knot)
        return self.state()

    def step(self, seconds: float) -> RobotState:
        for _ in range(max(1, round(seconds / self.control_dt))):
            self._advance(self.joints)
        return self.state()

    def set_free_run(self, on: bool) -> None:
        self.free_run = on

    def bodies(self) -> list[Body]:
        return [
            Body(name=n, pos=(float(p[0]), float(p[1]), 0.02), quat_wxyz=(1.0, 0.0, 0.0, 0.0))
            for n, p in sorted(self.objects.items())
        ]

    def set_body(self, name: str, pos: list[float]) -> None:
        if name not in self.objects:
            raise KeyError(f"no object named {name!r}")
        self.objects[name] = np.asarray(pos[:2], np.float64)

    def view(self, quality: int = 80) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(self.render(540, 960, self.view_center, self.view_scale)).save(buf, "JPEG", quality=quality)
        return buf.getvalue()

    def set_view(self, eye: list[float], target: list[float]) -> None:
        self.view_center = np.asarray(target[:2], np.float64)
        distance = max(float(np.linalg.norm(np.subtract(eye, target))), 0.2)
        self.view_scale = float(np.clip(1.2 / distance, 0.4, 4.0))

    def _advance(self, knot: np.ndarray) -> None:
        self.joints = np.asarray(knot, np.float64).copy()
        self.time += self.control_dt
        for i, (arm, base) in enumerate(BASES.items()):
            gripper = tip(base, self.joints[i * 4 : i * 4 + 3])
            if self.joints[i * 4 + 3] >= 0.3:
                self.held.pop(arm, None)
                continue
            if arm not in self.held:
                near = [
                    n
                    for n, p in self.objects.items()
                    if np.linalg.norm(p - gripper) < 0.04 and n not in self.held.values()
                ]
                if near:
                    self.held[arm] = near[0]
            if arm in self.held:
                self.objects[self.held[arm]] = gripper

    def render(self, h: int, w: int, center=(0.25, 0.0), scale: float = 1.0) -> np.ndarray:
        img = Image.new("RGB", (w, h), "#e9e3d5")
        d = ImageDraw.Draw(img)
        px = min(w / (EXTENT[1][1] - EXTENT[1][0]), h / (EXTENT[0][1] - EXTENT[0][0])) * scale

        def to_px(x, y):  # robot x points up the image, y to the left
            return (w / 2 - (y - center[1]) * px, h / 2 - (x - center[0]) * px)

        for gx in np.arange(-0.1, 0.65, 0.1):
            d.line([to_px(gx, -0.5), to_px(gx, 0.5)], fill="#d8d0bf")
        for name, (_, _, color) in OBJECTS.items():
            cx, cy = to_px(*self.objects[name])
            r = 0.025 * px
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color, outline="#1b1914")
        for i, (arm, base) in enumerate(BASES.items()):
            pts = [to_px(*p) for p in chain(base, self.joints[i * 4 : i * 4 + 3])]
            d.line(pts, fill="#1b1914", width=max(2, int(0.012 * px)))
            for p in pts[:-1]:
                d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill="#57524a")
            open_ = float(np.clip(self.joints[i * 4 + 3], 0, 1))
            r = (0.01 + 0.025 * open_) * px
            tip = pts[-1]
            d.ellipse(
                [tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r],
                outline="#b0412e" if arm == "left" else "#2e64b0",
                width=3,
            )
        return np.asarray(img)


class PlanarArms(Embodiment):
    """Joint-space robot: the state is the joint vector; actions are absolute joint targets or per-step changes."""

    state_kind = "joint_pos_planar8"
    action_kinds = ("joint_pos_planar8", "joint_delta_planar8")
    arms = tuple(BASES)
    state_meaning = "per arm: shoulder, elbow, wrist angle (rad), gripper opening 0..1"
    can_jog = True

    def state(self, joints: np.ndarray) -> np.ndarray:
        return np.asarray(joints, np.float32)

    def plan(self, chunk, kind, state, joints, previous):
        chunk = np.asarray(chunk, np.float64)
        knots = np.cumsum(chunk, axis=0) + joints if kind == "joint_delta_planar8" else chunk.copy()
        knots[:, 3::4] = np.clip(knots[:, 3::4], 0.0, 1.0)
        return knots

    def poses(self, joints):
        poses = {}
        for i, (arm, base) in enumerate(BASES.items()):
            x, y = tip(base, joints[i * 4 : i * 4 + 3])
            poses[arm] = ArmPose(
                pos=(round(float(x), 4), round(float(y), 4), 0.05), gripper=round(float(joints[i * 4 + 3]), 3)
            )
        return poses

    def jog(self, joints, arm, delta, grip):
        """Damped least squares on the tip position over five control steps; z is ignored (the arms are planar)."""
        if arm not in BASES:
            raise ValueError(f"unknown arm {arm!r}")
        i, base = list(BASES).index(arm), BASES[arm]
        q = np.asarray(joints, np.float64).copy()
        goal = tip(base, q[i * 4 : i * 4 + 3]) + np.asarray(delta, np.float64)[:2]
        knots = []
        for _ in range(5):
            for _ in range(20):
                here = tip(base, q[i * 4 : i * 4 + 3])
                jacobian = np.zeros((2, 3))
                for k in range(3):
                    nudged = q[i * 4 : i * 4 + 3].copy()
                    nudged[k] += 1e-5
                    jacobian[:, k] = (tip(base, nudged) - here) / 1e-5
                q[i * 4 : i * 4 + 3] += (
                    0.5 * jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 1e-3 * np.eye(2), goal - here)
                )
            if grip is not None:
                q[i * 4 + 3] = float(np.clip(grip, 0.0, 1.0))
            knots.append(q.copy())
        return np.array(knots)

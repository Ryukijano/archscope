"""A station and robot that need nothing but numpy and Pillow: two planar three-joint arms over a table.

It exists so anyone can run the whole app — prompt, policy, steps, architecture —
without a GPU or a simulator, and so CI has something real to drive. A closed
gripper within 4 cm of an object carries it.
"""

from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image, ImageDraw

from archscope.robot.interfaces import Embodiment
from archscope.rpc import pack

LINKS = (0.22, 0.18, 0.08)
BASES = {"left": (0.0, 0.25), "right": (0.0, -0.25)}
HOME = np.array([0.5, -1.0, 0.5, 1.0] * 2)
OBJECTS = {"red_block": (0.32, 0.12, "#c8553d"), "blue_block": (0.36, -0.08, "#3d6fc8"), "yellow_block": (0.22, 0.0, "#d9a521")}
EXTENT = ((-0.1, 0.6), (-0.5, 0.5))  # table x, y in metres


def fk(base, q) -> list[tuple[float, float]]:
    """Joint and tip positions of one arm, top-down."""
    x, y = base
    pts, angle = [(x, y)], 0.0
    for length, qi in zip(LINKS, q[:3]):
        angle += qi
        x, y = x + length * math.cos(angle), y + length * math.sin(angle)
        pts.append((x, y))
    return pts


class FakeStation:
    """In-process; answers the same ops as a real station (see ``archscope.robot.station``)."""

    def __init__(self, seed: int = 0, camera_hw=(240, 320)) -> None:
        self.seed, self.hw = seed, camera_hw
        self.control_dt = 1 / 30
        self.view_center, self.view_scale = np.array([0.25, 0.0]), 1.0
        self.reset(full=True)

    @property
    def info(self) -> dict:
        h, w = self.hw
        return {
            "robot": {"name": "planar arms (fake station)", "summary": "two three-joint arms over a table, drawn top-down"},
            "cameras": [{"key": "top", "label": "overhead", "height": h, "width": w}],
            "dof_names": [f"{a}_{j}" for a in BASES for j in ("shoulder", "elbow", "wrist", "gripper")],
            "control_dt": self.control_dt, "simulator": "archscope fake station (numpy, no physics)",
            "scene": {"task": "blocks", "suggested_prompt": "push the red block to the right"},
            "embodiment": "archscope.robot.fake:PlanarArms",
            "view": {"target": [0.25, 0.0, 0.0], "dist": 1.2, "yaw": 0.0, "pitch": 86.0},
        }

    def reset(self, full: bool = False) -> dict:
        self.joints = HOME.copy()
        if full or not hasattr(self, "objects"):
            rng = np.random.default_rng(self.seed)
            self.objects = {n: np.array([x, y]) + rng.normal(0, 0.01, 2) for n, (x, y, _) in OBJECTS.items()}
            self.time = 0.0
        self.held: dict[str, str] = {}
        self.free_run = False
        return {"joints": self.joints.tolist(), "sim_time": self.time}

    def tips(self) -> dict[str, np.ndarray]:
        return {a: np.array(fk(b, self.joints[i * 4:i * 4 + 3])[-1]) for i, (a, b) in enumerate(BASES.items())}

    def _advance(self, knot) -> None:
        self.joints = np.asarray(knot, np.float64)
        self.time += self.control_dt
        for i, (arm, tip) in enumerate(self.tips().items()):
            closed = self.joints[i * 4 + 3] < 0.3
            if not closed:
                self.held.pop(arm, None)
                continue
            if arm not in self.held:
                near = [n for n, p in self.objects.items() if np.linalg.norm(p - tip) < 0.04 and n not in self.held.values()]
                if near:
                    self.held[arm] = near[0]
            if arm in self.held:
                self.objects[self.held[arm]] = tip.copy()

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
            pts = [to_px(*p) for p in fk(base, self.joints[i * 4:i * 4 + 3])]
            d.line(pts, fill="#1b1914", width=max(2, int(0.012 * px)))
            for p in pts[:-1]:
                d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill="#57524a")
            open_ = float(np.clip(self.joints[i * 4 + 3], 0, 1))
            r = (0.01 + 0.025 * open_) * px
            tip = pts[-1]
            d.ellipse([tip[0] - r, tip[1] - r, tip[0] + r, tip[1] + r], outline="#b0412e" if arm == "left" else "#2e64b0", width=3)
        return np.asarray(img)

    def call(self, op: str, **kw) -> dict:
        if op == "info":
            return self.info
        if op == "reset":
            return self.reset(bool(kw.get("full", False)))
        if op == "observe":
            frames = {"top": pack(self.render(*self.hw))}
            return {"joints": self.joints.tolist(), "frames": frames, "sim_time": self.time}
        if op == "play":
            for knot in kw["knots"]:
                self._advance(knot)
            return {"joints": self.joints.tolist(), "sim_time": self.time, "wall_ms": 0.0}
        if op == "joints":
            return {"joints": self.joints.tolist(), "sim_time": self.time, "free_run": self.free_run}
        if op == "step":
            for _ in range(max(1, round(float(kw.get("seconds", 0.5)) / self.control_dt))):
                self._advance(self.joints)
            return {"joints": self.joints.tolist(), "sim_time": self.time}
        if op == "free_run":
            self.free_run = bool(kw["on"])
            return {"free_run": self.free_run}
        if op == "bodies":
            return {"bodies": [{"name": n, "pos": [*np.round(p, 4).tolist(), 0.02], "quat_wxyz": [1, 0, 0, 0]}
                               for n, p in sorted(self.objects.items())]}
        if op == "set_body":
            if kw["name"] not in self.objects:
                raise KeyError(f"no object named {kw['name']!r}")
            self.objects[kw["name"]] = np.asarray(kw["pos"][:2], np.float64)
            return self.call("bodies")
        if op == "view":
            buf = io.BytesIO()
            Image.fromarray(self.render(540, 960, self.view_center, self.view_scale)).save(buf, "JPEG", quality=int(kw.get("quality", 80)))
            return {"jpeg": buf.getvalue(), "sim_time": self.time}
        if op == "set_view":
            eye, target = np.asarray(kw["eye"], float), np.asarray(kw["target"], float)
            self.view_center = target[:2]
            self.view_scale = float(np.clip(1.2 / max(np.linalg.norm(eye - target), 0.2), 0.4, 4.0))
            return {}
        raise ValueError(f"unknown op {op!r}")


class PlanarArms(Embodiment):
    """Joint-space robot: state = joint positions; actions are absolute joint targets or per-step deltas."""

    state_kind = "joint_pos_planar8"
    action_kinds = ("joint_pos_planar8", "joint_delta_planar8")

    def describe(self) -> dict:
        return {"name": "planar arms", "summary": "two three-joint arms with grippers, seen from above",
                "arms": [{"name": a} for a in BASES], "state": "per arm: shoulder, elbow, wrist angle (rad), gripper opening 0..1"}

    def state(self, joints):
        return np.asarray(joints, np.float32)

    def plan(self, chunk, kind, state, joints, previous):
        chunk = np.asarray(chunk, np.float64)
        knots = np.cumsum(chunk, 0) + joints if kind.startswith("joint_delta") else chunk
        knots[:, 3::4] = np.clip(knots[:, 3::4], 0, 1)
        return knots

    def hold(self, joints):
        return np.asarray(joints, np.float64)[None].repeat(5, 0)

    def arms(self, joints):
        out = {}
        for i, (arm, base) in enumerate(BASES.items()):
            x, y = fk(base, joints[i * 4:i * 4 + 3])[-1]
            out[arm] = {"pos": [round(x, 4), round(y, 4), 0.05], "gripper": round(float(joints[i * 4 + 3]), 3)}
        return out

    def jog(self, joints, arm, delta, grip):
        """Damped least squares on the tip position; z is ignored (the arms are planar)."""
        names = list(BASES)
        if arm not in names:
            raise RuntimeError(f"unknown arm {arm!r}")
        i = names.index(arm)
        q = np.asarray(joints, np.float64).copy()
        goal = np.array(fk(BASES[arm], q[i * 4:i * 4 + 3])[-1]) + np.asarray(delta or [0, 0, 0], float)[:2]
        knots = []
        for _ in range(5):
            for _ in range(20):
                tip = np.array(fk(BASES[arm], q[i * 4:i * 4 + 3])[-1])
                err = goal - tip
                jac = np.zeros((2, 3))
                for k in range(3):
                    dq = q[i * 4:i * 4 + 3].copy()
                    dq[k] += 1e-5
                    jac[:, k] = (np.array(fk(BASES[arm], dq)[-1]) - tip) / 1e-5
                q[i * 4:i * 4 + 3] += jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(2), err) * 0.5
            if grip is not None:
                q[i * 4 + 3] = float(np.clip(grip, 0, 1))
            knots.append(q.copy())
        return np.array(knots)

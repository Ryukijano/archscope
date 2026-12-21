"""One policy turn against the station: observe, decide, plan joint targets, play them, record the result."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from archscope.robot.interfaces import Embodiment, PolicyService, Station
from archscope.robot.types import ArmPose, CameraGeometry, Observation, Turn

TRACKS_SHOWN = 256  # per group, in the file the page draws from; the full set is saved alongside


@dataclass(frozen=True)
class Step:
    seq: int
    observation: Observation
    state: np.ndarray
    turn: Turn
    before: dict[str, ArmPose]
    after: dict[str, ArmPose]
    play_ms: float
    success: bool = False
    ended: bool = False

    def record(self, frames: dict[str, str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """The step as stored in ``steps.jsonl`` and shown on the page; ``frames`` maps camera key to image URL and
        ``extra`` adds the URLs of depth images and tracks saved next to it."""
        turn = self.turn
        moved = {arm: np.subtract(self.after[arm].pos, pose.pos).round(4).tolist() for arm, pose in self.before.items()}
        return {
            "seq": self.seq,
            "sim_time": round(self.observation.sim_time, 4),
            "kind": turn.kind,
            "text": turn.text,
            "tokens": list(turn.tokens),
            "boxes": [{"label": b.label, "box": list(b.box), "camera": b.camera} for b in turn.boxes],
            "chunk": None if turn.chunk is None else turn.chunk.round(4).tolist(),
            "state": self.state.round(4).tolist(),
            "joints": self.observation.joints.round(4).tolist(),
            "moved": moved,
            "inputs": turn.inputs,
            "timings": {k: round(v, 1) for k, v in {**turn.timings, "play_ms": self.play_ms}.items()},
            "frames": frames,
            "geometry": {k: geometry_json(g) for k, g in self.observation.geometry.items()},
            "tracks": [
                {"label": t.label, "count": int(t.points.shape[0]), "steps": int(t.points.shape[1])}
                for t in turn.tracks
            ],
            "has_activations": turn.activations is not None,
            "success": self.success,
            "ended": self.ended,
            **(extra or {}),
        }


class Driver:
    def __init__(self, station: Station, policy: PolicyService, embodiment: Embodiment, prompt: str) -> None:
        self.station, self.policy, self.embodiment, self.prompt = station, policy, embodiment, prompt
        self.spec = policy.info()
        self.previous: np.ndarray | None = None
        self.seq = 0

    def step(self) -> Step:
        wanted = tuple(c.key for c in self.spec.cameras if c.depth)
        obs = self.station.observe(depth=wanted)
        state = np.asarray(self.embodiment.state(obs.joints), np.float32)
        images = {c.key: obs.frames[c.key] for c in self.spec.cameras}
        if wanted:
            depth = {k: obs.depth[k] for k in wanted}
            turn = self.policy.act(images, state, self.prompt, depth=depth, geometry=dict(obs.geometry))
        else:
            turn = self.policy.act(images, state, self.prompt)
        if turn.chunk is not None:
            knots = self.embodiment.plan(turn.chunk, self.spec.action_kind, state, obs.joints, self.previous)
        else:
            knots = self.embodiment.hold(obs.joints)
        started = time.perf_counter()
        played = self.station.play(knots)
        play_ms = (time.perf_counter() - started) * 1e3
        self.previous = knots[-2] if len(knots) > 1 else None
        step = Step(
            seq=self.seq,
            observation=obs,
            state=state,
            turn=turn,
            before=self.embodiment.poses(obs.joints),
            after=self.embodiment.poses(played.joints),
            play_ms=play_ms,
            success=played.success,
            ended=played.ended,
        )
        self.seq += 1
        return step


def geometry_json(g: CameraGeometry) -> dict[str, Any]:
    return {"K": g.K.round(4).tolist(), "world_from_camera": g.world_from_camera.round(5).tolist()}


def depth_image(depth: np.ndarray) -> np.ndarray:
    """Depth as an RGB picture for people: near is light, far is dark, no surface is black. The range is set by the
    image's own 2nd and 98th percentiles, so it shows shape rather than absolute distance."""
    finite = np.isfinite(depth)
    out = np.zeros((*depth.shape, 3), np.uint8)
    if not finite.any():
        return out
    near, far = np.percentile(depth[finite], (2, 98))
    t = np.clip((far - depth) / max(far - near, 1e-6), 0, 1)
    shade = (40 + 215 * t).astype(np.uint8)
    out[finite] = np.stack([shade, shade, (shade * 0.85).astype(np.uint8)], -1)[finite]
    return out


def save(folder: Path, step: Step, url_prefix: str) -> dict[str, Any]:
    """Write the step's camera frames, depth images and tracks next to its JSON line; return the record with URLs.

    Depth is saved twice: ``.npy`` in metres for analysis, ``.png`` shaded for the page. Tracks are saved in full as
    ``.npz`` and, subsampled to ``TRACKS_SHOWN`` per group, as the ``.json`` the page draws."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    frames = {}
    for key, image in step.observation.frames.items():
        name = f"{step.seq:04d}_{key}.jpg"
        Image.fromarray(image).save(folder / name, quality=88)
        frames[key] = f"{url_prefix}/{name}"
    extra: dict[str, Any] = {}
    if step.observation.depth:
        extra["depth_frames"] = {}
        for key, depth in step.observation.depth.items():
            np.save(folder / f"{step.seq:04d}_{key}_depth.npy", depth.astype(np.float32))
            Image.fromarray(depth_image(depth)).save(folder / f"{step.seq:04d}_{key}_depth.png")
            extra["depth_frames"][key] = f"{url_prefix}/{step.seq:04d}_{key}_depth.png"
    if step.turn.tracks:
        arrays: dict[str, Any] = {f"{i}_{t.label}": t.points for i, t in enumerate(step.turn.tracks)}
        np.savez_compressed(folder / f"{step.seq:04d}_tracks.npz", **arrays)
        shown = []
        for t in step.turn.tracks:
            keep = np.linspace(0, len(t.points) - 1, min(len(t.points), TRACKS_SHOWN)).round().astype(int)
            shown.append({"label": t.label, "points": t.points[np.unique(keep)].round(4).tolist()})
        (folder / f"{step.seq:04d}_tracks.json").write_text(json.dumps({"groups": shown}))
        extra["tracks_url"] = f"{url_prefix}/{step.seq:04d}_tracks.json"
    record = step.record(frames, extra)
    with (folder / "steps.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record

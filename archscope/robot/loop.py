"""One policy turn against the station: observe, decide, plan joint targets, play them, record the result."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from archscope.robot.interfaces import Embodiment, PolicyService, Station
from archscope.robot.types import ArmPose, Observation, Turn


@dataclass(frozen=True)
class Step:
    seq: int
    observation: Observation
    state: np.ndarray
    turn: Turn
    before: dict[str, ArmPose]
    after: dict[str, ArmPose]
    play_ms: float

    def record(self, frames: dict[str, str]) -> dict[str, Any]:
        """The step as stored in ``steps.jsonl`` and shown on the page; ``frames`` maps camera key to image URL."""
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
            "has_activations": turn.activations is not None,
        }


class Driver:
    def __init__(self, station: Station, policy: PolicyService, embodiment: Embodiment, prompt: str) -> None:
        self.station, self.policy, self.embodiment, self.prompt = station, policy, embodiment, prompt
        self.spec = policy.info()
        self.previous: np.ndarray | None = None
        self.seq = 0

    def step(self) -> Step:
        obs = self.station.observe()
        state = np.asarray(self.embodiment.state(obs.joints), np.float32)
        turn = self.policy.act({c.key: obs.frames[c.key] for c in self.spec.cameras}, state, self.prompt)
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
        )
        self.seq += 1
        return step


def save(folder: Path, step: Step, url_prefix: str) -> dict[str, Any]:
    """Write the step's camera frames and its JSON line; return the record with frame URLs."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    frames = {}
    for key, image in step.observation.frames.items():
        name = f"{step.seq:04d}_{key}.jpg"
        Image.fromarray(image).save(folder / name, quality=88)
        frames[key] = f"{url_prefix}/{name}"
    record = step.record(frames)
    with (folder / "steps.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")
    return record

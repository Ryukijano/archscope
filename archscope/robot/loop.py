"""The episode loop: observe -> policy turn -> embodiment plans joint targets -> station plays them."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from archscope.rpc import unpack


class Driver:
    def __init__(self, station, policy, embodiment, prompt: str) -> None:
        self.station, self.policy, self.emb, self.prompt = station, policy, embodiment, prompt
        self.spec = policy.info()
        self.cameras = [c["key"] for c in self.spec["inputs"]["cameras"]]
        self.previous = None
        self.seq = 0

    def observe(self) -> dict:
        reply = self.station.call("observe")
        joints = np.asarray(reply["joints"], np.float64)
        images = {k: unpack(v) for k, v in reply["frames"].items()}
        return {"seq": self.seq, "sim_time": reply["sim_time"], "images": images, "joints": joints,
                "state": np.asarray(self.emb.state(joints), np.float32)}

    def step(self) -> tuple[dict, dict]:
        obs = self.observe()
        out = self.policy.act({k: obs["images"][k] for k in self.cameras}, obs["state"], self.prompt)
        t1 = time.perf_counter()
        if out["turn"] == "action":
            knots = np.asarray(self.emb.plan(out["chunk"], self.spec["action"]["kind"], obs["state"], obs["joints"], self.previous), np.float64)
        else:  # text and done turns hold the pose for a moment so the world keeps rendering the same scene
            knots = np.asarray(self.emb.hold(obs["joints"]), np.float64)
        t2 = time.perf_counter()
        played = self.station.call("play", knots=knots.tolist())
        self.previous = knots[-2] if len(knots) > 1 else None
        after = np.asarray(played["joints"], np.float64)
        out["timings"].update(plan_ms=(t2 - t1) * 1e3, play_ms=played.get("wall_ms", 0.0))
        out["arms_before"], out["arms_after"] = self.emb.arms(obs["joints"]), self.emb.arms(after)
        out["joints_after"] = after
        self.seq += 1
        return obs, out


def save_step(folder: Path, obs: dict, out: dict) -> dict:
    """Write the frames and one JSON line; return the step as the page shows it."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    frames = {}
    for key, img in obs["images"].items():
        name = f"{obs['seq']:04d}_{key}.jpg"
        Image.fromarray(img).save(folder / name, quality=88)
        frames[key] = name
    moved = {a: (np.asarray(out["arms_after"][a]["pos"]) - np.asarray(v["pos"])).round(4).tolist()
             for a, v in out["arms_before"].items() if a in out["arms_after"]}
    step = {
        "seq": obs["seq"], "sim_time": obs["sim_time"], "turn": out["turn"], "text": out["text"], "tokens": out["tokens"],
        "boxes": out["boxes"], "chunk": None if out["chunk"] is None else np.round(out["chunk"], 4).tolist(),
        "state": np.round(obs["state"], 4).tolist(), "joints": obs["joints"].round(4).tolist(),
        "arms": out["arms_before"], "moved": moved, "input": out["input"],
        "timings": {k: round(float(v), 1) for k, v in out["timings"].items()}, "frames": frames,
    }
    with (folder / "steps.jsonl").open("a") as f:
        f.write(json.dumps(step) + "\n")
    return step

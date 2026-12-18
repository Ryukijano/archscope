"""Host a ``Policy``: wrap it with archscope (architecture + per-step activations) and serve it.

The same host runs in-process (``LocalPolicy``) or in its own process and
Python environment (``archscope policy module:Class`` + ``RemotePolicy``).
Either way the app sees the same four calls: info, graph, reset, act.
"""

from __future__ import annotations

import argparse
import threading
import time

import numpy as np

from archscope.rpc import RpcClient, load_object, pack, serve_threaded, unpack

TURNS = ("action", "text", "done")


class PolicyHost:
    def __init__(self, policy, warmup: bool = True) -> None:
        self.policy = policy
        self.lock = threading.Lock()
        self.spec = policy.describe()
        self.tree = self.recorder = None
        module = policy.module()
        if module is not None:
            from archscope import Recorder, build_tree

            self.tree = build_tree(module)
            self.recorder = Recorder(module)
            if self.spec.get("parameters") is None:
                self.spec["parameters"] = self.tree["params"]
            if warmup:
                self._warmup()

    def _warmup(self) -> None:
        """One blank turn so execution order and real tensor shapes are known before the first episode."""
        images = {c["key"]: np.zeros((c["height"], c["width"], 3), np.uint8) for c in self.spec["inputs"]["cameras"]}
        self.act(images, np.zeros(self.spec["inputs"]["state"]["dim"], np.float32), "warm-up")
        self.reset()

    def info(self) -> dict:
        return self.spec

    def graph(self) -> dict | None:
        if self.tree is None:
            return None
        nodes = {}
        order = {p: i for i, p in enumerate(self.recorder.order)}
        for path, node in self.tree["nodes"].items():
            io = self.recorder.io.get(path, {})
            nodes[path] = {**node, "in": io.get("in"), "out": io.get("out"), "first_call": order.get(path)}
        return {"name": self.spec.get("name"), "params": self.tree["params"], "modules": self.tree["modules"],
                "groups": self.tree["groups"], "nodes": nodes, "order": self.recorder.order}

    def reset(self) -> None:
        with self.lock:
            self.policy.reset()

    def act(self, images: dict, state: np.ndarray, prompt: str) -> dict:
        with self.lock:
            if self.recorder is not None:
                self.recorder.start()
            t0 = time.perf_counter()
            try:
                out = dict(self.policy.act(images, np.asarray(state, np.float32), prompt))
            finally:
                activations = self.recorder.stop() if self.recorder is not None else None
        turn = out.get("turn", "action")
        if turn not in TURNS:
            raise ValueError(f"turn must be one of {TURNS}, got {turn!r}")
        chunk = out.get("chunk")
        if turn == "action":
            chunk = np.asarray(chunk, np.float32)
            dim = self.spec["action"]["dim"]
            if chunk.ndim != 2 or chunk.shape[1] != dim or not np.isfinite(chunk).all():
                raise ValueError(f"action chunk must be finite (steps, {dim}), got {chunk.shape}")
        timings = {"policy_ms": (time.perf_counter() - t0) * 1e3, **out.get("timings", {})}
        return {"turn": turn, "chunk": chunk if turn == "action" else None, "text": out.get("text", ""),
                "tokens": [str(t) for t in out.get("tokens", [])], "boxes": out.get("boxes", []),
                "input": out.get("input", {}), "timings": timings, "activations": activations}

    def handle(self, msg: dict) -> dict:
        op = msg.get("op")
        if op == "info":
            return self.info()
        if op == "graph":
            return {"graph": self.graph()}
        if op == "reset":
            self.reset()
            return {}
        if op == "act":
            images = {k: unpack(v) for k, v in msg["images"].items()}
            out = self.act(images, np.asarray(msg["state"], np.float32), msg["prompt"])
            if out["chunk"] is not None:
                out["chunk"] = out["chunk"].tolist()
            return out
        raise ValueError(f"unknown op {op!r}")


class LocalPolicy:
    """A policy in this process."""

    def __init__(self, spec: str, **kwargs) -> None:
        self.host = PolicyHost(load_object(spec)(**kwargs))

    def info(self) -> dict:
        return self.host.info()

    def graph(self) -> dict | None:
        return self.host.graph()

    def reset(self) -> None:
        self.host.reset()

    def act(self, images, state, prompt) -> dict:
        return self.host.act(images, state, prompt)


class RemotePolicy:
    """A policy served by ``archscope policy`` on another port (often another Python environment)."""

    def __init__(self, port: int) -> None:
        self.client = RpcClient(port, "policy")

    def info(self) -> dict:
        return self.client.call("info")

    def graph(self) -> dict | None:
        return self.client.call("graph")["graph"]

    def reset(self) -> None:
        self.client.call("reset")

    def act(self, images, state, prompt) -> dict:
        out = self.client.call("act", images={k: pack(v) for k, v in images.items()},
                               state=np.asarray(state, np.float32).tolist(), prompt=prompt)
        if out["chunk"] is not None:
            out["chunk"] = np.asarray(out["chunk"], np.float32)
        return out


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="archscope policy", description="Serve a policy for the archscope app.")
    parser.add_argument("spec", help="module:Class or path/to/file.py:Class implementing archscope.robot.Policy")
    parser.add_argument("--port", type=int, default=8797)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    host = PolicyHost(load_object(args.spec)(), warmup=not args.no_warmup)
    name = host.spec.get("name", args.spec)
    print(f"[archscope policy] {name} ready in {time.perf_counter() - started:.0f}s", flush=True)
    serve_threaded(args.port, host.handle, lambda m: print(f"[archscope policy] {m}", flush=True))


if __name__ == "__main__":
    main()

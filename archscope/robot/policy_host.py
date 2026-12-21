"""Host a ``Policy``: check its turns against its spec and, for torch models, record architecture and activations.

The same host runs in the app's process or in its own (``archscope policy``), where
``RemotePolicy`` reaches it. Both expose info, graph, reset and act.
"""

from __future__ import annotations

import argparse
import dataclasses
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from archscope.connectors import ConnectorError, KeyRef, fingerprint
from archscope.graph import graph_payload
from archscope.robot.interfaces import Policy
from archscope.robot.types import CameraGeometry, PolicySpec, Turn, from_wire
from archscope.rpc import LOOPBACK, Address, Proxy, load_object, serve_threaded

POLICY_METHODS = ("info", "graph", "reset", "act")


class PolicyHost:
    def __init__(self, policy: Policy, warmup: bool = True) -> None:
        self.policy = policy
        self._lock = threading.Lock()
        self.spec = policy.describe()
        self.tree = self.recorder = None
        module = policy.module()
        if module is not None:
            from archscope.record import Recorder
            from archscope.tree import build_tree

            self.tree = build_tree(module)
            self.recorder = Recorder(module)
            if self.spec.parameters is None:
                self.spec = dataclasses.replace(self.spec, parameters=self.tree["params"])
            if warmup:
                self._warmup()

    def _warmup(self) -> None:
        """One blank turn, so execution order and tensor shapes are known before the first episode."""
        images = {c.key: np.zeros((c.height, c.width, 3), np.uint8) for c in self.spec.cameras}
        self.act(images, np.zeros(self.spec.state_dim, np.float32), "warm-up")
        self.reset()

    def info(self) -> PolicySpec:
        return self.spec

    def graph(self) -> dict[str, Any] | None:
        return None if self.tree is None else graph_payload(self.spec.name, self.tree, self.recorder)

    def reset(self) -> None:
        with self._lock:
            self.policy.reset()

    def act(
        self,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        prompt: str,
        depth: dict[str, np.ndarray] | None = None,
        geometry: dict[str, CameraGeometry] | None = None,
    ) -> Turn:
        extra: dict[str, Any] = {}
        if any(c.depth for c in self.spec.cameras):
            missing = [c.key for c in self.spec.cameras if c.depth and c.key not in (depth or {})]
            if missing:
                raise ValueError(f"{self.spec.name} needs depth from {missing}; none was sent")
            cameras = {
                k: g if isinstance(g, CameraGeometry) else from_wire(CameraGeometry, g)
                for k, g in (geometry or {}).items()
            }
            extra = {"depth": depth, "geometry": cameras}
        with self._lock:
            if self.recorder is not None:
                self.recorder.start()
            started = time.perf_counter()
            try:
                turn = self.policy.act(images, np.asarray(state, np.float32), prompt, **extra)
            finally:
                activations = self.recorder.stop() if self.recorder is not None else None
        if turn.chunk is not None and turn.chunk.shape[1] != self.spec.action_dim:
            raise ValueError(
                f"{self.spec.name} returned a chunk {turn.chunk.shape[1]} wide; its spec says {self.spec.action_dim}"
            )
        timings = {"policy_ms": (time.perf_counter() - started) * 1e3, **turn.timings}
        return dataclasses.replace(turn, timings=timings, activations=activations)


class RemotePolicy:
    """A ``PolicyHost`` served by ``archscope policy``."""

    def __init__(self, address: Address, secret: bytes | None = None) -> None:
        self.proxy = Proxy(address, "policy", secret)

    def info(self) -> PolicySpec:
        return from_wire(PolicySpec, self.proxy.call("info"))

    def graph(self) -> dict[str, Any] | None:
        return self.proxy.call("graph")

    def reset(self) -> None:
        self.proxy.call("reset")

    def act(
        self,
        images: dict[str, np.ndarray],
        state: np.ndarray,
        prompt: str,
        depth: dict[str, np.ndarray] | None = None,
        geometry: dict[str, CameraGeometry] | None = None,
    ) -> Turn:
        extra = {} if depth is None else {"depth": depth, "geometry": geometry or {}}
        return from_wire(
            Turn, self.proxy.call("act", images=images, state=np.asarray(state, np.float32), prompt=prompt, **extra)
        )


def serve(make: Callable[[], Policy], argv: list[str] | None = None, prog: str = "archscope policy") -> None:
    """Build a policy with ``make`` and serve it, with the port, address and key options of ``archscope policy``.
    The key is checked before the policy is built, so a wrong key fails before a model loads."""
    parser = argparse.ArgumentParser(prog=prog)
    _serve_options(parser)
    args = parser.parse_args(argv)
    _serve(make, args, parser)


def _serve_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", type=int, default=8797)
    parser.add_argument("--host", default=LOOPBACK, help="address to listen on; 0.0.0.0 for every interface")
    parser.add_argument("--key", default="default", help="default, env:NAME, file:PATH or saved:NAME")
    parser.add_argument("--no-warmup", action="store_true")


def _serve(make: Callable[[], Policy], args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    try:
        secret = KeyRef.parse(args.key).resolve()
    except ConnectorError as exc:
        parser.error(str(exc))
    started = time.perf_counter()
    host = PolicyHost(make(), warmup=not args.no_warmup)
    log = lambda message: print(f"[archscope policy] {message}", flush=True)
    log(f"{host.spec.name} ready in {time.perf_counter() - started:.0f}s; key {args.key} ({fingerprint(secret)})")
    serve_threaded(host, POLICY_METHODS, args.port, log, host=args.host, secret=secret)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="archscope policy", description="Serve a policy to the archscope app.")
    parser.add_argument(
        "spec", help="module:Class or path/to/file.py:Class implementing archscope.robot.interfaces.Policy"
    )
    _serve_options(parser)
    args = parser.parse_args(argv)
    _serve(lambda: load_object(args.spec)(), args, parser)


if __name__ == "__main__":
    main()

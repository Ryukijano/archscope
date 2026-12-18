"""Calls between archscope processes: a method name and keyword arguments in, a result or an error out.

The policy, the simulator and the web app usually run in different Python
environments, so nothing is pickled. Each frame is a JSON header followed by
raw binary buffers; numpy arrays and bytes travel as buffers, dataclasses as
dicts of their fields. Connections open with a shared token read from a file
that only the user can read, and servers bind 127.0.0.1.
"""

from __future__ import annotations

import dataclasses
import hmac
import importlib
import importlib.util
import json
import os
import secrets
import selectors
import socket
import struct
import sys
import threading
import traceback
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

KEY_ENV = "ARCHSCOPE_KEY_FILE"
_LENGTH = struct.Struct("!Q")
MAX_FRAME_BYTES = 256 << 20  # several camera frames of a step fit many times over
HELLO_BYTES = 4096  # the first frame carries only the token


class RemoteError(Exception):
    """The remote method raised; the message names the remote exception type."""


def key_file() -> Path:
    if os.environ.get(KEY_ENV):
        return Path(os.environ[KEY_ENV])
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "archscope" / "rpc.key"


def token() -> bytes:
    """This user's shared secret, created on first use with mode 0600."""
    path = key_file()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            return path.read_bytes()
        with os.fdopen(fd, "wb") as f:
            f.write(secrets.token_bytes(32))
    return path.read_bytes()


def _flatten(value: Any, buffers: list[bytes]) -> Any:
    if isinstance(value, np.ndarray):
        buffers.append(np.ascontiguousarray(value).tobytes())
        return {"__array__": len(buffers) - 1, "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, (bytes, bytearray)):
        buffers.append(bytes(value))
        return {"__bytes__": len(buffers) - 1}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _flatten(getattr(value, f.name), buffers) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _flatten(v, buffers) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_flatten(v, buffers) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _restore(value: Any, buffers: list[bytes]) -> Any:
    if isinstance(value, dict):
        if "__array__" in value:
            raw = buffers[value["__array__"]]
            return np.frombuffer(raw, dtype=np.dtype(value["dtype"])).reshape(value["shape"]).copy()
        if "__bytes__" in value:
            return buffers[value["__bytes__"]]
        return {k: _restore(v, buffers) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore(v, buffers) for v in value]
    return value


def send(sock: socket.socket, message: Any) -> None:
    buffers: list[bytes] = []
    header = json.dumps({"body": _flatten(message, buffers), "buffers": [len(b) for b in buffers]}).encode()
    sock.sendall(b"".join([_LENGTH.pack(len(header)), header, *buffers]))


def _read_exactly(sock: socket.socket, n: int) -> bytes:
    chunks, remaining = [], n
    while remaining:
        chunk = sock.recv(min(remaining, 1 << 20))
        if not chunk:
            raise ConnectionError("connection closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def receive(sock: socket.socket, limit: int = MAX_FRAME_BYTES) -> Any:
    """One frame; a frame larger than ``limit`` bytes is refused before it is read."""
    (length,) = _LENGTH.unpack(_read_exactly(sock, _LENGTH.size))
    if length > limit:
        raise ValueError(f"frame header of {length} bytes exceeds {limit}")
    header = json.loads(_read_exactly(sock, length))
    sizes = header["buffers"]
    if not all(isinstance(n, int) and n >= 0 for n in sizes) or length + sum(sizes) > limit:
        raise ValueError(f"frame exceeds {limit} bytes")
    buffers = [_read_exactly(sock, n) for n in sizes]
    return _restore(header["body"], buffers)


class Proxy:
    """A connection to one server. Calls are serialized; after a dropped connection the next call reconnects."""

    def __init__(self, port: int, name: str, host: str = "127.0.0.1") -> None:
        self.address, self.name = (host, port), name
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None

    def call(self, method: str, **kwargs: Any) -> Any:
        with self._lock:
            try:
                if self._sock is None:
                    self._sock = socket.create_connection(self.address)
                    send(self._sock, {"token": token().hex()})
                send(self._sock, {"method": method, "kwargs": kwargs})
                reply = receive(self._sock)
            except OSError:
                self.close()
                raise
        if "error" in reply:
            raise RemoteError(f"{self.name}.{method}: {reply['error']}")
        return reply["result"]

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


def _answer(target: object, methods: frozenset[str], message: dict) -> dict:
    method = message.get("method")
    if method not in methods:
        return {"error": f"ValueError: unknown method {method!r}"}
    try:
        return {"result": getattr(target, method)(**message.get("kwargs", {}))}
    except Exception as exc:
        traceback.print_exc()
        return {"error": f"{type(exc).__name__}: {exc}"}


def _authenticate(sock: socket.socket) -> bool:
    try:
        hello = receive(sock, HELLO_BYTES)
        return isinstance(hello, dict) and hmac.compare_digest(str(hello.get("token", "")), token().hex())
    except (OSError, ValueError):
        return False


def _listen(port: int) -> socket.socket:
    server = socket.create_server(("127.0.0.1", port))
    server.listen()
    return server


def serve_threaded(
    target: object,
    methods: Iterable[str],
    port: int,
    log: Callable[[str], None] = print,
    ready: Callable[[int], None] | None = None,
) -> None:
    """Serve ``methods`` of ``target`` to any number of clients, one thread each. ``target`` does its own locking.

    ``ready`` receives the bound port (useful with ``port=0``).
    """
    allowed = frozenset(methods)

    def client(sock: socket.socket) -> None:
        with sock:
            if not _authenticate(sock):
                log("refused a client with the wrong token")
                return
            while True:
                try:
                    message = receive(sock)
                except (OSError, ValueError):
                    return
                send(sock, _answer(target, allowed, message))

    with _listen(port) as server:
        log(f"listening on 127.0.0.1:{server.getsockname()[1]}")
        if ready is not None:
            ready(server.getsockname()[1])
        while True:
            sock, _ = server.accept()
            threading.Thread(target=client, args=(sock,), daemon=True).start()


def serve_polled(
    target: object,
    methods: Iterable[str],
    port: int,
    idle: Callable[[], None],
    log: Callable[[str], None] = print,
    interval: float = 0.02,
) -> None:
    """Serve on the calling thread, which must stay the only one touching ``target`` (Isaac Sim's Kit loop).

    Requests from all clients are answered in arrival order; ``idle`` runs whenever none arrived for ``interval``.
    """
    allowed = frozenset(methods)
    selector = selectors.DefaultSelector()
    server = _listen(port)
    selector.register(server, selectors.EVENT_READ, data=None)
    log(f"listening on 127.0.0.1:{server.getsockname()[1]}")
    while True:
        events = selector.select(timeout=interval)
        if not events:
            idle()
        for key, _ in events:
            sock: socket.socket | None = key.data
            if sock is None:
                client, _ = server.accept()
                client.settimeout(10)
                if _authenticate(client):
                    selector.register(client, selectors.EVENT_READ, data=client)
                else:
                    log("refused a client with the wrong token")
                    client.close()
                continue
            try:
                message = receive(sock)
            except (OSError, ValueError):
                selector.unregister(sock)
                sock.close()
                continue
            send(sock, _answer(target, allowed, message))


def load_object(spec: str) -> Any:
    """``package.module:Name`` or ``path/to/file.py:Name``."""
    target, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"expected module:Name, got {spec!r}")
    if not target.endswith(".py"):
        return getattr(importlib.import_module(target), attr)
    path = Path(target).resolve()
    name = f"_archscope_{path.stem}"
    if name not in sys.modules:
        sys.path.insert(0, str(path.parent))
        loader = importlib.util.spec_from_file_location(name, path)
        if loader is None or loader.loader is None:
            raise ImportError(f"cannot load {path}")
        module = importlib.util.module_from_spec(loader)
        sys.modules[name] = module
        loader.loader.exec_module(module)
    return getattr(sys.modules[name], attr)

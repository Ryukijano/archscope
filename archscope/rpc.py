"""Calls between archscope processes: a method name and keyword arguments in, a result or an error out.

The policy, the simulator and the web app usually run in different Python
environments, so nothing is pickled. Each frame is a JSON header followed by
raw binary buffers; numpy arrays and bytes travel as buffers, dataclasses as
dicts of their fields.

A connection opens with a challenge in both directions: each end sends a
random nonce and proves, with an HMAC over both nonces, that it holds the
shared key. The key itself never crosses the network; the traffic after the
handshake is not encrypted. Servers bind 127.0.0.1 unless
told otherwise. docs/connectors.md specifies the handshake.
"""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import importlib
import importlib.util
import json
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

from archscope.connectors import default_key

PROTOCOL = 2
_LENGTH = struct.Struct("!Q")
MAX_FRAME_BYTES = 256 << 20  # several camera frames of a step fit many times over
HELLO_BYTES = 4096  # handshake frames are small; a larger one is refused unread
HANDSHAKE_TIMEOUT_S = 10.0
LOOPBACK = "127.0.0.1"
Address = tuple[str, int]


class RemoteError(Exception):
    """The remote method raised; the message names the remote exception type."""


class UnauthorizedError(ConnectionError):
    """The server refused this connection's key."""


class ProtocolError(ConnectionError):
    """The other end does not speak this version of the archscope protocol."""


def _mac(secret: bytes, side: str, server_nonce: str, client_nonce: str) -> str:
    message = f"archscope-rpc-{PROTOCOL}:{side}:{server_nonce}:{client_nonce}".encode()
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


def _is_nonce(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 32 and all(c in "0123456789abcdef" for c in value)


def handshake(sock: socket.socket, secret: bytes) -> None:
    """Client side: prove this end holds the key, then check that the server holds it too."""
    sock.settimeout(HANDSHAKE_TIMEOUT_S)
    try:
        hello = receive(sock, HELLO_BYTES)
    except TimeoutError:
        raise ProtocolError("no handshake from the server: it is not archscope, or an archscope before 0.2") from None
    if not isinstance(hello, dict) or hello.get("archscope_rpc") != PROTOCOL or not _is_nonce(hello.get("nonce")):
        raise ProtocolError(f"the server does not speak archscope protocol {PROTOCOL}: {str(hello)[:80]}")
    server_nonce, client_nonce = hello["nonce"], secrets.token_hex(16)
    send(sock, {"mac": _mac(secret, "client", server_nonce, client_nonce), "nonce": client_nonce})
    verdict = receive(sock, HELLO_BYTES)
    if not isinstance(verdict, dict) or not verdict.get("ok"):
        raise UnauthorizedError("the server refused this key")
    if not hmac.compare_digest(str(verdict.get("mac", "")), _mac(secret, "server", server_nonce, client_nonce)):
        raise UnauthorizedError("the server accepted the connection but could not prove it holds this key")
    sock.settimeout(None)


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
    """A connection to one server. Calls are serialized; after a dropped connection the next call reconnects.

    ``secret`` is the shared key; by default this user's key (see ``archscope.connectors.default_key``).
    """

    def __init__(self, address: Address, name: str, secret: bytes | None = None) -> None:
        self.address, self.name, self._secret = address, name, secret
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None

    def call(self, method: str, **kwargs: Any) -> Any:
        with self._lock:
            try:
                if self._sock is None:
                    self._sock = socket.create_connection(self.address, timeout=HANDSHAKE_TIMEOUT_S)
                    handshake(self._sock, self._secret if self._secret is not None else default_key())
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


def _authenticate(sock: socket.socket, secret: bytes, log: Callable[[str], None]) -> bool:
    """Server side: challenge the client, and on success prove this end holds the key too.

    Only a wrong answer is logged; a client that closes without answering (a port probe) is not.
    """
    server_nonce = secrets.token_hex(16)
    try:
        sock.settimeout(HANDSHAKE_TIMEOUT_S)
        send(sock, {"archscope_rpc": PROTOCOL, "nonce": server_nonce})
        answer = receive(sock, HELLO_BYTES)
    except (OSError, ValueError):
        return False
    client_nonce = str(answer.get("nonce")) if isinstance(answer, dict) else ""
    ok = _is_nonce(client_nonce) and hmac.compare_digest(
        str(answer.get("mac", "")), _mac(secret, "client", server_nonce, client_nonce)
    )
    if not ok:
        log("refused a client with the wrong key")
    try:
        if ok:
            send(sock, {"ok": True, "mac": _mac(secret, "server", server_nonce, client_nonce)})
        else:
            send(sock, {"error": "unauthorized"})
        sock.settimeout(None)
    except OSError:
        return False
    return ok


def _listen(host: str, port: int) -> socket.socket:
    server = socket.create_server((host, port))
    server.listen()
    return server


def serve_threaded(
    target: object,
    methods: Iterable[str],
    port: int,
    log: Callable[[str], None] = print,
    ready: Callable[[int], None] | None = None,
    host: str = LOOPBACK,
    secret: bytes | None = None,
) -> None:
    """Serve ``methods`` of ``target`` to any number of clients, one thread each. ``target`` does its own locking.

    ``ready`` receives the bound port (useful with ``port=0``). ``secret`` defaults to this user's key.
    """
    allowed = frozenset(methods)
    key = secret if secret is not None else default_key()

    def client(sock: socket.socket) -> None:
        with sock:
            if not _authenticate(sock, key, log):
                return
            while True:
                try:
                    message = receive(sock)
                except (OSError, ValueError):
                    return
                send(sock, _answer(target, allowed, message))

    with _listen(host, port) as server:
        log(f"listening on tcp://{host}:{server.getsockname()[1]}")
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
    host: str = LOOPBACK,
    secret: bytes | None = None,
) -> None:
    """Serve on the calling thread, which must stay the only one touching ``target`` (Isaac Sim's Kit loop).

    Requests from all clients are answered in arrival order; ``idle`` runs whenever none arrived for ``interval``.
    """
    allowed = frozenset(methods)
    shared = secret if secret is not None else default_key()
    selector = selectors.DefaultSelector()
    server = _listen(host, port)
    selector.register(server, selectors.EVENT_READ, data=None)
    log(f"listening on tcp://{host}:{server.getsockname()[1]}")
    while True:
        events = selector.select(timeout=interval)
        if not events:
            idle()
        for ready, _ in events:
            sock: socket.socket | None = ready.data
            if sock is None:
                client, _ = server.accept()
                if _authenticate(client, shared, log):
                    selector.register(client, selectors.EVENT_READ, data=client)
                else:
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

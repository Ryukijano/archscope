"""Process-to-process calls: plain dicts over ``multiprocessing.connection``, authenticated with a per-user key.

The policy, the simulator and the web app often live in different Python
environments (an LLM stack, Isaac Sim's bundled Python, a robotics env), so
messages carry only builtins, bytes and packed arrays — never numpy pickles.

The key is a random 32-byte file under the user's config directory, created
with mode 0600 on first use. ``multiprocessing.connection`` unpickles what it
receives, so the key is what keeps other local users from talking to the
processes. Servers bind 127.0.0.1 only.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import secrets
import sys
import threading
import traceback
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any, Callable

import numpy as np

KEY_ENV = "ARCHSCOPE_KEY_FILE"


def key_file() -> Path:
    if os.environ.get(KEY_ENV):
        return Path(os.environ[KEY_ENV])
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "archscope" / "rpc.key"


def authkey() -> bytes:
    """The shared secret for this user's archscope processes (created on first use, readable by the owner only)."""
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


def pack(array: np.ndarray) -> dict:
    array = np.ascontiguousarray(array)
    return {"dtype": str(array.dtype), "shape": list(array.shape), "data": array.tobytes()}


def unpack(blob: dict) -> np.ndarray:
    return np.frombuffer(blob["data"], dtype=blob["dtype"]).reshape(blob["shape"])


def load_object(spec: str) -> Any:
    """``package.module:Name`` or ``path/to/file.py:Name``."""
    target, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"expected module:Name, got {spec!r}")
    if target.endswith(".py"):
        path = Path(target).resolve()
        sys.path.insert(0, str(path.parent))
        name = f"_archscope_{path.stem}"
        module = sys.modules.get(name)
        if module is None:
            loader = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(loader)
            sys.modules[name] = module
            loader.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    return getattr(module, attr)


class RpcError(RuntimeError):
    pass


class RpcClient:
    """One connection; calls are serialized so several threads can share it."""

    def __init__(self, port: int, name: str = "service", host: str = "127.0.0.1") -> None:
        self.name, self.port = name, port
        self.lock = threading.Lock()
        self.conn = Client((host, port), authkey=authkey())

    def call(self, op: str, **kwargs) -> dict:
        with self.lock:
            self.conn.send({"op": op, **kwargs})
            reply = self.conn.recv()
        if not reply.pop("ok"):
            raise RpcError(f"{self.name} {op}: {reply['error']}")
        return reply

    def close(self) -> None:
        self.conn.close()


def serve_threaded(port: int, handle: Callable[[dict], dict], log: Callable[[str], None] = print) -> None:
    """Answer any number of clients, one thread each; ``handle`` must do its own locking."""

    def client(conn) -> None:
        with conn:
            while True:
                try:
                    msg = conn.recv()
                except (EOFError, OSError):
                    return
                try:
                    conn.send({"ok": True, **handle(msg)})
                except Exception as exc:  # noqa: BLE001 - reported to the caller; the server keeps running
                    traceback.print_exc()
                    conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    with Listener(("127.0.0.1", port), authkey=authkey()) as listener:
        log(f"listening on 127.0.0.1:{port}")
        while True:
            try:
                conn = listener.accept()
            except Exception as exc:  # noqa: BLE001 - a client with the wrong key must not stop the server
                log(f"rejected a connection: {type(exc).__name__}")
                continue
            threading.Thread(target=client, args=(conn,), daemon=True).start()

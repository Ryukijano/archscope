"""Connectors: how the archscope app finds the station, the policy and the simulator's stream.

The specification is docs/connectors.md; this module is its reference implementation.
A connector file names each link's address and where its key comes from, never the key itself:

    {
      "archscope_connectors": 1,
      "station": {"address": "tcp://127.0.0.1:8796", "key": "default"},
      "policy": {"address": "tcp://gpu-box:8797", "key": "env:ARCHSCOPE_POLICY_KEY"},
      "stream": {"address": "http://{host}:8211/"}
    }
"""

from __future__ import annotations

import base64
import dataclasses
import hashlib
import json
import os
import re
import secrets
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

VERSION = 1
VERSION_FIELD = "archscope_connectors"
Role = Literal["station", "policy", "stream"]
ROLES: tuple[Role, ...] = ("station", "policy", "stream")
KEY_PREFIX = "asc_"
KEY_ENV = "ARCHSCOPE_KEY_FILE"
_SAVED_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConnectorError(ValueError):
    """A connector file, address or key reference that does not follow the specification."""


def config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "archscope"


def new_key() -> str:
    """A new key: ``asc_`` and 43 URL-safe characters (32 random bytes)."""
    return KEY_PREFIX + base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=")


def fingerprint(secret: bytes) -> str:
    """Eight hex characters that identify a key without revealing any of it; equal keys have equal fingerprints."""
    return hashlib.sha256(b"archscope-key\0" + secret).hexdigest()[:8]


def write_private(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` readable by this user only, replacing it atomically."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def default_key_file() -> Path:
    return Path(os.environ[KEY_ENV]) if os.environ.get(KEY_ENV) else config_dir() / "rpc.key"


def _key_from_file(path: Path) -> bytes:
    """A key file's key in its printable form: an ``asc_`` key as written; a 0.1 file's raw bytes as hex."""
    raw = path.read_bytes()
    text = raw.strip()
    return text if text.startswith(KEY_PREFIX.encode()) else raw.hex().encode()


def _key_file(path: Path) -> bytes:
    """The key in ``path``, created with a new key on first use, readable by this user only."""
    if not path.exists():
        try:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            with os.fdopen(fd, "w") as f:
                f.write(new_key() + "\n")
    return _key_from_file(path)


def default_key() -> bytes:
    """This user's link key. Files written by archscope 0.1 hold 32 raw bytes, which read as 64 hex characters."""
    return _key_file(default_key_file())


def app_key() -> bytes:
    """The key another machine sends to change the web app's connections. It is not a link key, because it crosses
    the network in the clear whenever the page is served over plain HTTP."""
    return _key_file(config_dir() / "app.key")


class SavedKeys:
    """Keys typed into the app, in one file readable by this user only. Names are what connector files refer to."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or config_dir() / "keys.json"

    def _read(self) -> dict[str, str]:
        if not self.path.exists():
            return {}
        data = json.loads(self.path.read_text())
        return {k: v for k, v in data.items() if isinstance(k, str) and isinstance(v, str)}

    def get(self, name: str) -> bytes:
        keys = self._read()
        if name not in keys:
            raise ConnectorError(f"no saved key named {name!r} in {self.path}")
        return keys[name].encode()

    def save(self, name: str, secret: str) -> None:
        if not _SAVED_NAME.fullmatch(name):
            raise ConnectorError(f"a saved key name is lowercase letters, digits, - and _; got {name!r}")
        secret = secret.strip()
        if not secret or any(c.isspace() for c in secret):
            raise ConnectorError("a key is one word with no spaces")
        write_private(self.path, json.dumps({**self._read(), name: secret}, indent=2).encode())


@dataclasses.dataclass(frozen=True)
class KeyRef:
    """Where a link's key comes from: ``default``, ``env:NAME``, ``file:PATH`` or ``saved:NAME``."""

    source: Literal["default", "env", "file", "saved"]
    value: str = ""

    @classmethod
    def parse(cls, text: str) -> KeyRef:
        if text == "default":
            return cls("default")
        source, sep, value = text.partition(":")
        if not sep or not value:
            raise ConnectorError(f"key must be default, env:NAME, file:PATH or saved:NAME; got {text!r}")
        if source == "env" and _ENV_NAME.fullmatch(value):
            return cls("env", value)
        if source == "file":
            return cls("file", value)
        if source == "saved" and _SAVED_NAME.fullmatch(value):
            return cls("saved", value)
        raise ConnectorError(f"key must be default, env:NAME, file:PATH or saved:NAME; got {text!r}")

    def __str__(self) -> str:
        return self.source if self.source == "default" else f"{self.source}:{self.value}"

    def resolve(self, saved: SavedKeys | None = None) -> bytes:
        if self.source == "default":
            return default_key()
        if self.source == "env":
            if not os.environ.get(self.value):
                raise ConnectorError(f"environment variable {self.value} is not set")
            return os.environ[self.value].strip().encode()
        if self.source == "file":
            path = Path(self.value).expanduser()
            if not path.is_file():
                raise ConnectorError(f"key file {path} does not exist")
            return _key_from_file(path)
        return (saved or SavedKeys()).get(self.value)


@dataclasses.dataclass(frozen=True)
class Connector:
    """One link. Station and policy addresses are ``tcp://HOST:PORT`` and their key defaults to ``default``; a stream
    address is the viewer page's URL, where ``{host}`` stands for the host name the browser used to reach the app,
    and a stream has no key."""

    role: Role
    address: str
    key: KeyRef | None = None

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ConnectorError(f"unknown link {self.role!r}; links are {', '.join(ROLES)}")
        if self.role == "stream":
            url = urlsplit(self.address.replace("{host}", "localhost"))
            if url.scheme not in ("http", "https") or not url.hostname:
                raise ConnectorError(f"a stream address is an http(s) URL; got {self.address!r}")
            if self.key is not None:
                raise ConnectorError("a stream takes no key: the simulator's stream has no authentication of its own")
        else:
            self.host_port()
            if self.key is None:
                object.__setattr__(self, "key", KeyRef("default"))

    def host_port(self) -> tuple[str, int]:
        url = urlsplit(self.address)
        try:
            port = url.port
        except ValueError:
            port = None
        if url.scheme != "tcp" or not url.hostname or port is None or url.path not in ("", "/"):
            raise ConnectorError(f"a {self.role} address is tcp://HOST:PORT; got {self.address!r}")
        return url.hostname, port

    def secret(self, saved: SavedKeys | None = None) -> bytes:
        if self.key is None:
            raise ConnectorError(f"a {self.role} link has no key")
        return self.key.resolve(saved)

    def to_json(self) -> dict[str, str]:
        return {"address": self.address} if self.key is None else {"address": self.address, "key": str(self.key)}


def parse(data: Mapping[str, Any]) -> dict[Role, Connector]:
    """Check a connector file's contents against version 1 of the specification."""
    if not isinstance(data, Mapping):
        raise ConnectorError("a connector file is a JSON object")
    version = data.get(VERSION_FIELD)
    if version != VERSION:
        raise ConnectorError(f"{VERSION_FIELD} must be {VERSION}; got {version!r}")
    unknown = sorted(set(data) - {VERSION_FIELD, *ROLES})
    if unknown:
        raise ConnectorError(f"unknown fields {unknown}; a connector file has {VERSION_FIELD} and {', '.join(ROLES)}")
    links: dict[Role, Connector] = {}
    for role in ROLES:
        if role not in data:
            continue
        entry = data[role]
        if not isinstance(entry, Mapping):
            raise ConnectorError(f"{role} must be an object")
        extra = sorted(set(entry) - {"address", "key"})
        if extra:
            raise ConnectorError(f"{role} has unknown fields {extra}; a link has address and key")
        if not isinstance(entry.get("address"), str):
            raise ConnectorError(f"{role}.address must be a string")
        key = entry.get("key")
        if key is not None and not isinstance(key, str):
            raise ConnectorError(f"{role}.key must be a string")
        links[role] = Connector(role, entry["address"], KeyRef.parse(key) if key is not None else None)
    return links


def dump(links: Mapping[Role, Connector]) -> dict[str, Any]:
    return {VERSION_FIELD: VERSION, **{role: links[role].to_json() for role in ROLES if role in links}}


def load(path: Path) -> dict[Role, Connector]:
    try:
        data = json.loads(Path(path).read_text())
    except ValueError as exc:
        raise ConnectorError(f"{path} is not JSON: {exc}") from None
    return parse(data)


def save(path: Path, links: Mapping[Role, Connector]) -> None:
    """Connector files hold no secrets, but they say where the keys are, so they are kept private too."""
    write_private(Path(path), (json.dumps(dump(links), indent=2) + "\n").encode())

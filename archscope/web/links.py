"""The app's links to its station, policy and stream: open them from connectors, report their state, replace them."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from archscope import connectors
from archscope.connectors import Connector, ConnectorError, KeyRef, Role, SavedKeys, fingerprint
from archscope.robot.policy_host import RemotePolicy
from archscope.robot.station import RemoteStation
from archscope.rpc import ProtocolError, UnauthorizedError, load_object
from archscope.web.app import App, ConnectedPolicy, ConnectedRobot
from archscope.web.errors import BadRequestError, ConflictError


@dataclasses.dataclass
class LinkState:
    """What the Connections panel shows for one link. It never holds a key, only the key's source and fingerprint."""

    role: Role
    address: str = ""
    key: str = ""
    fingerprint: str = ""
    state: str = "not set"  # connected | not set | in process | unreachable | wrong key | not archscope | error
    detail: str = ""


def _classify(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, UnauthorizedError):
        return "wrong key", "the server refused this key; both ends must use the same key"
    if isinstance(exc, ProtocolError):
        return "not archscope", str(exc)
    if isinstance(exc, ConnectorError):
        return "error", str(exc)
    if isinstance(exc, OSError):
        return "unreachable", f"{type(exc).__name__}: {exc}"
    return "error", f"{type(exc).__name__}: {exc}"


class Links:
    """Opens connectors into the parts ``App`` uses, and keeps the connector file in step with what is connected.

    ``embodiment`` overrides the robot adapter a station names. ``in_process`` labels parts that were built in
    this process (the demo's station, a policy loaded with ``--policy module:Class``) rather than connected.
    """

    def __init__(
        self,
        path: Path | None,
        links: Mapping[Role, Connector] | None = None,
        embodiment: str | None = None,
        saved: SavedKeys | None = None,
        in_process: Mapping[Role, str] | None = None,
    ) -> None:
        self.path, self.embodiment, self.saved = path, embodiment, saved or SavedKeys()
        self.links: dict[Role, Connector] = dict(links or {})
        self.states: dict[Role, LinkState] = {role: LinkState(role) for role in connectors.ROLES}
        for role, label in (in_process or {}).items():
            self.states[role] = LinkState(role, address=label, state="in process")

    def open_all(self, app: App) -> None:
        """Connect every link that has a connector; a link that fails is reported, not fatal."""
        for role in connectors.ROLES:
            if role in self.links:
                try:
                    self._apply(app, self.links[role], self.links[role].secret(self.saved))
                except Exception as exc:
                    self._record(self.links[role], None, exc)

    def status(self) -> list[dict[str, Any]]:
        return [dataclasses.asdict(self.states[role]) for role in connectors.ROLES]

    def test(self, connector: Connector, entered_key: str | None = None) -> dict[str, Any]:
        """Open the link, ask the other end what it is, and close it again. Nothing in the app changes."""
        try:
            secret = self._secret(connector, entered_key)
            described = self._describe(connector, secret)
        except Exception as exc:
            state, detail = _classify(exc)
            return {"state": state, "detail": detail}
        return {"state": "connected", "detail": described, "fingerprint": fingerprint(secret) if secret else ""}

    def connect(self, app: App, connector: Connector, entered_key: str | None = None) -> dict[str, Any]:
        """Replace one of the app's links, then save the connector file. A key typed in is saved under the role's
        name and the connector refers to it as ``saved:<role>``."""
        if app.episode.active:
            raise ConflictError("an episode is running; stop it before changing connections")
        if entered_key:
            self.saved.save(connector.role, entered_key)
            connector = dataclasses.replace(connector, key=KeyRef("saved", connector.role))
        try:
            secret = connector.secret(self.saved) if connector.role != "stream" else b""
            self._apply(app, connector, secret)
        except Exception as exc:
            self._record(connector, None, exc)
            state, detail = _classify(exc)
            raise ConflictError(f"{connector.role}: {state}: {detail}") from None
        self.links[connector.role] = connector
        if self.path is not None:
            connectors.save(self.path, self.links)
        return dataclasses.asdict(self.states[connector.role])

    def _secret(self, connector: Connector, entered_key: str | None) -> bytes:
        if connector.role == "stream":
            return b""
        return entered_key.strip().encode() if entered_key else connector.secret(self.saved)

    def _describe(self, connector: Connector, secret: bytes) -> str:
        if connector.role == "stream":
            return "a stream is a web page the browser opens; the app does not check it"
        host_port = connector.host_port()
        if connector.role == "station":
            remote = RemoteStation(host_port, secret)
            try:
                info = remote.info()
            finally:
                remote.proxy.close()
            return f"{info.robot} in {info.simulator}"
        policy = RemotePolicy(host_port, secret)
        try:
            spec = policy.info()
        finally:
            policy.proxy.close()
        return spec.name + (f" ({spec.runtime})" if spec.runtime else "")

    def _apply(self, app: App, connector: Connector, secret: bytes) -> None:
        if connector.role == "stream":
            app.replace(stream_url=connector.address)
            self._record(connector, secret, None, "the browser opens this page; the app does not check it")
            return
        host_port = connector.host_port()
        if connector.role == "station":
            station = RemoteStation(host_port, secret)
            info = station.info()
            spec = self.embodiment or info.embodiment
            if not spec:
                raise ConnectorError("the station names no robot adapter; start the app with --embodiment module:Class")
            app.replace(robot=ConnectedRobot(station, load_object(spec)(info)))
            self._record(connector, secret, None, f"{info.robot} in {info.simulator}")
            return
        policy = RemotePolicy(host_port, secret)
        spec_ = policy.info()
        app.replace(policy=ConnectedPolicy(policy, spec_), graph=policy.graph())
        self._record(connector, secret, None, spec_.name)

    def _record(self, connector: Connector, secret: bytes | None, exc: Exception | None, detail: str = "") -> None:
        state, detail = _classify(exc) if exc is not None else ("connected", detail)
        key = str(connector.key) if connector.key is not None else ""
        self.states[connector.role] = LinkState(
            connector.role, connector.address, key, fingerprint(secret) if secret else "", state, detail
        )


def parse_connector(body: Mapping[str, Any]) -> tuple[Connector, str | None]:
    """A connector from a request body: role, address, and either a key reference or a key typed in."""
    role, address, key, entered = body.get("role"), body.get("address"), body.get("key"), body.get("entered_key")
    if not isinstance(role, str) or not isinstance(address, str):
        raise BadRequestError("role and address must be strings")
    if entered is not None and (not isinstance(entered, str) or not entered.strip()):
        raise BadRequestError("entered_key must be a non-empty string")
    if key is not None and not isinstance(key, str):
        raise BadRequestError("key must be a string")
    try:
        ref = KeyRef.parse(key) if key and role != "stream" else None
        return Connector(role, address.strip(), ref), entered  # type: ignore[arg-type]
    except ConnectorError as exc:
        raise BadRequestError(str(exc)) from None

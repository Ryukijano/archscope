"""HTTP for the web app: static files, a JSON API over ``App``, and episode images from the runs folder."""

from __future__ import annotations

import dataclasses
import hmac
import ipaddress
import json
import mimetypes
import traceback
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import numpy as np

from archscope.rpc import RemoteError
from archscope.web.app import App
from archscope.web.errors import BadRequestError, ConflictError, ForbiddenError, NotFoundError
from archscope.web.links import Links, parse_connector

STATIC = Path(__file__).with_name("static")
MAX_BODY = 1 << 20
KEY_HEADER = "X-Archscope-Key"
GUARDED = {"/api/connectors", "/api/connectors/test"}  # these reach out to any address, with keys


@dataclasses.dataclass(frozen=True)
class Raw:
    body: bytes
    content_type: str


def _json_default(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _number(params: dict[str, Any], key: str, default: float | None = None) -> float:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BadRequestError(f"{key} must be a number")
    return float(value)


def _vector(params: dict[str, Any], key: str, length: int = 3) -> list[float]:
    value = params.get(key)
    if not isinstance(value, list) or len(value) != length or not all(isinstance(v, (int, float)) for v in value):
        raise BadRequestError(f"{key} must be a list of {length} numbers")
    return [float(v) for v in value]


def _text(params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value.strip():
        raise BadRequestError(f"{key} must be a non-empty string")
    return value.strip()


def routes(app: App, links: Links | None = None) -> dict[tuple[str, str], Callable[[dict[str, Any]], Any]]:
    """(method, path) -> handler(params). Parameters are checked here, where the request enters."""

    def require_links() -> Links:
        if links is None:
            raise NotFoundError("this app was started without connections")
        return links

    def test_link(b: dict[str, Any]) -> Any:
        connector, entered = parse_connector(b)
        return require_links().test(connector, entered)

    def connect(b: dict[str, Any]) -> Any:
        connector, entered = parse_connector(b)
        return require_links().connect(app, connector, entered)

    def activations(q: dict[str, Any]) -> Any:
        try:
            seq = int(q.get("seq", ""))
        except ValueError:
            raise BadRequestError("seq must be an integer") from None
        if seq not in app.activations:
            raise NotFoundError(f"no activations for step {seq}")
        return app.activations[seq]

    def graph(q: dict[str, Any]) -> Any:
        if app.graph is None:
            raise NotFoundError("no model to show")
        return app.graph

    def run(b: dict[str, Any]) -> Any:
        chunks = int(np.clip(_number(b, "chunks", 20), 1, 500))
        return app.run(_text(b, "prompt"), chunks, reset=bool(b.get("reset", True)))

    def jog(b: dict[str, Any]) -> Any:
        grip = None if b.get("grip") is None else _number(b, "grip")
        delta = _vector(b, "delta") if "delta" in b else [0.0, 0.0, 0.0]
        return app.jog(_text(b, "arm"), delta, grip)

    def move_body(b: dict[str, Any]) -> Any:
        app.move_body(_text(b, "name"), _vector(b, "pos"))
        return {}

    def camera(b: dict[str, Any]) -> Any:
        app.set_camera(_vector(b, "eye"), _vector(b, "target"))
        return {}

    def shuffle(b: dict[str, Any]) -> Any:
        seed = b.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise BadRequestError("seed must be an integer")
        return app.shuffle(seed)

    return {
        ("GET", "/api/config"): lambda q: app.config(),
        ("GET", "/api/state"): lambda q: app.episode.snapshot(),
        ("GET", "/api/graph"): graph,
        ("GET", "/api/activations"): activations,
        ("GET", "/api/robot"): lambda q: app.robot_state(),
        ("GET", "/api/bodies"): lambda q: app.bodies(),
        ("GET", "/api/view.jpg"): lambda q: Raw(app.view(), "image/jpeg"),
        ("GET", "/api/view_geometry"): lambda q: app.view_geometry(),
        ("POST", "/api/run"): run,
        ("POST", "/api/stop"): lambda b: app.stop(),
        ("POST", "/api/camera"): camera,
        ("POST", "/api/sim/reset"): lambda b: app.reset_scene(),
        ("POST", "/api/sim/step"): lambda b: app.advance(_number(b, "seconds", 0.5)),
        ("POST", "/api/sim/free_run"): lambda b: app.set_free_run(bool(b.get("on"))),
        ("POST", "/api/jog"): jog,
        ("POST", "/api/body"): move_body,
        ("POST", "/api/shuffle"): shuffle,
        ("GET", "/api/connectors"): lambda q: require_links().status(),
        ("POST", "/api/connectors/test"): test_link,
        ("POST", "/api/connectors"): connect,
    }


def _is_loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


def make_handler(
    app: App, links: Links | None = None, app_key: Callable[[], bytes] | None = None
) -> type[BaseHTTPRequestHandler]:
    """``app_key`` returns the key a request from another machine must send in ``X-Archscope-Key`` to change
    connections; requests from this machine need none. Without it, only this machine can change them."""
    table = routes(app, links)
    runs = app.runs.resolve()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            self._dispatch("GET", url.path, {k: v[-1] for k, v in parse_qs(url.query).items()})

        def do_POST(self) -> None:
            # A page on another site can make a browser send a plain form POST here, but not a JSON one.
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                self._send(415, {"error": "send JSON with Content-Type: application/json"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > MAX_BODY:
                self._send(413, Raw(b"request too large", "text/plain"))
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._send(400, {"error": "the request body is not JSON"})
                return
            self._dispatch("POST", urlsplit(self.path).path, body if isinstance(body, dict) else {})

        def _allowed(self, method: str, path: str) -> bool:
            if method != "POST" or path not in GUARDED:
                return True
            origin = urlsplit(self.headers.get("Origin", "")).netloc
            if origin and origin != self.headers.get("Host", ""):
                return False
            if _is_loopback(self.client_address[0]):
                return True
            sent = self.headers.get(KEY_HEADER, "").strip().encode()
            return app_key is not None and bool(sent) and hmac.compare_digest(sent, app_key())

        def _dispatch(self, method: str, path: str, params: dict[str, Any]) -> None:
            handler = table.get((method, path))
            try:
                if not self._allowed(method, path):
                    raise ForbiddenError(
                        f"changing connections from another machine needs this app's key in {KEY_HEADER}"
                    )
                if handler is not None:
                    self._send(200, handler(params))
                elif method == "GET":
                    self._send(200, self._file(path))
                else:
                    raise NotFoundError(path)
            except BadRequestError as exc:
                self._send(400, {"error": str(exc)})
            except ForbiddenError as exc:
                self._send(403, {"error": str(exc)})
            except NotFoundError as exc:
                self._send(404, {"error": f"not found: {exc}"})
            except ConflictError as exc:
                self._send(409, {"error": str(exc)})
            except (RemoteError, OSError) as exc:
                self._send(503, {"error": f"{type(exc).__name__}: {exc}"})
            except Exception as exc:
                traceback.print_exc()
                self._send(500, {"error": f"{type(exc).__name__}: {exc}"})

        def _file(self, path: str) -> Raw:
            if path.startswith("/runs/"):
                root, relative = runs, path[len("/runs/") :]
            else:
                root, relative = STATIC.resolve(), (path.lstrip("/") or "index.html")
            target = (root / relative).resolve()
            if root not in target.parents or not target.is_file():
                raise NotFoundError(path)
            return Raw(target.read_bytes(), mimetypes.guess_type(target.name)[0] or "application/octet-stream")

        def _send(self, code: int, payload: Any) -> None:
            if isinstance(payload, Raw):
                body, content_type = payload.body, payload.content_type
            else:
                body, content_type = json.dumps(payload, default=_json_default).encode(), "application/json"
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serve(
    app: App,
    host: str = "127.0.0.1",
    port: int = 8798,
    open_browser: bool = False,
    links: Links | None = None,
    app_key: Callable[[], bytes] | None = None,
) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(app, links, app_key))
    url = f"http://{'localhost' if host in ('0.0.0.0', '::') else host}:{server.server_address[1]}/"
    print(f"[archscope] {url}", flush=True)
    if open_browser:
        import webbrowser

        webbrowser.open(url)
    server.serve_forever()

"""HTTP for the web app: static files, a JSON API over ``App``, and episode images from the runs folder."""

from __future__ import annotations

import dataclasses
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
from archscope.web.episode import ConflictError

STATIC = Path(__file__).with_name("static")
MAX_BODY = 1 << 20


@dataclasses.dataclass(frozen=True)
class Raw:
    body: bytes
    content_type: str


class NotFoundError(Exception):
    pass


def _json_default(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def routes(app: App) -> dict[tuple[str, str], Callable[[dict[str, Any]], Any]]:
    """(method, path) -> handler(params). GET params come from the query string, POST params from the JSON body."""

    def activations(q: dict[str, Any]) -> Any:
        seq = int(q.get("seq", -1))
        if seq not in app.activations:
            raise NotFoundError(f"no activations for step {seq}")
        return app.activations[seq]

    def graph(q: dict[str, Any]) -> Any:
        if app.graph is None:
            raise NotFoundError("no model to show")
        return app.graph

    def run(b: dict[str, Any]) -> Any:
        prompt = str(b.get("prompt") or "").strip()
        if not prompt:
            raise ConflictError("type a task first")
        return app.run(prompt, int(np.clip(int(b.get("chunks", 20)), 1, 500)), reset=bool(b.get("reset", True)))

    def body_move(b: dict[str, Any]) -> Any:
        app.move_body(str(b["name"]), [float(v) for v in b["pos"]])
        return {}

    def camera(b: dict[str, Any]) -> Any:
        app.set_camera([float(v) for v in b["eye"]], [float(v) for v in b["target"]])
        return {}

    return {
        ("GET", "/api/config"): lambda q: app.config(),
        ("GET", "/api/state"): lambda q: app.episode.snapshot(),
        ("GET", "/api/graph"): graph,
        ("GET", "/api/activations"): activations,
        ("GET", "/api/robot"): lambda q: app.robot_state(),
        ("GET", "/api/bodies"): lambda q: app.bodies(),
        ("GET", "/api/view.jpg"): lambda q: Raw(app.view(), "image/jpeg"),
        ("POST", "/api/run"): run,
        ("POST", "/api/stop"): lambda b: app.stop(),
        ("POST", "/api/camera"): camera,
        ("POST", "/api/sim/reset"): lambda b: app.reset_scene(),
        ("POST", "/api/sim/step"): lambda b: app.advance(float(b.get("seconds", 0.5))),
        ("POST", "/api/sim/free_run"): lambda b: app.set_free_run(bool(b.get("on"))),
        ("POST", "/api/jog"): lambda b: app.jog(str(b.get("arm")), b.get("delta") or [0.0, 0.0, 0.0], b.get("grip")),
        ("POST", "/api/body"): body_move,
        ("POST", "/api/shuffle"): lambda b: app.shuffle(b.get("seed")),
    }


def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    table = routes(app)
    runs = app.runs.resolve()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            url = urlsplit(self.path)
            self._dispatch("GET", url.path, {k: v[-1] for k, v in parse_qs(url.query).items()})

        def do_POST(self) -> None:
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

        def _dispatch(self, method: str, path: str, params: dict[str, Any]) -> None:
            handler = table.get((method, path))
            try:
                if handler is not None:
                    self._send(200, handler(params))
                elif method == "GET":
                    self._send(200, self._file(path))
                else:
                    raise NotFoundError(path)
            except NotFoundError as exc:
                self._send(404, {"error": f"not found: {exc}"})
            except ConflictError as exc:
                self._send(409, {"error": str(exc)})
            except (KeyError, TypeError, ValueError) as exc:
                self._send(400, {"error": f"{type(exc).__name__}: {exc}"})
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


def serve(app: App, host: str = "127.0.0.1", port: int = 8798) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"[archscope] http://{host}:{server.server_address[1]}/", flush=True)
    server.serve_forever()

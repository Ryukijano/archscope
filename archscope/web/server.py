"""The web app: type a task, watch the policy drive the robot, and look inside the model while it does.

Everything shown comes from what the station, the robot adapter and the
policy report about themselves; nothing here names a model or a robot.
Without a station or policy it serves the architecture view alone.
"""

from __future__ import annotations

import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from archscope.robot.interfaces import check_compatible
from archscope.robot.loop import Driver, save_step
from archscope.rpc import load_object

PAGE = Path(__file__).with_name("page.html")
BUSY = ("starting", "running", "stopping")


class App:
    def __init__(self, station=None, policy=None, embodiment: str | None = None, graph: dict | None = None,
                 runs: Path = Path("runs"), stream_url: str | None = None) -> None:
        self.station, self.policy, self.runs, self.stream_url = station, policy, Path(runs), stream_url
        self.lock = threading.Lock()
        self.state = {"id": None, "prompt": "", "status": "idle", "steps": [], "error": None}
        self.stop = threading.Event()
        self.activations: dict[int, dict] = {}
        self.emb = None
        if station is not None:
            spec = embodiment or station.info.get("embodiment")
            if not spec:
                raise ValueError("the station names no embodiment; pass --embodiment module:Class")
            self.emb = load_object(spec)(station.info)
        self.policy_info = policy.info() if policy is not None else None
        self.graph = graph if graph is not None else (policy.graph() if policy is not None else None)
        self.problems = check_compatible(self.policy_info, self.emb, station.info["cameras"]) if station and policy else []

    # ---- what the page reads ----
    def config(self) -> dict:
        station = None
        if self.station is not None:
            info = {k: v for k, v in self.station.info.items() if k != "dof_names"}
            station = {**info, "robot": {**info.get("robot", {}), **self.emb.describe()}, "can_jog": self._can_jog()}
        return {"station": station, "policy": self.policy_info, "has_graph": self.graph is not None,
                "problems": self.problems, "stream_url": self.stream_url}

    def _can_jog(self) -> bool:
        from archscope.robot.interfaces import Embodiment

        return type(self.emb).jog is not Embodiment.jog

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.state))

    def _set(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)

    def require_idle(self) -> None:
        if self.snapshot()["status"] in BUSY:
            raise RuntimeError("the policy is driving right now; stop the episode to take control")

    # ---- episodes ----
    def start(self, prompt: str, chunks: int, reset: bool) -> dict:
        if self.policy is None or self.station is None:
            raise RuntimeError("no policy or station is connected")
        if self.problems:
            raise RuntimeError("; ".join(self.problems))
        with self.lock:
            if self.state["status"] in BUSY:
                raise RuntimeError("an episode is already running; stop it first")
            episode = time.strftime("%Y%m%d-%H%M%S")
            self.state = {"id": episode, "prompt": prompt, "status": "starting", "steps": [], "error": None, "chunks": chunks}
            self.stop.clear()
        threading.Thread(target=self._run, args=(episode, prompt, chunks, reset), daemon=True).start()
        return self.snapshot()

    def _run(self, episode: str, prompt: str, chunks: int, reset: bool) -> None:
        self.activations.clear()
        try:
            self.station.call("free_run", on=False)
            if reset:
                self.station.call("reset", full=True)
            self.policy.reset()
            driver = Driver(self.station, self.policy, self.emb, prompt)
            self._set(status="running")
            for _ in range(chunks):
                if self.stop.is_set():
                    break
                obs, out = driver.step()
                step = save_step(self.runs / episode, obs, out)
                step["frames"] = {k: f"/runs/{episode}/{v}" for k, v in step["frames"].items()}
                if out.get("activations"):
                    self.activations[obs["seq"]] = out["activations"]
                    step["has_activations"] = True
                with self.lock:
                    self.state["steps"].append(step)
                if out["turn"] == "done":
                    break
            self._set(status="stopped" if self.stop.is_set() else "done")
        except Exception as exc:  # noqa: BLE001 - shown on the page
            traceback.print_exc()
            self._set(status="error", error=f"{type(exc).__name__}: {exc}")

    # ---- manual control ----
    def robot(self) -> dict:
        reply = self.station.call("joints")
        joints = np.asarray(reply["joints"], np.float64)
        return {"arms": self.emb.arms(joints), "joints": joints.round(4).tolist(), "sim_time": reply["sim_time"],
                "free_run": reply.get("free_run", False)}

    def jog(self, arm: str, delta, grip) -> dict:
        self.require_idle()
        joints = np.asarray(self.station.call("joints")["joints"], np.float64)
        knots = self.emb.jog(joints, arm, np.clip(np.asarray(delta or [0, 0, 0], float), -0.1, 0.1), grip)
        if knots is None:
            raise RuntimeError("this robot adapter does not support jogging")
        self.station.call("play", knots=np.asarray(knots).tolist())
        return self.robot()

    def shuffle(self, seed) -> dict:
        """Scatter the loose objects over the area they already occupy, at least 10 cm apart, then let them settle."""
        self.require_idle()
        rng = np.random.default_rng(seed)
        bodies = self.station.call("bodies")["bodies"]
        if not bodies:
            return {"bodies": []}
        xy = np.array([b["pos"][:2] for b in bodies])
        lo, hi = xy.min(0) - 0.03, xy.max(0) + 0.03
        placed: list[np.ndarray] = []
        for b in bodies:
            for _ in range(200):
                p = rng.uniform(lo, hi)
                if all(np.linalg.norm(p - q) > 0.10 for q in placed):
                    break
            placed.append(p)
            self.station.call("set_body", name=b["name"], pos=[float(p[0]), float(p[1]), b["pos"][2] + 0.01])
        self.station.call("step", seconds=0.5)
        return self.station.call("bodies")


APP: App | None = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args) -> None:
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _need_station(self) -> None:
        if APP.station is None:
            raise RuntimeError("no station is connected")

    def do_GET(self) -> None:  # noqa: N802
        path, _, query = self.path.partition("?")
        try:
            if path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/favicon.ico":
                self._send(204, b"", "image/x-icon")
            elif path == "/api/config":
                self._json(200, APP.config())
            elif path == "/api/state":
                self._json(200, APP.snapshot())
            elif path == "/api/graph":
                self._json(200 if APP.graph else 404, APP.graph or {"error": "no model to show"})
            elif path == "/api/activations":
                seq = int(dict(p.split("=", 1) for p in query.split("&") if "=" in p).get("seq", -1))
                self._json(200 if seq in APP.activations else 404, APP.activations.get(seq, {"error": "no activations for that step"}))
            elif path == "/api/robot":
                self._need_station()
                self._json(200, APP.robot())
            elif path == "/api/bodies":
                self._need_station()
                self._json(200, APP.station.call("bodies"))
            elif path == "/api/view.jpg":
                self._need_station()
                self._send(200, APP.station.call("view", quality=80)["jpeg"], "image/jpeg")
            elif path.startswith("/runs/"):
                root = APP.runs.resolve()
                target = (root / path[len("/runs/"):]).resolve()
                if root not in target.parents or not target.is_file():
                    self._json(404, {"error": "not found"})
                    return
                self._send(200, target.read_bytes(), "image/jpeg")
            else:
                self._json(404, {"error": "not found"})
        except RuntimeError as exc:
            self._json(409, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - a station that is down shows on the page
            self._json(503, {"error": f"{type(exc).__name__}: {exc}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
            if path == "/api/run":
                prompt = str(payload.get("prompt") or "").strip()
                if not prompt:
                    raise RuntimeError("type a task first")
                chunks = int(np.clip(int(payload.get("chunks", 20)), 1, 500))
                self._json(200, APP.start(prompt, chunks, reset=bool(payload.get("reset", True))))
            elif path == "/api/stop":
                APP.stop.set()
                if APP.snapshot()["status"] == "running":
                    APP._set(status="stopping")
                self._json(200, APP.snapshot())
            elif path == "/api/camera":
                self._need_station()
                APP.station.call("set_view", eye=[float(v) for v in payload["eye"]], target=[float(v) for v in payload["target"]])
                self._json(200, {})
            elif path == "/api/sim":
                self._need_station()
                action = payload.get("action")
                if action == "free_run":
                    if payload.get("on"):
                        APP.require_idle()
                    self._json(200, APP.station.call("free_run", on=bool(payload.get("on"))))
                    return
                APP.require_idle()
                if action == "reset":
                    APP.station.call("free_run", on=False)
                    APP.station.call("reset", full=True)
                elif action == "step":
                    APP.station.call("step", seconds=float(np.clip(float(payload.get("seconds", 0.5)), 0.03, 5.0)))
                else:
                    raise RuntimeError(f"unknown sim action {action!r}")
                self._json(200, APP.robot())
            elif path == "/api/jog":
                self._need_station()
                self._json(200, APP.jog(str(payload.get("arm")), payload.get("delta"), payload.get("grip")))
            elif path == "/api/body":
                self._need_station()
                APP.require_idle()
                self._json(200, APP.station.call("set_body", name=str(payload["name"]), pos=[float(v) for v in payload["pos"]]))
            elif path == "/api/shuffle":
                self._need_station()
                self._json(200, APP.shuffle(payload.get("seed")))
            else:
                self._json(404, {"error": "not found"})
        except RuntimeError as exc:
            self._json(409, {"error": str(exc)})
        except Exception as exc:  # noqa: BLE001 - station or policy down: tell the page
            traceback.print_exc()
            self._json(503, {"error": f"{type(exc).__name__}: {exc}"})


def serve(app: App, host: str = "127.0.0.1", port: int = 8798) -> None:
    global APP
    APP = app
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"[archscope] http://{host}:{port}/", flush=True)
    server.serve_forever()

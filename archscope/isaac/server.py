"""A lock-step Isaac Sim station: the generic half. A scene module supplies the robot and the world.

Physics advances only inside ``play`` and ``step`` (or while free-run is on),
so a slow policy pauses the world instead of letting it drift. Between joint
knots the target is linearly interpolated every physics step.

    ISAAC_PYTHON -m archscope.isaac.server --scene path/to/scene.py:build_scene --port 8796 \\
        [--stream 49100:47998 --public-ip <lan ip>] [scene args...]

``build_scene(args: list[str])`` runs after Kit starts and returns an object with:
``world`` (isaacsim World), ``robot`` (``initialize()``, ``set_joints(q, teleport=False)``,
``joint_state()``, ``frames()``, ``dof_names``), ``control_dt``, ``physics_dt``,
``home()`` (joint vector), ``free_bodies`` (prim names of loose objects),
``info()`` (robot, cameras, scene, embodiment, view), ``view_camera`` (prim path)
and ``set_view(eye, target)``. ``debug()`` is optional.
"""

from __future__ import annotations

import argparse
import io
import sys
import time
from multiprocessing.connection import Listener

import numpy as np


def _log(msg: str) -> None:
    print(f"[archscope isaac] {msg}", flush=True)


class StationServer:
    def __init__(self, scene, streaming: bool = False) -> None:
        from isaacsim.sensors.camera import Camera

        self.scene, self.world, self.robot, self.streaming = scene, scene.world, scene.robot, streaming
        self.substeps = round(scene.control_dt / scene.physics_dt)
        self.target = None
        self.steps = 0
        self.free_run = False
        self.view_camera = Camera(prim_path=scene.view_camera, resolution=(960, 540))
        self.view_camera.initialize()
        self._bind_free_bodies()

    def _bind_free_bodies(self) -> None:
        """Handles on the loose objects; an importer may make each one an articulation or a plain rigid body."""
        import omni.usd
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from pxr import Usd, UsdPhysics

        names = set(self.scene.free_bodies)
        self.bodies_ = {}
        for prim in omni.usd.get_context().get_stage().Traverse():
            name = prim.GetName()
            if name not in names or name in self.bodies_:
                continue
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                handle = SingleArticulation(prim_path=str(prim.GetPath()), name=f"body_{name}")
            else:
                body = next((q for q in Usd.PrimRange(prim) if q.HasAPI(UsdPhysics.RigidBodyAPI)), None)
                if body is None:
                    _log(f"object {name} has no rigid body; not controllable")
                    continue
                handle = SingleRigidPrim(prim_path=str(body.GetPath()), name=f"body_{name}")
            handle.initialize()
            self.bodies_[name] = handle

    def sim_time(self) -> float:
        return self.steps * self.scene.physics_dt

    def hold(self, control_steps: int) -> None:
        for _ in range(control_steps):
            for i in range(1, self.substeps + 1):
                self.robot.set_joints(self.target)
                self.world.step(render=i == self.substeps)
                self.steps += 1

    def idle_tick(self) -> None:
        if self.free_run and self.target is not None:
            self.hold(1)
        else:
            self.world.render()  # renders with simulation paused: the stream stays live, the world stays still

    def bodies(self) -> list[dict]:
        out = []
        for name, handle in sorted(self.bodies_.items()):
            pos, quat = handle.get_world_pose()
            out.append({"name": name, "pos": np.asarray(pos).round(4).tolist(), "quat_wxyz": np.asarray(quat).round(4).tolist()})
        return out

    def set_body(self, name: str, pos, quat=None) -> dict:
        handle = self.bodies_.get(name)
        if handle is None:
            raise KeyError(f"no object named {name!r}; objects: {sorted(self.bodies_)}")
        if quat is None:
            quat = handle.get_world_pose()[1]
        handle.set_world_pose(position=np.asarray(pos, np.float32), orientation=np.asarray(quat, np.float32))
        handle.set_linear_velocity(np.zeros(3, np.float32))
        handle.set_angular_velocity(np.zeros(3, np.float32))
        self.world.render()
        return {"bodies": self.bodies()}

    def reset(self, full: bool = False) -> dict:
        if full:
            self.world.reset()
            self.robot.initialize()  # drive gains must be re-applied on the rebuilt physics view
            self._bind_free_bodies()
            self.steps = 0
        home = np.asarray(self.scene.home(), np.float64)
        self.robot.set_joints(home, teleport=True)
        self.target = home
        # settle: up to 3 s of physics, until every joint has stayed within 0.002 rad of home for 0.1 s
        calm, every = 0, max(1, round(0.02 / self.scene.physics_dt))
        for i in range(round(3.0 / self.scene.physics_dt)):
            self.robot.set_joints(home)
            self.world.step(render=False)
            if i % every == every - 1:
                calm = calm + 1 if np.abs(self.robot.joint_state() - home).max() < 0.002 else 0
                if calm >= 5:
                    break
        self.world.render()
        return {"joints": self.robot.joint_state().tolist(), "sim_time": self.sim_time()}

    def observe(self) -> dict:
        from archscope.rpc import pack

        self.world.render()  # fresh camera buffers, physics untouched
        return {"joints": self.robot.joint_state().tolist(), "frames": {k: pack(v) for k, v in self.robot.frames().items()},
                "sim_time": self.sim_time()}

    def play(self, knots) -> dict:
        start = time.perf_counter()
        for knot in knots:
            knot = np.asarray(knot, np.float64)
            previous = self.target
            for i in range(1, self.substeps + 1):
                self.robot.set_joints(previous + (knot - previous) * (i / self.substeps))
                self.world.step(render=self.streaming and i == self.substeps)
                self.steps += 1
            self.target = knot
        return {"joints": self.robot.joint_state().tolist(), "sim_time": self.sim_time(), "wall_ms": (time.perf_counter() - start) * 1e3}

    def view(self, quality: int = 80) -> dict:
        from PIL import Image

        self.world.render()
        rgba = self.view_camera.get_rgba()
        if rgba is None or rgba.size == 0:
            raise RuntimeError("view camera returned no frame")
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgba[..., :3]).astype(np.uint8)).save(buf, format="JPEG", quality=quality)
        return {"jpeg": buf.getvalue(), "sim_time": self.sim_time()}

    def handle(self, msg: dict) -> dict:
        op = msg.get("op")
        if op == "info":
            return {**self.scene.info(), "dof_names": list(self.robot.dof_names), "control_dt": self.scene.control_dt,
                    "physics_dt": self.scene.physics_dt}
        if op == "observe":
            return self.observe()
        if op == "play":
            return self.play(msg["knots"])
        if op == "reset":
            return self.reset(full=bool(msg.get("full", False)))
        if op == "joints":
            return {"joints": self.robot.joint_state().tolist(), "sim_time": self.sim_time(), "free_run": self.free_run}
        if op == "step":
            self.hold(max(1, round(float(msg.get("seconds", 0.5)) / self.scene.control_dt)))
            return {"joints": self.robot.joint_state().tolist(), "sim_time": self.sim_time()}
        if op == "free_run":
            self.free_run = bool(msg["on"])
            return {"free_run": self.free_run}
        if op == "bodies":
            return {"bodies": self.bodies()}
        if op == "set_body":
            return self.set_body(msg["name"], msg["pos"], msg.get("quat_wxyz"))
        if op == "view":
            return self.view(int(msg.get("quality", 80)))
        if op == "set_view":
            self.scene.set_view(msg["eye"], msg["target"])
            return {}
        if op == "debug" and hasattr(self.scene, "debug"):
            return self.scene.debug()
        raise ValueError(f"unknown op {op!r}")


def serve(server: StationServer, port: int) -> None:
    """Kit must run on this thread, so clients are answered one at a time; while waiting, the stream keeps rendering."""
    from archscope.rpc import authkey

    idle = server.idle_tick if server.streaming else None
    with Listener(("127.0.0.1", port), authkey=authkey()) as listener:
        listener._listener._socket.settimeout(0.05)
        _log(f"STATION READY on 127.0.0.1:{port}")
        while True:
            try:
                conn = listener.accept()
            except (TimeoutError, OSError):
                if idle is not None:
                    idle()
                continue
            except Exception as exc:  # noqa: BLE001 - wrong key: refuse and keep serving
                _log(f"rejected a connection: {type(exc).__name__}")
                continue
            with conn:
                while True:
                    while idle is not None and not conn.poll(0.02):
                        idle()
                    try:
                        msg = conn.recv()
                    except (EOFError, OSError):
                        break
                    try:
                        conn.send({"ok": True, **server.handle(msg)})
                    except Exception as exc:  # noqa: BLE001 - reported to the client
                        conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve an Isaac Sim scene to the archscope app.")
    parser.add_argument("--scene", required=True, help="module:build_scene or path/to/scene.py:build_scene")
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--stream", metavar="SIGNAL:MEDIA", help="also start Kit's WebRTC livestream on these ports")
    parser.add_argument("--public-ip", help="address browsers use to reach the livestream")
    args, rest = parser.parse_known_args()
    from isaacsim import SimulationApp

    if args.stream:
        signal, media = args.stream.split(":")
        sys.argv += [f"--/exts/omni.kit.livestream.app/primaryStream/signalPort={signal}",
                     f"--/exts/omni.kit.livestream.app/primaryStream/streamPort={media}"]
        if args.public_ip:
            sys.argv.append(f"--/exts/omni.kit.livestream.app/primaryStream/publicIp={args.public_ip}")
        from pathlib import Path

        experience = str(Path(__import__("isaacsim").__file__).parent / "apps" / "isaacsim.exp.full.streaming.kit")
        app = SimulationApp({"headless": True, "width": 1280, "height": 720}, experience=experience)
    else:
        app = SimulationApp({"headless": True})
    try:
        from archscope.rpc import load_object

        scene = load_object(args.scene)(rest)
        server = StationServer(scene, streaming=bool(args.stream))
        server.reset()
        serve(server, args.port)
    except BaseException:
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()

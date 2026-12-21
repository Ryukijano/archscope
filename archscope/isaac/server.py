"""An Isaac Sim ``Station``: the generic half. A scene module supplies the world and the robot.

Physics advances only in ``play`` and ``step`` (or while free-run is on). Between
joint knots the target is interpolated linearly at every physics step.

    ISAAC_PYTHON -m archscope.isaac.server --scene path/to/scene.py:build_scene --port 8796 \\
        [--host ADDRESS] [--key REF] [--stream SIGNAL:MEDIA --public-ip ADDRESS] [scene arguments...]

``build_scene(args)`` is called after Kit starts. It returns an object with
``world`` (an isaacsim ``World``), ``robot`` (``initialize()``, ``set_joints(q, teleport=False)``,
``joint_state()``, ``frames()``, and optionally ``cameras``, a dict of camera key to isaacsim ``Camera``, which turns on
depth and camera geometry), ``control_dt``, ``physics_dt``, ``home()``, ``free_bodies``
(prim names of the loose objects), ``info()`` (a ``StationInfo``), ``view_camera`` (a prim path)
and ``set_view(eye, target)``.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import sys
from typing import Any

import numpy as np

from archscope.isaac.cameras import DepthReader, geometry
from archscope.robot.interfaces import STATION_METHODS, Station
from archscope.robot.types import Body, CameraGeometry, Observation, RobotState, StationInfo

SETTLE_TOLERANCE_RAD = 0.002
SETTLE_LIMIT_S = 3.0
VIEW_RESOLUTION = (960, 540)


def _log(message: str) -> None:
    print(f"[archscope isaac] {message}", flush=True)


DEPTH_WARMUP_RENDERS = 20


class IsaacStation(Station):
    def __init__(self, scene: Any, streaming: bool) -> None:
        from isaacsim.sensors.camera import Camera

        self.scene, self.world, self.robot, self.streaming = scene, scene.world, scene.robot, streaming
        self.substeps = round(scene.control_dt / scene.physics_dt)
        self.target = np.asarray(scene.home(), np.float64)
        self.physics_steps = 0
        self.free_run = False
        self.view_camera = Camera(prim_path=scene.view_camera, resolution=VIEW_RESOLUTION)
        self.view_camera.initialize()
        self.cameras: dict[str, Any] = dict(getattr(scene.robot, "cameras", {}) or {})
        self.depth_reader = DepthReader()
        self._bind_bodies()

    def _bind_bodies(self) -> None:
        """Handles on the loose objects; an importer may make each one an articulation or a plain rigid body."""
        import omni.usd
        from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
        from pxr import Usd, UsdPhysics

        wanted = set(self.scene.free_bodies)
        self.handles: dict[str, Any] = {}
        for prim in omni.usd.get_context().get_stage().Traverse():
            name = prim.GetName()
            if name not in wanted or name in self.handles:
                continue
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                handle = SingleArticulation(prim_path=str(prim.GetPath()), name=f"body_{name}")
            else:
                body = next((q for q in Usd.PrimRange(prim) if q.HasAPI(UsdPhysics.RigidBodyAPI)), None)
                if body is None:
                    _log(f"object {name} has no rigid body and cannot be moved")
                    continue
                handle = SingleRigidPrim(prim_path=str(body.GetPath()), name=f"body_{name}")
            handle.initialize()
            self.handles[name] = handle

    def _physics_step(self, target: np.ndarray, render: bool) -> None:
        self.robot.set_joints(target)
        self.world.step(render=render)
        self.physics_steps += 1

    def _hold(self, control_steps: int) -> None:
        for _ in range(control_steps):
            for i in range(1, self.substeps + 1):
                self._physics_step(self.target, render=i == self.substeps)

    def idle(self) -> None:
        """Between requests: free-run if asked to; when streaming, render with simulation paused."""
        if self.free_run:
            self._hold(1)
        elif self.streaming:
            self.world.render()

    def info(self) -> StationInfo:
        """The scene's description, with every camera this station can read depth from marked ``depth=True``."""
        info = self.scene.info()
        cameras = tuple(dataclasses.replace(c, depth=c.key in self.cameras) for c in info.cameras)
        return dataclasses.replace(info, cameras=cameras)

    def state(self) -> RobotState:
        return RobotState(
            joints=self.robot.joint_state(), sim_time=self.physics_steps * self.scene.physics_dt, free_run=self.free_run
        )

    def reset(self, full: bool = False) -> RobotState:
        if full:
            self.world.reset()
            self.robot.initialize()  # drive gains are lost when the physics view is rebuilt
            self._bind_bodies()
            self.physics_steps = 0
        home = np.asarray(self.scene.home(), np.float64)
        self.robot.set_joints(home, teleport=True)
        self.target = home
        self._settle(home)
        self.world.render()
        return self.state()

    def _settle(self, home: np.ndarray) -> None:
        """Hold home until every joint stays within tolerance for 0.1 s. Not counted as sim time."""
        check_every = max(1, round(0.02 / self.scene.physics_dt))
        calm = 0
        for i in range(round(SETTLE_LIMIT_S / self.scene.physics_dt)):
            self.robot.set_joints(home)
            self.world.step(render=False)
            if i % check_every == check_every - 1:
                calm = calm + 1 if np.abs(self.robot.joint_state() - home).max() < SETTLE_TOLERANCE_RAD else 0
                if calm >= 5:
                    return

    def observe(self, depth: tuple[str, ...] = ()) -> Observation:
        unknown = set(depth) - set(self.cameras)
        if unknown:
            raise ValueError(f"no depth camera {sorted(unknown)}; depth cameras: {sorted(self.cameras)}")
        fresh = [k for k in depth if self.depth_reader.needs_render(self.cameras[k])]
        self.world.render()  # fresh camera buffers; physics untouched
        for _ in range(DEPTH_WARMUP_RENDERS):  # a newly attached depth annotator fills a few renders later
            if all(self.depth_reader.ready(self.cameras[k]) for k in fresh):
                break
            self.world.render()
        state = self.state()
        return Observation(
            joints=state.joints,
            sim_time=state.sim_time,
            frames=self.robot.frames(),
            depth={k: self.depth_reader.read(self.cameras[k], k) for k in depth},
            geometry={k: geometry(cam) for k, cam in self.cameras.items()},
        )

    def play(self, knots: np.ndarray) -> RobotState:
        for knot in np.asarray(knots, np.float64):
            start = self.target
            for i in range(1, self.substeps + 1):
                self._physics_step(
                    start + (knot - start) * (i / self.substeps), render=self.streaming and i == self.substeps
                )
            self.target = knot
        return self.state()

    def step(self, seconds: float) -> RobotState:
        self._hold(max(1, round(seconds / self.scene.control_dt)))
        return self.state()

    def set_free_run(self, on: bool) -> None:
        self.free_run = on

    def bodies(self) -> list[Body]:
        out = []
        for name, handle in sorted(self.handles.items()):
            pos, quat = handle.get_world_pose()
            out.append(
                Body(name=name, pos=tuple(np.round(pos, 4).tolist()), quat_wxyz=tuple(np.round(quat, 4).tolist()))
            )
        return out

    def set_body(self, name: str, pos: list[float]) -> None:
        handle = self.handles.get(name)
        if handle is None:
            raise KeyError(f"no object named {name!r}; objects: {sorted(self.handles)}")
        handle.set_world_pose(position=np.asarray(pos, np.float32), orientation=handle.get_world_pose()[1])
        handle.set_linear_velocity(np.zeros(3, np.float32))
        handle.set_angular_velocity(np.zeros(3, np.float32))
        self.world.render()

    def view(self, quality: int = 80) -> bytes:
        from PIL import Image

        self.world.render()
        rgba = self.view_camera.get_rgba()
        if rgba is None or rgba.size == 0:
            raise RuntimeError("the view camera returned no frame")
        buffer = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(rgba[..., :3]).astype(np.uint8)).save(
            buffer, format="JPEG", quality=quality
        )
        return buffer.getvalue()

    def set_view(self, eye: list[float], target: list[float]) -> None:
        self.scene.set_view(eye, target)

    def view_geometry(self) -> CameraGeometry:
        return geometry(self.view_camera)


def _start_kit(stream: str | None, public_ip: str | None) -> Any:
    from isaacsim import SimulationApp

    if not stream:
        return SimulationApp({"headless": True})
    signal, media = stream.split(":")
    sys.argv += [
        f"--/exts/omni.kit.livestream.app/primaryStream/signalPort={signal}",
        f"--/exts/omni.kit.livestream.app/primaryStream/streamPort={media}",
    ]
    if public_ip:
        sys.argv.append(f"--/exts/omni.kit.livestream.app/primaryStream/publicIp={public_ip}")
    from pathlib import Path

    import isaacsim

    experience = Path(str(isaacsim.__file__)).parent / "apps" / "isaacsim.exp.full.streaming.kit"
    return SimulationApp({"headless": True, "width": 1280, "height": 720}, experience=str(experience))


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve an Isaac Sim scene to the archscope app.")
    parser.add_argument("--scene", required=True, help="module:build_scene or path/to/scene.py:build_scene")
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 for every interface")
    parser.add_argument("--key", default="default", help="default, env:NAME, file:PATH or saved:NAME")
    parser.add_argument("--stream", metavar="SIGNAL:MEDIA", help="also start Kit's WebRTC livestream on these ports")
    parser.add_argument("--public-ip", help="the address browsers use to reach the livestream")
    args, scene_args = parser.parse_known_args()
    from archscope.connectors import ConnectorError, KeyRef, fingerprint

    try:
        secret = KeyRef.parse(args.key).resolve()
    except ConnectorError as exc:
        parser.error(str(exc))
    kit = _start_kit(args.stream, args.public_ip)
    try:
        from archscope.rpc import load_object, serve_polled

        station = IsaacStation(load_object(args.scene)(scene_args), streaming=bool(args.stream))
        station.reset()
        _log(f"station ready; key {args.key} ({fingerprint(secret)})")
        serve_polled(station, STATION_METHODS, args.port, station.idle, _log, host=args.host, secret=secret)
    finally:
        kit.close()


if __name__ == "__main__":
    main()

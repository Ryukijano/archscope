"""Stations reached indirectly: one in another process, and one confined to a single thread of this process."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import numpy as np

from archscope.robot.interfaces import Station
from archscope.robot.types import Body, CameraGeometry, Observation, RobotState, StationInfo, from_wire
from archscope.rpc import Address, Proxy


class RemoteStation(Station):
    def __init__(self, address: Address, secret: bytes | None = None) -> None:
        self.proxy = Proxy(address, "station", secret)

    def info(self) -> StationInfo:
        return from_wire(StationInfo, self.proxy.call("info"))

    def reset(self, full: bool = False) -> RobotState:
        return from_wire(RobotState, self.proxy.call("reset", full=full))

    def observe(self, depth: tuple[str, ...] = ()) -> Observation:
        return from_wire(Observation, self.proxy.call("observe", depth=list(depth)))

    def play(self, knots: np.ndarray) -> RobotState:
        return from_wire(RobotState, self.proxy.call("play", knots=np.asarray(knots, np.float64)))

    def state(self) -> RobotState:
        return from_wire(RobotState, self.proxy.call("state"))

    def step(self, seconds: float) -> RobotState:
        return from_wire(RobotState, self.proxy.call("step", seconds=seconds))

    def set_free_run(self, on: bool) -> None:
        self.proxy.call("set_free_run", on=on)

    def bodies(self) -> list[Body]:
        return [from_wire(Body, b) for b in self.proxy.call("bodies")]

    def set_body(self, name: str, pos: list[float]) -> None:
        self.proxy.call("set_body", name=name, pos=pos)

    def view(self, quality: int = 80) -> bytes:
        return self.proxy.call("view", quality=quality)

    def set_view(self, eye: list[float], target: list[float]) -> None:
        self.proxy.call("set_view", eye=eye, target=target)

    def view_geometry(self) -> CameraGeometry | None:
        return from_wire(CameraGeometry, self.proxy.call("view_geometry"))


class OneThreadStation(Station):
    """An in-process station whose every call runs on one thread, the one that built it.

    Simulators that render with OpenGL or EGL, MuJoCo among them, must be used on the thread that created their
    context; the web app calls the station from whichever thread answers the request.
    """

    def __init__(self, build: Callable[[], Station]) -> None:
        self._calls: queue.Queue[tuple[Callable[[], Any], Future[Any]]] = queue.Queue()
        built: Future[Station] = Future()
        threading.Thread(target=self._run, args=(build, built), name="station", daemon=True).start()
        self._station = built.result()

    def _run(self, build: Callable[[], Station], built: Future[Station]) -> None:
        try:
            built.set_result(build())
        except BaseException as exc:
            built.set_exception(exc)
            return
        while True:
            call, result = self._calls.get()
            try:
                result.set_result(call())
            except BaseException as exc:
                result.set_exception(exc)

    def _on_thread(self, call: Callable[[], Any]) -> Any:
        result: Future[Any] = Future()
        self._calls.put((call, result))
        return result.result()

    def info(self) -> StationInfo:
        return self._on_thread(lambda: self._station.info())

    def reset(self, full: bool = False) -> RobotState:
        return self._on_thread(lambda: self._station.reset(full))

    def observe(self, depth: tuple[str, ...] = ()) -> Observation:
        return self._on_thread(lambda: self._station.observe(depth))

    def play(self, knots: np.ndarray) -> RobotState:
        return self._on_thread(lambda: self._station.play(knots))

    def state(self) -> RobotState:
        return self._on_thread(lambda: self._station.state())

    def step(self, seconds: float) -> RobotState:
        return self._on_thread(lambda: self._station.step(seconds))

    def set_free_run(self, on: bool) -> None:
        self._on_thread(lambda: self._station.set_free_run(on))

    def bodies(self) -> list[Body]:
        return self._on_thread(lambda: self._station.bodies())

    def set_body(self, name: str, pos: list[float]) -> None:
        self._on_thread(lambda: self._station.set_body(name, pos))

    def view(self, quality: int = 80) -> bytes:
        return self._on_thread(lambda: self._station.view(quality))

    def set_view(self, eye: list[float], target: list[float]) -> None:
        self._on_thread(lambda: self._station.set_view(eye, target))

    def view_geometry(self) -> CameraGeometry | None:
        return self._on_thread(lambda: self._station.view_geometry())

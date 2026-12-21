"""A station in another process, behind the same ``Station`` interface as an in-process one."""

from __future__ import annotations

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

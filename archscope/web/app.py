"""What the web app can do, independent of HTTP: describe the setup, run episodes, and let a person take control."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from archscope.robot.interfaces import Embodiment, PolicyService, Station, check_compatible
from archscope.robot.loop import Driver, save
from archscope.robot.types import PolicySpec
from archscope.web.episode import Episode
from archscope.web.errors import BadRequestError, ConflictError

SIM_STEP_LIMITS = (0.03, 5.0)
JOG_LIMIT_M = 0.1
JOG_CORRECTIONS = 3  # extra moves when the gripper stops short of the target
JOG_TOLERANCE_M = 0.003
SHUFFLE_SPACING_M = 0.10


@dataclasses.dataclass
class ConnectedRobot:
    """A station with its robot adapter."""

    station: Station
    embodiment: Embodiment


@dataclasses.dataclass
class ConnectedPolicy:
    """A policy (an in-process ``PolicyHost`` or a ``RemotePolicy``) with its spec."""

    policy: PolicyService
    spec: PolicySpec


class App:
    def __init__(
        self,
        robot: ConnectedRobot | None = None,
        policy: ConnectedPolicy | None = None,
        graph: dict[str, Any] | None = None,
        runs: Path = Path("runs"),
        stream_url: str | None = None,
    ) -> None:
        self.robot, self.policy, self.graph, self.runs, self.stream_url = robot, policy, graph, Path(runs), stream_url
        self.episode = Episode()
        self.activations: dict[int, dict[str, Any]] = {}
        self.problems = self._check()

    def _check(self) -> list[str]:
        if self.robot is None or self.policy is None:
            return []
        return check_compatible(self.policy.spec, self.robot.embodiment, self.robot.embodiment.info)

    def replace(self, **parts: Any) -> None:
        """Swap any of ``robot``, ``policy``, ``graph`` and ``stream_url`` while no episode runs."""
        if self.episode.active:
            raise ConflictError("an episode is running; stop it before changing connections")
        unknown = set(parts) - {"robot", "policy", "graph", "stream_url"}
        if unknown:
            raise TypeError(f"unknown parts {sorted(unknown)}")
        for name, new in parts.items():
            old = getattr(self, name)
            proxy = getattr(getattr(old, "station", None) or getattr(old, "policy", None), "proxy", None)
            if old is not new and proxy is not None:
                proxy.close()
            setattr(self, name, new)
        self.activations.clear()
        self.problems = self._check()

    def config(self) -> dict[str, Any]:
        robot = None
        if self.robot is not None:
            emb = self.robot.embodiment
            info = dataclasses.asdict(self.robot.embodiment.info)
            info.pop("embodiment")  # a module path on the machine running the app; the page has no use for it
            robot = {
                **info,
                "arms": list(emb.arms),
                "state_meaning": emb.state_meaning,
                "can_jog": emb.can_jog,
            }
        return {
            "station": robot,
            "policy": dataclasses.asdict(self.policy.spec) if self.policy else None,
            "has_graph": self.graph is not None,
            "problems": self.problems,
            "stream_url": self.stream_url,
        }

    def run(self, prompt: str, chunks: int, reset: bool) -> dict[str, Any]:
        robot, connected = self._require_parts()
        if self.problems:
            raise ConflictError("; ".join(self.problems))

        def body(episode_id: str, should_stop: Callable[[], bool], publish: Callable[[dict[str, Any]], None]) -> None:
            self.activations.clear()
            robot.station.set_free_run(False)
            if reset:
                robot.station.reset(full=True)
            connected.policy.reset()
            driver = Driver(robot.station, connected.policy, robot.embodiment, prompt)
            for _ in range(chunks):
                if should_stop():
                    return
                step = driver.step()
                if step.turn.activations is not None:
                    self.activations[step.seq] = step.turn.activations
                publish(save(self.runs / episode_id, step, f"/runs/{episode_id}"))
                if step.turn.kind == "done" or step.ended:
                    return

        return self.episode.start(prompt, body)

    def stop(self) -> dict[str, Any]:
        return self.episode.stop()

    def robot_state(self) -> dict[str, Any]:
        robot = self._require_robot()
        state = robot.station.state()
        return {
            "arms": robot.embodiment.poses(state.joints),
            "joints": state.joints.round(4).tolist(),
            "sim_time": state.sim_time,
            "free_run": state.free_run,
            "success": state.success,
            "ended": state.ended,
        }

    def jog(self, arm: str, delta: list[float], grip: float | None) -> dict[str, Any]:
        robot = self._require_controllable()
        if not robot.embodiment.can_jog:
            raise ConflictError("this robot adapter does not support jogging")
        if arm not in robot.embodiment.arms:
            raise BadRequestError(f"unknown arm {arm!r}; arms: {list(robot.embodiment.arms)}")
        if grip is not None and not 0.0 <= grip <= 1.0:
            raise BadRequestError("grip must be between 0 (closed) and 1 (open)")
        emb, station = robot.embodiment, robot.station
        state = station.state()
        move = np.clip(np.asarray(delta, np.float64), -JOG_LIMIT_M, JOG_LIMIT_M)
        start = emb.poses(state.joints).get(arm)
        state = station.play(emb.jog(state.joints, arm, move, grip))
        # Closed loop: a controller that lags its commands falls short, so send what is left, a few times.
        for _ in range(JOG_CORRECTIONS):
            now = emb.poses(state.joints).get(arm)
            if start is None or now is None or state.ended:
                break
            left = np.asarray(start.pos) + move - np.asarray(now.pos)
            if np.abs(left).max() < JOG_TOLERANCE_M:
                break
            state = station.play(emb.jog(state.joints, arm, left, None))
        return self.robot_state()

    def set_free_run(self, on: bool) -> dict[str, Any]:
        robot = self._require_controllable() if on else self._require_robot()
        if on and not robot.embodiment.info.can_free_run:
            raise ConflictError("this simulator advances only when given actions; use step instead")
        robot.station.set_free_run(on)
        return self.robot_state()

    def reset_scene(self) -> dict[str, Any]:
        station = self._require_idle_robot().station
        station.set_free_run(False)
        station.reset(full=True)
        return self.robot_state()

    def advance(self, seconds: float) -> dict[str, Any]:
        robot = self._require_controllable()
        if not robot.embodiment.info.can_hold:
            raise ConflictError("this station cannot hold the robot still, so it cannot step time on its own")
        robot.station.step(float(np.clip(seconds, *SIM_STEP_LIMITS)))
        return self.robot_state()

    def bodies(self) -> list[Any]:
        return self._require_robot().station.bodies()

    def view(self) -> bytes:
        return self._require_robot().station.view(80)

    def view_geometry(self) -> dict[str, Any] | None:
        from archscope.robot.loop import geometry_json

        geometry = self._require_robot().station.view_geometry()
        return None if geometry is None else geometry_json(geometry)

    def set_camera(self, eye: list[float], target: list[float]) -> None:
        self._require_robot().station.set_view(eye, target)

    def move_body(self, name: str, pos: list[float]) -> None:
        station = self._require_controllable().station
        names = [b.name for b in station.bodies()]
        if name not in names:
            raise BadRequestError(f"no object named {name!r}; objects: {names}")
        station.set_body(name, pos)

    def shuffle(self, seed: int | None) -> list[Any]:
        """Scatter the loose objects over the area they already occupy, at least 10 cm apart, then let them settle."""
        station = self._require_controllable().station
        bodies = station.bodies()
        if not bodies:
            return []
        rng = np.random.default_rng(seed)
        xy = np.array([b.pos[:2] for b in bodies])
        low, high = xy.min(axis=0) - 0.03, xy.max(axis=0) + 0.03
        placed: list[np.ndarray] = []
        for body in bodies:
            spot = rng.uniform(low, high)
            for _ in range(200):
                if all(np.linalg.norm(spot - q) > SHUFFLE_SPACING_M for q in placed):
                    break
                spot = rng.uniform(low, high)
            placed.append(spot)
            station.set_body(body.name, [float(spot[0]), float(spot[1]), body.pos[2] + 0.01])
        if self._require_robot().embodiment.info.can_hold:
            station.step(0.5)
        return station.bodies()

    def _require_parts(self) -> tuple[ConnectedRobot, ConnectedPolicy]:
        if self.robot is None or self.policy is None:
            raise ConflictError("no policy or station is connected")
        return self.robot, self.policy

    def _require_robot(self) -> ConnectedRobot:
        if self.robot is None:
            raise ConflictError("no station is connected")
        return self.robot

    def _require_idle_robot(self) -> ConnectedRobot:
        if self.episode.active:
            raise ConflictError("the policy is driving right now; stop the episode to take control")
        return self._require_robot()

    def _require_controllable(self) -> ConnectedRobot:
        """Idle, and in an episode that has not ended: a finished episode takes no more actions until a reset."""
        robot = self._require_idle_robot()
        if robot.station.state().ended:
            raise ConflictError("the episode is over; reset the scene to take control again")
        return robot

"""A LeRobot simulator as an archscope station.

The simulator is built and stepped the way ``lerobot-eval`` does it: ``make_env`` with one synchronous env, the
observation prepared and passed through the environment's own preprocessor, and each action through its
postprocessor. What the policy receives is therefore what ``lerobot-eval`` would give it. Frames cross to the
policy as 8-bit images: LeRobot's simulators render 8-bit images, so nothing is lost.

Run it with ``archscope lerobot station libero --task libero_object``. It answers on one thread, because MuJoCo's
renderer must be used on the thread that created it.
"""

from __future__ import annotations

import argparse
import io
import time
from typing import Any

import numpy as np

from archscope.lerobot.mujoco_scene import MujocoScene, find_mujoco
from archscope.lerobot.robots import ROBOTS, numbered
from archscope.robot.interfaces import Station
from archscope.robot.types import Body, Camera, CameraGeometry, Observation, RobotState, StationInfo

IMAGE_PREFIX = "observation.images."
STATE_KEY = "observation.state"
EMBODIMENT = "archscope.lerobot.embodiment:LeRobotRobot"


class LeRobotStation(Station):
    def __init__(self, env: str, task: str | None = None, task_id: int = 0, seed: int = 1000, **options: Any) -> None:
        from lerobot.envs import (
            make_env,
            make_env_config,
            make_env_pre_post_processors,
            prepare_canonical_observation,
            preprocess_observation,
        )

        self.env_type = env
        self.config = make_env_config(env, **({"task": task} if task else {}), **options)
        suites = make_env(self.config, n_envs=1, use_async_envs=False)
        self.suite = next(iter(suites))
        tasks = suites[self.suite]
        if task_id not in tasks:
            raise ValueError(f"{self.suite} has tasks {sorted(tasks)}, not {task_id}")
        self.vec = tasks.pop(task_id)
        for other in (env for envs in suites.values() for env in envs.values()):
            other.close()
        self.env_pre, self.env_post = make_env_pre_post_processors(self.config, None)
        canonical = self.vec.metadata.get("canonical_observations", False)
        self.prepare = prepare_canonical_observation if canonical else preprocess_observation
        self.task_id, self.first_seed, self.episodes = task_id, seed, 0
        self.control_dt = 1.0 / float(self.vec.metadata.get("render_fps") or 30)
        self.max_steps = int(self.vec.call("_max_episode_steps")[0])
        self.reset(full=True)  # builds the simulator, so its frames and the MuJoCo handles exist
        self.task_text = str(self._call("task_description") or self._call("task") or "")
        frames, state = self._policy_view()
        action_dim = int(np.prod(self.vec.single_action_space.shape))
        self.robot = ROBOTS.get(env) or numbered(env, len(state), action_dim)
        if (len(self.robot.state_names), len(self.robot.action_names)) != (len(state), action_dim):
            raise ValueError(
                f"{env} gives {len(state)} state and takes {action_dim} action columns; archscope's table for it "
                f"names {len(self.robot.state_names)} and {len(self.robot.action_names)}"
            )
        self.cameras = tuple(Camera(key=k, height=f.shape[0], width=f.shape[1]) for k, f in frames.items())
        handles = find_mujoco(self.vec._envs[0])
        self.scene = MujocoScene(*handles) if handles else None
        self.last_action: np.ndarray | None = None

    def _call(self, name: str) -> Any:
        try:
            return self.vec.call(name)[0]
        except (AttributeError, NotImplementedError):
            return None

    def _policy_view(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The frames and state the policy is given, after the environment's preprocessor."""
        observation = self.prepare(self.raw)
        observation["task"] = [self.task_text] if hasattr(self, "task_text") else [""]
        observation = self.env_pre(observation)
        unknown = [k for k in observation if k.startswith("observation.") and not k.startswith(IMAGE_PREFIX)]
        unknown = [k for k in unknown if k != STATE_KEY]
        if unknown:
            raise NotImplementedError(
                f"archscope passes images and one state vector; {self.env_type} also gives {unknown}"
            )
        frames = {}
        for key, value in observation.items():
            if key.startswith(IMAGE_PREFIX):
                image = value[0].permute(1, 2, 0).mul(255).round().clamp(0, 255).byte().cpu().numpy()
                frames[key.removeprefix(IMAGE_PREFIX)] = np.ascontiguousarray(image)
        return frames, observation[STATE_KEY][0].double().cpu().numpy()

    def info(self) -> StationInfo:
        return StationInfo(
            robot=self.robot.robot,
            cameras=self.cameras,
            dof_names=self.robot.state_names,
            actions=self.robot.action_names,
            control_dt=self.control_dt,
            simulator=f"LeRobot {self.env_type} ({self.suite}, task {self.task_id})",
            robot_summary=f"{self.robot.robot}; episodes end after {self.max_steps} steps",
            task=self.task_text,
            suggested_prompt=self.task_text,
            embodiment=EMBODIMENT,
            view=self.scene.home() if self.scene else {},
            can_free_run=False,
            can_hold=bool(self.robot.hold),
        )

    def _state(self) -> RobotState:
        return RobotState(
            joints=self.state_vector,
            sim_time=self.steps * self.control_dt,
            success=self.success,
            ended=self.ended,
        )

    def state(self) -> RobotState:
        return self._state()

    def reset(self, full: bool = False) -> RobotState:
        """Start the next episode, with the next seed, as ``lerobot-eval`` would."""
        seed = self.first_seed + self.episodes
        self.episodes += 1
        self.raw, _ = self.vec.reset(seed=[seed])
        self.steps, self.success, self.ended, self.last_action = 0, False, False, None
        self.state_vector = self._policy_view()[1]
        return self._state()

    def observe(self, depth: tuple[str, ...] = ()) -> Observation:
        if depth:
            raise ValueError(f"{self.env_type} renders no depth")
        frames, self.state_vector = self._policy_view()
        return Observation(joints=self.state_vector, sim_time=self.steps * self.control_dt, frames=frames)

    def play(self, knots: np.ndarray) -> RobotState:
        """Send each row to the simulator as one action, stopping when the episode ends."""
        import torch
        from lerobot.utils.constants import ACTION

        if self.ended:
            raise RuntimeError("the episode has ended; reset the scene to start another")
        for row in np.asarray(knots, np.float32):
            action = self.env_post({ACTION: torch.from_numpy(row)[None]})[ACTION]
            self.raw, _, terminated, truncated, info = self.vec.step(action.cpu().numpy())
            self.last_action = row
            self.steps += 1
            self.success = self.success or _succeeded(info)
            if bool(np.any(terminated)) or bool(np.any(truncated)) or self.steps >= self.max_steps:
                self.ended = True
                break
        self.state_vector = self._policy_view()[1]
        return self._state()

    def step(self, seconds: float) -> RobotState:
        """Hold still for ``seconds`` of simulated time."""
        hold = self.robot.hold_action(self.state_vector, self.last_action)
        return self.play(np.repeat(hold[None], max(1, round(seconds / self.control_dt)), axis=0))

    def set_free_run(self, on: bool) -> None:
        if on:
            raise NotImplementedError("LeRobot simulators advance only when given actions")

    def _scene(self) -> MujocoScene:
        if self.scene is None:
            raise NotImplementedError(f"{self.env_type} is not a MuJoCo simulator archscope can reach into")
        return self.scene

    def bodies(self) -> list[Body]:
        return self._scene().bodies() if self.scene else []

    def set_body(self, name: str, pos: list[float]) -> None:
        self._scene().set_body(name, pos)
        if self.robot.hold:
            self.step(self.control_dt)  # one held step, so the next observation shows the move

    def view(self, quality: int = 80) -> bytes:
        from PIL import Image

        buffer = io.BytesIO()
        Image.fromarray(self._scene().render()).save(buffer, "JPEG", quality=quality)
        return buffer.getvalue()

    def set_view(self, eye: list[float], target: list[float]) -> None:
        self._scene().look(eye, target)

    def view_geometry(self) -> CameraGeometry | None:
        return self.scene.geometry() if self.scene else None

    def close(self) -> None:
        if self.scene is not None:
            self.scene.close()
        self.vec.close()


def _succeeded(info: dict[str, Any]) -> bool:
    """Whether the task was solved, read the way ``lerobot-eval`` reads it."""
    final = info.get("final_info")
    if isinstance(final, dict):
        return bool(np.any(final.get("is_success", False)))
    if final is not None:
        return any(isinstance(item, dict) and bool(item.get("is_success")) for item in final)
    return bool(np.any(info.get("is_success", False)))


def main(argv: list[str] | None = None) -> None:
    from archscope.connectors import ConnectorError, KeyRef, fingerprint
    from archscope.robot.interfaces import STATION_METHODS
    from archscope.rpc import LOOPBACK, serve_polled

    parser = argparse.ArgumentParser(prog="archscope lerobot station", description="Serve a LeRobot simulator.")
    parser.add_argument("env", help="LeRobot env type, e.g. libero, aloha, pusht, metaworld")
    parser.add_argument("--task", help="the env's task or suite, e.g. libero_object or AlohaTransferCube-v0")
    parser.add_argument("--task-id", type=int, default=0, help="which task of a suite")
    parser.add_argument("--seed", type=int, default=1000, help="seed of the first episode; each reset adds one")
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--host", default=LOOPBACK, help="address to listen on; 0.0.0.0 for every interface")
    parser.add_argument("--key", default="default", help="default, env:NAME, file:PATH or saved:NAME")
    args = parser.parse_args(argv)
    try:
        secret = KeyRef.parse(args.key).resolve()
    except ConnectorError as exc:
        parser.error(str(exc))
    started = time.perf_counter()
    station = LeRobotStation(args.env, task=args.task, task_id=args.task_id, seed=args.seed)
    info = station.info()
    log = lambda message: print(f"[archscope station] {message}", flush=True)
    log(f"{info.simulator} ready in {time.perf_counter() - started:.0f}s: {info.task!r}; key {fingerprint(secret)}")
    serve_polled(station, STATION_METHODS, args.port, lambda: None, log, host=args.host, secret=secret)


if __name__ == "__main__":
    main()

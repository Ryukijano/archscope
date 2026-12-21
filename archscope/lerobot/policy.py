"""Any LeRobot policy checkpoint, by Hub id or local path, as an archscope policy.

The checkpoint and its processors load the way ``lerobot-eval`` loads them. One turn is one refill of the policy's
action queue: ``select_action`` is called ``n_action_steps`` times on one observation, so the chunk is exactly what
``lerobot-eval`` would execute before the policy looked again. That holds for policies that read one observation
and keep a plain action queue (SmolVLA, pi0, pi0.5, ACT without temporal ensembling, and others); policies that
need an observation history or ensemble every step are refused instead of being run differently.

Run it with ``archscope lerobot policy lerobot/smolvla_libero --rename image=camera1 image2=camera2``.
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np

from archscope.lerobot.embodiment import action_kind, state_kind
from archscope.robot.interfaces import Policy
from archscope.robot.types import Camera, PolicySpec, Turn

IMAGE_PREFIX = "observation.images."


class LeRobotPolicy(Policy):
    def __init__(
        self,
        path: str,
        rename: dict[str, str] | None = None,
        revision: str | None = None,
        device: str | None = None,
    ) -> None:
        """``rename`` maps the simulator's camera names to the checkpoint's, e.g. ``{"image": "camera1"}``."""
        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies import get_policy_class, make_pre_post_processors
        from lerobot.processor import bind_relative_anchor

        self.path, self.rename = path, dict(rename or {})
        config = PreTrainedConfig.from_pretrained(path, revision=revision)
        if device:
            config.device = device
        config.pretrained_path, config.pretrained_revision = path, revision
        refusal = _refusal(config)
        if refusal:
            raise ValueError(f"{path}: {refusal}")
        self.config = config
        self.policy = get_policy_class(config.type).from_pretrained(path, config=config, revision=revision).eval()
        rename_map = {IMAGE_PREFIX + k: IMAGE_PREFIX + v for k, v in self.rename.items()}
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            policy_cfg=config,
            pretrained_path=path,
            pretrained_revision=revision,
            preprocessor_overrides={
                "device_processor": {"device": str(config.device)},
                "rename_observations_processor": {"rename_map": rename_map},
            },
        )
        bind_relative_anchor(self.policy, self.preprocessor)
        self.torch = torch

    def module(self) -> Any:
        return self.policy

    def describe(self) -> PolicySpec:
        from lerobot import __version__

        to_sim = {v: k for k, v in self.rename.items()}
        cameras = []
        for key, feature in self.config.image_features.items():
            name = key.removeprefix(IMAGE_PREFIX)
            if name.startswith("empty_camera_"):  # pi0 and pi0.5 fill these placeholders in themselves
                continue
            _, height, width = feature.shape
            cameras.append(Camera(key=to_sim.get(name, name), height=int(height), width=int(width)))
        state = self.config.robot_state_feature
        action = self.config.action_feature
        if state is None or action is None:
            raise ValueError(f"{self.path} declares no state or no action feature")
        steps = int(self.config.n_action_steps)
        return PolicySpec(
            name=self.path,
            cameras=tuple(cameras),
            state_kind=state_kind(int(state.shape[0])),
            state_dim=int(state.shape[0]),
            action_kind=action_kind(int(action.shape[0])),
            action_dim=int(action.shape[0]),
            chunk_steps=steps,
            runtime=f"LeRobot {__version__}, {self.config.device}",
            backbone=self.config.type,
            turns={"action": f"{steps} actions from one observation, as lerobot-eval executes them"},
        )

    def reset(self) -> None:
        self.policy.reset()
        self.preprocessor.reset()
        self.postprocessor.reset()

    def act(self, images: dict[str, np.ndarray], state: np.ndarray, prompt: str) -> Turn:
        from lerobot.processor import policy_output_to_transition, transition_to_policy_action

        torch = self.torch
        started = time.perf_counter()
        observation: dict[str, Any] = {
            IMAGE_PREFIX + key: torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float() / 255
            for key, image in images.items()
        }
        observation["observation.state"] = torch.from_numpy(np.asarray(state, np.float32))[None]
        observation["task"] = [prompt]
        batch = self.preprocessor(observation)
        prepared = time.perf_counter()
        actions = []
        with torch.inference_mode():
            for _ in range(int(self.config.n_action_steps)):
                action = transition_to_policy_action(policy_output_to_transition(self.policy.select_action(batch)))
                actions.append(self.postprocessor(action))
        if self.torch.cuda.is_available():
            torch.cuda.synchronize()
        done = time.perf_counter()
        chunk = torch.cat(actions).float().cpu().numpy()
        return Turn(
            kind="action",
            chunk=chunk,
            inputs={"task": prompt, "n_action_steps": len(actions), "chunk_size": int(self.config.chunk_size)},
            timings={"preprocess_ms": (prepared - started) * 1e3, "policy_ms": (done - prepared) * 1e3},
        )


def _refusal(config: Any) -> str:
    """Why one-observation-per-chunk would not match ``lerobot-eval`` for this policy, or ''."""
    if int(getattr(config, "n_obs_steps", 1)) != 1:
        return f"reads {config.n_obs_steps} past observations per action; archscope runs one observation per chunk"
    if getattr(config, "temporal_ensemble_coeff", None) is not None:
        return "ensembles a new chunk at every step (temporal_ensemble_coeff); archscope runs one chunk per turn"
    rtc = getattr(config, "rtc_config", None)
    if rtc is not None and getattr(rtc, "enabled", False):
        return "uses real-time chunking, which select_action does not support"
    if not hasattr(config, "n_action_steps"):
        return "has no action queue (n_action_steps)"
    return ""


def main(argv: list[str] | None = None) -> None:
    from archscope.robot.policy_host import add_serve_options, serve_policy

    parser = argparse.ArgumentParser(prog="archscope lerobot policy", description="Serve a LeRobot policy.")
    parser.add_argument("path", help="Hub id or local checkpoint, e.g. lerobot/smolvla_libero")
    parser.add_argument(
        "--rename", nargs="*", default=[], metavar="SIM=POLICY", help="camera names, e.g. image=camera1"
    )
    parser.add_argument("--revision")
    parser.add_argument("--device", help="cuda, cpu or mps; default: the checkpoint's")
    add_serve_options(parser)
    args = parser.parse_args(argv)
    rename = dict(pair.split("=", 1) for pair in args.rename)
    make = lambda: LeRobotPolicy(args.path, rename=rename, revision=args.revision, device=args.device)
    serve_policy(make, args, parser)


if __name__ == "__main__":
    main()

"""Check archscope's LeRobot integration against lerobot-eval: same checkpoint, simulator, tasks and seeds.

It runs ``lerobot-eval`` and then the same episodes through archscope's station and policy, and reports both success
counts. It also checks that the first batch the policy receives is identical either way. Needs LeRobot and the
simulator installed, and ``MUJOCO_GL=egl`` (or ``osmesa``) for MuJoCo simulators.

    python scripts/lerobot_parity.py lerobot/smolvla_libero libero --task libero_object \
        --rename image=camera1 image2=camera2
    python scripts/lerobot_parity.py lerobot/act_aloha_sim_transfer_cube_human aloha \
        --task AlohaTransferCube-v0 --episodes 10
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from archscope.lerobot.policy import IMAGE_PREFIX, LeRobotPolicy
from archscope.lerobot.station import LeRobotStation


def lerobot_eval(args: argparse.Namespace, rename: dict[str, str]) -> tuple[int, int]:
    out = Path(tempfile.mkdtemp(prefix="lerobot-eval-"))
    command = [
        "lerobot-eval",
        f"--policy.path={args.policy}",
        f"--env.type={args.env}",
        f"--env.task={args.task}",
        "--eval.batch_size=1",
        f"--eval.n_episodes={args.episodes}",
        f"--seed={args.seed}",
        f"--output_dir={out}",
    ]
    if rename:
        mapping = {IMAGE_PREFIX + k: IMAGE_PREFIX + v for k, v in rename.items()}
        command.append(f"--rename_map={json.dumps(mapping)}")
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    overall = json.loads((out / "eval_info.json").read_text())["overall"]
    return int(overall["n_success"]), int(overall["n_episodes"])


def first_batch_matches(station: LeRobotStation, policy: LeRobotPolicy) -> bool:
    """The preprocessed batch from archscope's 8-bit frames equals the one lerobot-eval builds."""
    observation, task = station.observe(), station.info().task
    mine = {
        IMAGE_PREFIX + k: torch.from_numpy(v).permute(2, 0, 1)[None].float() / 255
        for k, v in observation.frames.items()
    }
    mine["observation.state"] = torch.from_numpy(np.asarray(observation.joints, np.float32))[None]
    mine["task"] = [task]
    theirs = station.prepare(station.raw)
    theirs["task"] = [task]
    a, b = policy.preprocessor(mine), policy.preprocessor(station.env_pre(theirs))
    keys = sorted(k for k, v in a.items() if isinstance(v, torch.Tensor))
    other = sorted(k for k, v in b.items() if isinstance(v, torch.Tensor))
    return keys == other and all(torch.equal(a[k], b[k]) for k in keys)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("policy")
    parser.add_argument("env")
    parser.add_argument("--task", required=True)
    parser.add_argument("--episodes", type=int, default=1, help="episodes per task, as lerobot-eval's n_episodes")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--rename", nargs="*", default=[], metavar="SIM=POLICY")
    parser.add_argument("--skip-eval", action="store_true", help="only run archscope")
    args = parser.parse_args()
    rename = dict(pair.split("=", 1) for pair in args.rename)

    policy = LeRobotPolicy(args.policy, rename=rename)
    probe = LeRobotStation(args.env, task=args.task, task_id=0, seed=args.seed)
    task_ids = [0]
    try:
        from lerobot.envs import make_env, make_env_config

        suites = make_env(make_env_config(args.env, task=args.task), n_envs=1)
        task_ids = sorted(next(iter(suites.values())))
        for envs in suites.values():
            for env in envs.values():
                env.close()
    finally:
        identical = first_batch_matches(probe, policy)
        probe.close()
    print(f"first preprocessed batch identical to lerobot-eval's: {identical}", flush=True)

    solved = total = 0
    for task_id in task_ids:
        station = LeRobotStation(args.env, task=args.task, task_id=task_id, seed=args.seed)
        for episode in range(args.episodes):
            started = time.perf_counter()
            if episode:  # the station starts on the first seed; each reset takes the next, as lerobot-eval does
                station.reset(full=True)
            policy.reset()
            turns, state = 0, station.state()
            while not state.ended:
                observation = station.observe()
                turn = policy.act(observation.frames, np.asarray(observation.joints, np.float32), station.task_text)
                state = station.play(turn.chunk)
                turns += 1
            solved, total = solved + state.success, total + 1
            print(
                f"task {task_id}: {'solved' if state.success else 'failed'} after {station.steps} actions in {turns} "
                f"turns, {time.perf_counter() - started:.1f} s",
                flush=True,
            )
        station.close()
    print(f"archscope: {solved}/{total} solved")
    if not args.skip_eval:
        theirs, episodes = lerobot_eval(args, rename)
        print(f"lerobot-eval: {theirs}/{episodes} solved")
    sys.exit(0 if identical else 1)


if __name__ == "__main__":
    main()

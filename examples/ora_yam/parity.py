"""Send the same gripper move to Ora's MuJoCo simulator and to the Isaac station, and compare where the gripper ends up.

Run with the station up (``./run.sh parity``). The Isaac scene is reset first.
"""

from __future__ import annotations

import argparse

import numpy as np
from embodiment import YamBimanual

from archscope.robot.station import RemoteStation
from archscope.robot.types import StationInfo

SETTLE_S = 0.5


def mujoco_move(arm: str, delta: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    import abc_sim

    env = abc_sim.make_env(task="put_plastic_bottles_in_bin", render_cameras=False, chunk_dim=1)
    env.reset(seed=seed)
    robot = YamBimanual(StationInfo(robot="", cameras=(), dof_names=(), control_dt=1 / 30, simulator="mujoco"))
    joints = np.asarray(env.get_state(), np.float64)
    before = robot.poses(joints)
    knots = robot.jog(joints, arm, delta, None)
    for knot in [*knots, *[knots[-1]] * round(SETTLE_S * 30)]:
        env.step(knot, render_obs=False)
    after = robot.poses(np.asarray(env.get_state(), np.float64))
    return {a: np.subtract(after[a].pos, before[a].pos) for a in before}


def isaac_move(port: int, arm: str, delta: np.ndarray) -> dict[str, np.ndarray]:
    station = RemoteStation(("127.0.0.1", port))
    robot = YamBimanual(station.info())
    joints = station.reset(full=True).joints
    before = robot.poses(joints)
    station.play(robot.jog(joints, arm, delta, None))
    after = robot.poses(station.step(SETTLE_S).joints)
    return {a: np.subtract(after[a].pos, before[a].pos) for a in before}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8796)
    parser.add_argument("--arm", default="left")
    parser.add_argument("--delta", type=float, nargs=3, default=[0.05, 0.0, 0.0], metavar=("X", "Y", "Z"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    delta = np.asarray(args.delta)
    results = {"mujoco": mujoco_move(args.arm, delta, args.seed), "isaac": isaac_move(args.port, args.arm, delta)}
    print(f"commanded {args.arm} {np.round(delta * 100, 2).tolist()} cm; gripper moved after {SETTLE_S} s:")
    for name, moved in results.items():
        print("  " + name.ljust(7) + "  ".join(f"{a} {np.round(m * 100, 2).tolist()} cm" for a, m in moved.items()))


if __name__ == "__main__":
    main()

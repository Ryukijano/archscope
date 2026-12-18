"""Export one abc_sim reset for the Isaac twin: scene MJCF, layout, cameras, and reference renders.

Everything comes from a single ``reset(seed)``, because a randomized reset
recompiles the scene (bottle models, textures, poses). Run in Ora's abc-sim env
(``./run.sh export`` does this).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import abc_sim
import mujoco
import numpy as np
from conventions import ASSETS
from PIL import Image

TASK = "put_plastic_bottles_in_bin"
CAMERAS = ("top", "left", "right")


def export(seed: int, out: Path) -> dict:
    env = abc_sim.make_env(task=TASK, render_cameras=True, chunk_dim=1, control_decimation=1)
    env.reset(seed=seed)
    m, d = env.model, env.data
    mujoco.mj_forward(m, d)
    stem = f"abc_bottles_seed{seed}"
    mujoco.mj_saveLastXML(str(out / f"{stem}.xml"), m)

    cams = {}
    for name in CAMERAS:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, name)
        cams[name] = {
            "body": mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.cam_bodyid[i])),
            "pos_local": m.cam_pos[i].tolist(),
            "quat_local": m.cam_quat[i].tolist(),
            "fovy": float(m.cam_fovy[i]),
            "xpos_world": d.cam_xpos[i].tolist(),
            "xmat_world": d.cam_xmat[i].tolist(),
        }
    free = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            b = int(m.jnt_bodyid[j])
            free[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)] = {
                "pos": d.xpos[b].round(6).tolist(),
                "quat_wxyz": d.xquat[b].round(6).tolist(),
            }
    obs = env.get_obs()
    tiles = []
    for name in CAMERAS:
        img = obs["images"][name].transpose(1, 2, 0)
        Image.fromarray(img).save(out / f"{stem}_{name}.png")
        tiles.append(img)
    Image.fromarray(np.concatenate(tiles, 1)).save(out / f"{stem}_three_cams.png")
    info = {
        "task": TASK,
        "seed": seed,
        "prompt": env.prompt,
        "scene_xml": f"{stem}.xml",
        "camera_hw": [env._camera_height, env._camera_width],
        "cameras": cams,
        "free_bodies": free,
        "state_home": np.asarray(env.get_state()).round(6).tolist(),
        "timestep": m.opt.timestep,
    }
    (out / f"{stem}.json").write_text(json.dumps(info, indent=1))
    return info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ASSETS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    info = export(args.seed, args.out)
    print(
        f"seed {info['seed']}: {info['scene_xml']}, {len(info['free_bodies'])} free bodies, prompt {info['prompt']!r}"
    )


if __name__ == "__main__":
    main()

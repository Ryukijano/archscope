# Ora on a bimanual YAM station in Isaac Sim

[Ora](https://huggingface.co/Amazon-FAR/Ora-BF16) drives two YAM arms in Isaac Sim. The scene, cameras, joint conventions and kinematics come from Ora's own MuJoCo simulator (`abc_sim`), so the policy sees what it was trained on, rendered by a different engine.

| File | What it is |
|---|---|
| `policy.py` | Ora as an archscope `Policy`. It uses Ora's input format, its turn protocol (text, five action tokens, or done) and its action decoder, in PyTorch. |
| `embodiment.py` | The YAM robot adapter. Ora's `omni_yam.kinematics` turns the 20-number gripper state and action into 14 joint targets. |
| `scene.py`, `conventions.py` | The Isaac scene, imported from abc_sim's MJCF. Physics drives, gravity compensation and camera lenses all match MuJoCo. |
| `export_seed.py` | Exports one abc_sim reset (scene, cameras, object poses, home pose) for Isaac to load. |
| `run.sh` | Starts the three processes, each in its own environment. |
| `parity.py` | Sends the same gripper move to MuJoCo and to Isaac and compares the results (`./run.sh parity`). |

## Setup

1. Check out Ora and set up its `abc-sim` environment as described in Ora's README. Also install its robot assets with Ora's `prepare.py`.
2. Get a Python environment where `import isaacsim` works. It needs an RTX GPU; this example was tested with Isaac Sim 6.2.
3. Get a Python environment with CUDA torch and a transformers version that includes Qwen3.5.
4. Copy `local.env.example` to `local.env` and fill in the paths.
5. Run:

```bash
./run.sh export    # once: writes assets/abc_bottles_seed0.{xml,json}
./run.sh up        # starts the three below, waits until each is ready; Ctrl-C stops them all
```

`./run.sh up` starts the three processes in the background, writes their logs to `runs/logs/` and prints the page address. To run them one at a time instead:

```bash
./run.sh station   # Isaac Sim, lock-step, port 8796
./run.sh policy    # Ora, about 19 GB of GPU memory, port 8797 (about 2 minutes to load)
./run.sh app       # http://127.0.0.1:8798/
```

## What to expect

- The first turn is usually a written plan. It names a bottle with a bounding box, picks an arm, and takes 20–35 s.
- Action turns take 5–10 s each on GB10 without the `flash-linear-attention` kernels.
- Physics is paused while Ora computes a turn, so a slow turn makes the episode slower but does not change what the robot does.
- `./run.sh parity` sends the same gripper move to abc_sim and to Isaac. For a 5 cm move of the left gripper along x, MuJoCo moved it (4.35, −0.49, −0.01) cm and Isaac (4.30, −0.53, 0.25) cm. Both fall short of 5 cm because Ora's motion planner does, not because of the simulator.
- Task success in Isaac has not been measured. Bottle materials and lighting differ from Ora's training simulator.

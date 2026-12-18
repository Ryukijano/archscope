# Ora on a bimanual YAM station in Isaac Sim

[Ora](https://huggingface.co/Amazon-FAR/Ora-BF16) drives two YAM arms in Isaac Sim. The scene, cameras, joint conventions and kinematics come from Ora's own MuJoCo simulator (`abc_sim`), so the policy sees what it was trained on, rendered by a different engine.

| File | What it is |
|---|---|
| `policy.py` | Ora as an archscope `Policy`. It uses Ora's input format, its turn protocol (text, five action tokens, or done) and its action decoder, in PyTorch. |
| `embodiment.py` | The YAM robot adapter. Ora's `omni_yam.kinematics` turns the 20-number gripper state and action into 14 joint targets. |
| `scene.py`, `conventions.py` | The Isaac scene, imported from abc_sim's MJCF. Physics drives, gravity compensation and camera lenses all match MuJoCo. |
| `export_seed.py` | Exports one abc_sim reset (scene, cameras, object poses, home pose) for Isaac to load. |
| `run.sh` | Starts the three processes, each in its own environment. |

## Setup

1. Check out Ora and set up its `abc-sim` environment as described in Ora's README. Also install its robot assets with Ora's `prepare.py`.
2. Get a Python environment where `import isaacsim` works (Isaac Sim 5 or later, RTX GPU).
3. Get a Python environment with CUDA torch and a transformers version that includes Qwen3.5.
4. Copy `local.env.example` to `local.env` and fill in the paths.
5. Run:

```bash
./run.sh export    # once: writes assets/abc_bottles_seed0.{xml,json}
./run.sh station   # Isaac Sim, lock-step, port 8796
./run.sh policy    # Ora, about 19 GB of GPU memory, port 8797 (about 2 minutes to load)
./run.sh app       # http://127.0.0.1:8798/
```

## What to expect

- **The first turn** is usually a written plan. It names a bottle with a bounding box and picks an arm, and takes 20–35 s.
- **Action turns** take 5–10 s each without the fast DeltaNet kernels.
- **The world pauses while Ora thinks.**
- **Matching MuJoCo:** scripted moves in Isaac matched abc_sim to within about 0.3 cm per axis over a 4 cm move. This was measured before the move into this package.
- **Task success in Isaac has not been measured.** Bottle materials and lighting differ from Ora's training simulator.

# archscope

See inside a PyTorch model while a robot runs it.

archscope does two jobs:

1. **`torch.summary`, but useful for modern models.** It folds repeated layers into patterns (`8 × [GatedDeltaNet ×3, Attention]`), labels each module by what it does (attention, recurrent, MLP, norm, vision…), and reads a 9B-parameter Hugging Face model in about 3 seconds without downloading its weights.
2. **A local web app for robot policies.** You type a task, the policy drives a robot in a simulator, and each step shows:
   - what the model saw
   - what it wrote
   - the action it chose and where the gripper went
   - how strongly each layer fired

   You can also take over: orbit the camera, jog the arms, move objects, then hand the scene back to the policy.

![archscope demo on the built-in fake robot](docs/demo.png)

Nothing in the app is specific to one model or robot. A **policy adapter** says what the model needs and emits. A **robot adapter** turns its actions into joint targets. The app checks that the two fit before it runs anything.

## Install

```bash
pip install -e .            # the app: numpy + Pillow only
pip install -e ".[hf]"      # + torch and transformers, for model summaries
```

Newer architectures need a transformers version that knows them. Qwen3.5, for example, needs transformers 5.x.

## 1. Summarize any model

```console
$ archscope summary Qwen/Qwen3.5-9B --depth 2
module              class                              kind        params
-------------------------------------------------------------------------
model               Model                              block        8.39B
  visual            VisionModel                        vision     456.01M
    patch_embed     VisionPatchEmbed                   embedding    1.77M
    pos_embed       Embedding                          embedding    2.65M
    rotary_pos_emb  VisionRotaryEmbedding              position         0
    blocks          27 × [VisionBlock]                 repeat     411.47M
    merger          VisionPatchMerger                  vision      40.12M
  language_model    TextModel                          block        7.94B
    embed_tokens    Embedding                          embedding    1.02B
    layers          8 × [GatedDeltaNet ×3, Attention]  repeat       6.92B
    norm            RMSNorm                            norm         4.10K
    rotary_emb      TextRotaryEmbedding                position         0
lm_head             Linear                             head         1.02B
-------------------------------------------------------------------------
total 9,409,813,744 parameters in 792 modules
```

The model is built on PyTorch's meta device, so only `config.json` is fetched. If one layer in a stack differs from the pattern, the summary says which one instead of hiding it. `archscope view <model>` opens the same structure as a clickable page.

For a module you already have:

```python
import archscope
print(archscope.summary(model))
```

## 2. Try the app without a GPU or simulator

```bash
archscope demo                                          # http://127.0.0.1:8798/
archscope demo --policy archscope.policies.demo:Wave    # no torch needed
```

This runs two planar arms drawn with numpy, driven by an untrained conv+MLP policy. The motion is meaningless, but the architecture view, the per-step activations and the controls all work.

## 3. Bring your own model

A policy is a class with three methods. Run it in its own Python environment, which is common for large models with pinned dependencies:

```python
from archscope.robot.interfaces import Policy

class MyPolicy(Policy):
    def describe(self):
        return {
            "name": "MyVLA",
            "inputs": {"cameras": [{"key": "front", "height": 224, "width": 224}],
                       "state": {"kind": "joint_pos_7dof", "dim": 8}},
            "action": {"kind": "joint_pos_7dof", "dim": 8, "chunk_steps": 10},
        }

    def reset(self): ...

    def act(self, images, state, prompt):
        chunk = ...  # (10, 8) numpy array
        return {"turn": "action", "chunk": chunk,
                "text": "optional reasoning", "tokens": ["optional"],
                "boxes": [{"camera": "front", "label": "cup", "box": [0.4, 0.3, 0.6, 0.5]}]}

    def module(self):
        return self.model  # optional: archscope then shows its architecture and activations
```

```bash
archscope policy my_policy.py:MyPolicy --port 8797      # in the model's environment
archscope serve --station-port 8796 --policy-port 8797  # in the robot's environment
```

A **robot adapter** (`archscope.robot.interfaces.Embodiment`) maps joints to the policy's state and plans an action chunk into joint targets. Optionally it also implements gripper jogging. A **station** is any simulator that answers the small set of operations listed in [`archscope/robot/station.py`](archscope/robot/station.py). `archscope.isaac.server` implements those operations for Isaac Sim; you supply only the scene.

## 4. A real example: Ora on two YAM arms in Isaac Sim

[`examples/ora_yam/`](examples/ora_yam/) runs [Ora](https://huggingface.co/Amazon-FAR/Ora-BF16), a 9.4B vision-language-action model, on a bimanual YAM station in Isaac Sim, using Ora's own kinematics. Each turn shows:

- Ora's written plan, with the objects it names boxed on the camera frames
- its five action tokens
- the decoded gripper paths
- all 766 modules' activations

See [its README](examples/ora_yam/README.md).

## Security

- The web app binds `127.0.0.1` unless you pass `--host`.
- Policy and station processes bind `127.0.0.1` only. They authenticate with a random key in `~/.config/archscope/rpc.key`, created with mode 0600 on first use.
- The process-to-process channel uses Python's `multiprocessing.connection`, which unpickles what it receives. Do not share that key, and do not expose the station or policy ports.
- The web app has no login. Only open it to networks you trust.

## Status

This is an early research tool.

| Tested on | Details |
|---|---|
| Hardware | DGX Spark (aarch64, GB10) |
| Simulator | Isaac Sim 6.2 |
| Models | Ora BF16, SmolVLM2, DINOv3, the built-in demos |
| CI | Fake-robot tests on Linux x86, configured in `.github/workflows/ci.yml` |

Known gaps:

- The Isaac example needs an RTX GPU and about 20 GB of GPU memory for Ora.
- Ora runs slowly without the `flash-linear-attention` and `causal-conv1d` kernels: 5–10 s per action turn on GB10.

## License

Apache-2.0. This repository contains no model weights, simulator assets or NVIDIA code:

- Ora (Apache-2.0) is imported from your own checkout.
- The YAM robot description (i2rt, MIT) is generated locally by the example's export step.
- The optional Isaac Sim WebRTC viewer is NVIDIA's own sample, which you obtain separately.

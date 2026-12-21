# archscope

See inside a robot policy while it runs. Any PyTorch policy works once it has a small adapter.

![Ora driving two YAM arms in Isaac Sim, with its action tokens, planned gripper paths and timings for step 1](docs/ora-isaac.png)

*One of the included examples: Ora, a 9.4B vision-language-action model, on two YAM arms in Isaac Sim.*

archscope has two parts:

1. A `torch.summary` for current models. It folds repeated layers into patterns such as `8 × [GatedDeltaNet ×3, Attention]`, labels each module by kind (attention, recurrent, MLP, norm, vision), and reads a 9B-parameter Hugging Face model in about 3 seconds without downloading its weights.
2. A local web app for robot policies. You type a task and the policy drives a robot in a simulator. For each step the page shows the camera frames the model saw, the text it wrote, the action it chose, where each gripper went, and how strongly each module responded. You can also take over: orbit the camera, jog the arms, move objects, then hand the scene back to the policy.

The app is not tied to one model or robot. A policy adapter declares what the model reads and emits, a robot adapter turns its actions into joint targets, and the app checks that the two match before it runs anything. Section 3 shows how to write a policy adapter.

Policies with adapters in this repository:

| Policy | What it is | Robot | Where |
|---|---|---|---|
| Ora | 9.4B vision-language-action model from Amazon FAR | two YAM arms in Isaac Sim | [`examples/ora_yam/`](examples/ora_yam/), and the Space |
| TinyVisuomotor | untrained conv+MLP, for trying the app | two planar arms drawn in numpy | `archscope demo` |
| Wave | scripted; reads depth and draws 3D tracks | two planar arms drawn in numpy | `archscope demo --policy archscope.policies.demo:Wave` |

## Quick start

None of these needs a GPU on your machine.

### In the browser

The [Hugging Face Space](https://huggingface.co/spaces/Ryukijano/archscope) runs one example policy, Ora, on ZeroGPU, and shows the architecture of any Hugging Face model.

### With Docker

```bash
docker build -t archscope https://github.com/Ryukijano/archscope.git
docker run --rm -p 8798:8798 archscope        # then open http://localhost:8798/
```

### With pip

Python 3.10 or newer:

```bash
pip install "archscope[hf] @ git+https://github.com/Ryukijano/archscope"
archscope demo --open                         # the app on a built-in robot drawn in numpy
archscope summary Qwen/Qwen3.5-9B --html qwen.html   # a model's structure, as a table and a file you can share
```

For the app alone, `pip install "archscope @ git+..."` installs only numpy and Pillow. Model summaries need torch and transformers, which `[hf]` adds. Newer architectures need a transformers version that knows them; Qwen3.5, for example, needs transformers 5.x.

## 1. Summarize a model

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

The model is built on PyTorch's meta device, so only `config.json` is fetched. Tied weights, such as an output head that shares the embedding matrix, are counted once. If one layer in a stack differs from the pattern, the summary says which one instead of hiding it. `--html file.html` also writes the clickable architecture view as a single file that opens in any browser, with no server. `archscope view <model> --open` serves the same view.

The same structure in the browser, here for the Ora example during one step. Repeated stacks are drawn as rows of layers, the full-attention layers are drawn in gold, and the shade of each module shows its output RMS on that step:

![The architecture view for Ora: embedding, 27 vision blocks, the patch merger, 32 language layers in eight groups of four, the final norm and the output head, with layer 16 open in the inspector](docs/architecture.png)

For a module you already have:

```python
import archscope
print(archscope.summary(model))
```

## 2. Try the app without a GPU or simulator

```bash
archscope demo                                          # http://127.0.0.1:8798/
```

This runs two planar arms drawn with numpy, driven by an untrained conv+MLP policy. The motion is meaningless, but the architecture view, the per-step activations and the controls all work. Without torch installed it uses a scripted numpy policy instead, and everything except the architecture view still works. The page is up in about a second either way.

![The demo: two planar arms and three blocks drawn top-down, the step list, the action chunk plot and the manual controls](docs/demo.png)

## 3. Bring your own model

A policy is a class with three methods. It can run in its own Python environment, which large models with pinned dependencies often need:

```python
from archscope.robot.interfaces import Policy
from archscope.robot.types import Box, Camera, PolicySpec, Turn

class MyPolicy(Policy):
    def describe(self):
        return PolicySpec(
            name="MyVLA", cameras=(Camera("front", 224, 224),),
            state_kind="joint_pos_7dof", state_dim=8,
            action_kind="joint_pos_7dof", action_dim=8, chunk_steps=10,
        )

    def reset(self): ...

    def act(self, images, state, prompt):
        chunk = ...  # (10, 8) array
        return Turn(kind="action", chunk=chunk, text="optional reasoning",
                    boxes=(Box("cup", (0.4, 0.3, 0.6, 0.5), camera="front"),))

    def module(self):
        return self.model  # optional: archscope then shows its architecture and activations
```

A policy that works in 3D, such as one that predicts where points in the scene will move, can ask for depth and draw its predictions:

```python
from archscope.robot.types import Camera, Tracks

Camera("front", 224, 224, depth=True)  # in describe(): this policy needs depth from "front"

def act(self, images, state, prompt, depth, geometry):
    # depth["front"]: float32 metres to the image plane, NaN where nothing was hit
    # geometry["front"]: intrinsics K and the camera's pose; geometry["front"].unproject(pixels, depths) gives world points
    points = ...  # (tracks, steps, 3) world coordinates in metres; step 0 is where each point is now
    return Turn(kind="action", chunk=chunk, tracks=(Tracks("object", points),))
```

The app draws each group of tracks on every camera frame and on the simulator view, and saves the full arrays and the depth images with the episode. Only policies that mark a camera `depth=True` are passed `depth` and `geometry`; the others are called with three arguments as above. The demo's `Wave` policy shows the whole path: `archscope demo --policy archscope.policies.demo:Wave`.

```bash
archscope policy my_policy.py:MyPolicy --port 8797                                      # in the model's environment
archscope serve --station tcp://127.0.0.1:8796 --policy tcp://127.0.0.1:8797  # in the robot's environment
```

The station, the policy and the simulator's stream can run on other machines. [docs/connectors.md](docs/connectors.md) specifies how the app links to them: the connector file, keys, and the handshake. The app's Connections panel edits the same file.

A **robot adapter** (`Embodiment` in [`archscope/robot/interfaces.py`](archscope/robot/interfaces.py)) maps joints to the policy's state and plans an action chunk into joint targets. It can also support jogging the grippers by hand. A **station** is a simulator behind the `Station` interface in the same file. `archscope.isaac.server` implements it for Isaac Sim, so for Isaac you supply only the scene. [docs/architecture.md](docs/architecture.md) shows how the pieces connect.

## 4. Worked example: Ora on two YAM arms in Isaac Sim

[`examples/ora_yam/`](examples/ora_yam/) runs [Ora](https://huggingface.co/Amazon-FAR/Ora-BF16), a 9.4B vision-language-action model, on a bimanual YAM station in Isaac Sim, using Ora's own kinematics. Each turn shows Ora's written plan or its five action tokens, the decoded gripper paths, and every module's activations. When the plan names an object, the box Ora gave is drawn on the camera frame:

![The three camera frames Ora read on its first turn, with "brown bottle" boxed on the overhead camera](docs/ora-cameras.png)

Once it is set up, `./run.sh up` starts the simulator, the model and the app together. See [its README](examples/ora_yam/README.md).

## 5. The Hugging Face Space

[`space/`](space/) is the ZeroGPU Space. It runs the Ora adapter, because a ZeroGPU Space holds one large model; another policy needs its own Space. `python space/build.py` assembles it in `dist/space` with this package and the Ora adapter. Run `python app.py` there to try it on your own GPU before uploading.

![The Space after an action turn: the three input frames, the action tokens and timings, and the planned gripper paths](docs/space.png)

On ZeroGPU an action turn takes about 3 s and a written plan about 10 s. The first turn after the Space starts takes 40–60 s while the kernels compile, so it asks for 90 s of GPU time; later turns ask for 30 s (act) or 45 s (plan).

## Security

- The web app, policy servers and station servers bind `127.0.0.1` unless you pass `--host`.
- Every link between processes starts with a challenge-response on a shared key, so the key itself is never sent. Traffic after that is not encrypted. [docs/connectors.md](docs/connectors.md) has the details.
- Messages between processes are JSON plus raw array bytes. Nothing is unpickled.
- The web app has no login. From another machine, changing its connections needs the app's key; everything else, including running the robot, does not. Only open it to networks you trust.

## Status

This is an early research tool.

| Tested on | Details |
|---|---|
| Hardware | DGX Spark (aarch64, GB10); Hugging Face ZeroGPU for the Space |
| Simulator | Isaac Sim 6.2 |
| Summaries | Qwen3.5-9B, Ora, SmolVLM2, Whisper, BERT, DINOv3; DETR needs `pip install timm` |
| CI | Unit tests, lint, types, and a demo episode with and without torch, on Python 3.10 and 3.12 (Linux x86) |

Known gaps in the Ora example:

- It needs an RTX GPU for Isaac Sim and about 20 GB of GPU memory for Ora.
- Ora runs slowly without the `flash-linear-attention` kernels: 5–10 s per action turn on GB10, against 0.5 s of generation on ZeroGPU with them.
- Whether Ora completes its task in Isaac has not been measured.

## License

Apache-2.0. This repository contains no model weights, simulator assets or NVIDIA code:

- Ora (Apache-2.0) is imported from your own checkout.
- The YAM robot description (i2rt, MIT) is generated locally by the example's export step.
- The optional Isaac Sim WebRTC viewer is NVIDIA's own sample, which you obtain separately.

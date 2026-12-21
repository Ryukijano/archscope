# xraybot

See inside a robot policy while it runs. Any [LeRobot](https://github.com/huggingface/lerobot) checkpoint runs in any LeRobot simulator with no code; any other PyTorch policy needs a small adapter.

![ACT driving LeRobot's ALOHA simulator: the scene, the camera frame ACT saw, its 14 action columns over the chunk, and the step that solved the task](https://raw.githubusercontent.com/Ryukijano/xraybot/main/docs/demo.png)

xraybot has two parts:

1. A `torch.summary` for current models. It folds repeated layers into patterns such as `8 × [GatedDeltaNet ×3, Attention]`, labels each module by kind (attention, recurrent, MLP, norm, vision), and reads a 9B-parameter Hugging Face model in about 3 seconds without downloading its weights.
2. A local web app for robot policies. You type a task and the policy drives a robot in a simulator. For each step the page shows the camera frames the model saw, the text it wrote, the action it chose, where each gripper went, whether the task was solved, and how strongly each module responded. You can also take over: orbit the camera, jog the arm, move objects, then hand the scene back to the policy.

The app is not tied to one model or robot. A policy adapter declares what the model reads and emits, a robot adapter turns its actions into what the simulator accepts, and the app checks that the two match before it runs anything.

What has been run through it:

| Policy | Robot and simulator | Result |
|---|---|---|
| [SmolVLA](https://huggingface.co/lerobot/smolvla_libero) (LeRobot) | Franka Panda in LIBERO-Object | 10/10 tasks solved; `lerobot-eval` also 10/10 |
| [ACT](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human) (LeRobot) | ALOHA, transfer cube | 7/10 episodes solved; `lerobot-eval` also 7/10 |
| [Ora](https://huggingface.co/Amazon-FAR/Ora-BF16) (own adapter) | two YAM arms in Isaac Sim | runs; task success not measured. See section 4 |

## Quick start

None of these needs a GPU on your machine: the default demo is ACT, which runs on a CPU.

### In the browser

The [Hugging Face Space](https://huggingface.co/spaces/Ryukijano/xraybot) runs one example policy, Ora, on ZeroGPU, and shows the architecture of any Hugging Face model.

### With Docker

```bash
docker build -t xraybot https://github.com/Ryukijano/xraybot.git
docker run --rm -p 8798:8798 xraybot        # then open http://localhost:8798/
```

### With pip

Python 3.12 or newer for LeRobot:

```bash
pip install "xraybot[lerobot,hf] @ git+https://github.com/Ryukijano/xraybot"
MUJOCO_GL=egl xraybot demo --open                  # ACT in LeRobot's ALOHA simulator; MUJOCO_GL=osmesa without a GPU
xraybot summary Qwen/Qwen3.5-9B --html qwen.html   # a model's structure, as a table and a file you can share
```

`[lerobot]` adds LeRobot with its ALOHA simulator and SmolVLA; `[libero]` adds LIBERO (Linux). Model summaries need torch and transformers, which `[hf]` adds; newer architectures need a transformers version that knows them (Qwen3.5 needs transformers 5.x). The app itself, without LeRobot, needs only numpy and Pillow and Python 3.10.

## 1. Summarize a model

```console
$ xraybot summary Qwen/Qwen3.5-9B --depth 2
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

The model is built on PyTorch's meta device, so only `config.json` is fetched. Tied weights, such as an output head that shares the embedding matrix, are counted once. If one layer in a stack differs from the pattern, the summary says which one instead of hiding it. `--html file.html` also writes the clickable architecture view as a single file that opens in any browser, with no server. `xraybot view <model> --open` serves the same view.

The same structure in the browser, here for the Ora example during one step. Repeated stacks are drawn as rows of layers, the full-attention layers are drawn in gold, and the shade of each module shows its output RMS on that step:

![The architecture view for Ora: embedding, 27 vision blocks, the patch merger, 32 language layers in eight groups of four, the final norm and the output head, with layer 16 open in the inspector](https://raw.githubusercontent.com/Ryukijano/xraybot/main/docs/architecture.png)

For a module you already have:

```python
import xraybot

print(xraybot.summary(model))
```

## 2. Run a LeRobot policy

```bash
xraybot demo                     # ACT in ALOHA, transfer cube: CPU is enough
xraybot demo libero              # SmolVLA in LIBERO-Object: wants a GPU; pip install "xraybot[libero]"
xraybot demo --policy HUB_ID --env ENV_TYPE --task TASK [--rename SIM=POLICY ...]   # any other pairing
```

Any LeRobot checkpoint loads by its Hub id, and any LeRobot simulator by its env type and task. xraybot builds both the way `lerobot-eval` does: the same processors, the simulator's own pre- and postprocessing, and the same seeds. `--rename` maps the simulator's camera names to the checkpoint's, as `lerobot-eval --rename_map` does.

One turn on the page is one refill of the policy's action queue: `select_action` is called `n_action_steps` times on one observation, which is exactly what `lerobot-eval` executes before the policy looks again. Policies that read an observation history (`n_obs_steps > 1`, such as Diffusion Policy) or ensemble a new chunk every step are refused with the reason instead of being run differently.

[`scripts/lerobot_parity.py`](https://github.com/Ryukijano/xraybot/blob/main/scripts/lerobot_parity.py) checks this claim for a checkpoint: it runs `lerobot-eval` and the same episodes through xraybot, compares the success counts, and checks that the first batch the policy receives is identical. The results in the table above come from it.

For the camera, jog and object controls, xraybot reaches into the simulator's MuJoCo model: LIBERO, ALOHA and Meta-World are supported. The view camera is MuJoCo's free camera, so moving it changes nothing the policy sees. Jogging is available where the actions are end-effector deltas (LIBERO).

To run the simulator and the policy in separate processes or on separate machines:

```bash
xraybot lerobot station libero --task libero_object --port 8796
xraybot lerobot policy lerobot/smolvla_libero --rename image=camera1 image2=camera2 --port 8797
xraybot serve --station tcp://127.0.0.1:8796 --policy tcp://127.0.0.1:8797
```

## 3. Bring your own model

A policy is a class with three methods. It can run in its own Python environment, which large models with pinned dependencies often need:

```python
from xraybot.robot.interfaces import Policy
from xraybot.robot.types import Box, Camera, PolicySpec, Turn


class MyPolicy(Policy):
    def describe(self):
        return PolicySpec(
            name="MyVLA",
            cameras=(Camera("front", 224, 224),),
            state_kind="joint_pos_7dof",
            state_dim=8,
            action_kind="joint_pos_7dof",
            action_dim=8,
            chunk_steps=10,
        )

    def reset(self): ...

    def act(self, images, state, prompt):
        chunk = ...  # (10, 8) array
        return Turn(
            kind="action",
            chunk=chunk,
            text="optional reasoning",
            boxes=(Box("cup", (0.4, 0.3, 0.6, 0.5), camera="front"),),
        )

    def module(self):
        return self.model  # optional: xraybot then shows its architecture and activations
```

A policy that works in 3D, such as one that predicts where points in the scene will move, can ask for depth and draw its predictions:

```python
from xraybot.robot.types import Camera, Tracks

Camera("front", 224, 224, depth=True)  # in describe(): this policy needs depth from "front"


def act(self, images, state, prompt, depth, geometry):
    # depth["front"]: float32 metres to the image plane, NaN where nothing was hit
    # geometry["front"]: intrinsics K and the camera's pose; geometry["front"].unproject(pixels, depths) gives world points
    points = ...  # (tracks, steps, 3) world coordinates in metres; step 0 is where each point is now
    return Turn(kind="action", chunk=chunk, tracks=(Tracks("object", points),))
```

The app draws each group of tracks on every camera frame and on the simulator view, and saves the full arrays and the depth images with the episode. Only policies that mark a camera `depth=True` are passed `depth` and `geometry`; the others are called with three arguments as above. The Isaac Sim station renders depth; LeRobot's simulators do not.

```bash
xraybot policy my_policy.py:MyPolicy --port 8797                                      # in the model's environment
xraybot serve --station tcp://127.0.0.1:8796 --policy tcp://127.0.0.1:8797  # in the robot's environment
```

The station, the policy and the simulator's stream can run on other machines. [docs/connectors.md](https://github.com/Ryukijano/xraybot/blob/main/docs/connectors.md) specifies how the app links to them: the connector file, keys, and the handshake. The app's Connections panel edits the same file.

A **robot adapter** (`Embodiment` in [`xraybot/robot/interfaces.py`](https://github.com/Ryukijano/xraybot/blob/main/xraybot/robot/interfaces.py)) maps joints to the policy's state and plans an action chunk into joint targets. It can also support jogging the grippers by hand. A **station** is a simulator behind the `Station` interface in the same file. `xraybot.isaac.server` implements it for Isaac Sim, so for Isaac you supply only the scene. [docs/architecture.md](https://github.com/Ryukijano/xraybot/blob/main/docs/architecture.md) shows how the pieces connect.

## 4. Worked example: Ora on two YAM arms in Isaac Sim

[`examples/ora_yam/`](https://github.com/Ryukijano/xraybot/tree/main/examples/ora_yam/) runs [Ora](https://huggingface.co/Amazon-FAR/Ora-BF16), a 9.4B vision-language-action model, on a bimanual YAM station in Isaac Sim, using Ora's own kinematics. Each turn shows Ora's written plan or its five action tokens, the decoded gripper paths, and every module's activations. When the plan names an object, the box Ora gave is drawn on the camera frame:

![The three camera frames Ora read on its first turn, with "brown bottle" boxed on the overhead camera](https://raw.githubusercontent.com/Ryukijano/xraybot/main/docs/ora-cameras.png)

Once it is set up, `./run.sh up` starts the simulator, the model and the app together. See [its README](https://github.com/Ryukijano/xraybot/blob/main/examples/ora_yam/README.md).

## 5. The Hugging Face Space

[`space/`](https://github.com/Ryukijano/xraybot/tree/main/space/) is the ZeroGPU Space. It runs the Ora adapter, because a ZeroGPU Space holds one large model; another policy needs its own Space. `python space/build.py` assembles it in `dist/space` with this package and the Ora adapter. Run `python app.py` there to try it on your own GPU before uploading.

![The Space after an action turn: the three input frames, the action tokens and timings, and the planned gripper paths](https://raw.githubusercontent.com/Ryukijano/xraybot/main/docs/space.png)

On ZeroGPU an action turn takes about 3 s and a written plan about 10 s. The first turn after the Space starts takes 40–60 s while the kernels compile, so it asks for 90 s of GPU time; later turns ask for 30 s (act) or 45 s (plan).

## Security

- The web app, policy servers and station servers bind `127.0.0.1` unless you pass `--host`.
- Every link between processes starts with a challenge-response on a shared key, so the key itself is never sent. Traffic after that is not encrypted. [docs/connectors.md](https://github.com/Ryukijano/xraybot/blob/main/docs/connectors.md) has the details.
- Messages between processes are JSON plus raw array bytes. Nothing is unpickled.
- The web app has no login. From another machine, changing its connections needs the app's key; everything else, including running the robot, does not. Only open it to networks you trust.

## Status

This is an early research tool.

| Tested on | Details |
|---|---|
| Hardware | DGX Spark (aarch64, GB10); Hugging Face ZeroGPU for the Space |
| Simulators | LeRobot 0.7.1 with LIBERO and ALOHA; Isaac Sim 6.2 |
| Summaries | Qwen3.5-9B, Ora, SmolVLM2, Whisper, BERT, DINOv3; DETR needs `pip install timm` |
| CI | Unit tests, lint and types on Python 3.10 and 3.12; ACT driving the ALOHA simulator through the app on a CPU (Linux x86) |

Known gaps in the Ora example:

- It needs an RTX GPU for Isaac Sim and about 20 GB of GPU memory for Ora.
- Ora runs slowly without the `flash-linear-attention` kernels: 5–10 s per action turn on GB10, against 0.5 s of generation on ZeroGPU with them.
- Whether Ora completes its task in Isaac has not been measured.

## License

Apache-2.0. This repository contains no model weights, simulator assets or NVIDIA code:

- LeRobot (Apache-2.0) and its simulators are installed from PyPI; checkpoints download from the Hugging Face Hub.
- Ora (Apache-2.0) is imported from your own checkout.
- The YAM robot description (i2rt, MIT) is generated locally by the example's export step.
- The optional Isaac Sim WebRTC viewer is NVIDIA's own sample, which you obtain separately.

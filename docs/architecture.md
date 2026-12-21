# How archscope fits together

Three processes, often in three Python environments:

```
 browser ──HTTP──▶ web app ──RPC──▶ policy      (torch, the model's own dependencies)
                     │
                     └──────RPC──▶ station     (a simulator, e.g. Isaac Sim's Python)
```

The web app owns the robot adapter, because the adapter needs both sides:
the joint positions from the station and the state and action conventions of the policy.

## Contracts

All of them are in `archscope/robot/`.

| File | Contents |
|---|---|
| `types.py` | Every value that crosses a process boundary: `PolicySpec`, `StationInfo`, `Observation`, `RobotState`, `Turn`, `Body`, `ArmPose`, `Box`, `CameraGeometry`, `Tracks`. Each validates itself on construction. |
| `interfaces.py` | `Policy` (what a model author writes), `Embodiment` (the robot adapter), `Station` (the simulator), and `PolicyService` (a hosted policy as the app sees it). `check_compatible` compares a policy's declared kinds and cameras with the robot's. |
| `policy_host.py` | `PolicyHost` wraps a `Policy`. It checks each turn against the spec and, for torch models, records architecture and activations. `RemotePolicy` reaches a host in another process. |
| `station.py` | `RemoteStation`: the `Station` interface over RPC. `OneThreadStation`: an in-process station whose calls all run on the thread that built it, for simulators that render with OpenGL or EGL. |
| `loop.py` | `Driver.step()`: observe, ask the policy, plan joint targets, play them. `Step.record()` is the JSON shape stored in `steps.jsonl` and shown on the page. |

## Depth, camera geometry and tracks

- A `Camera` with `depth=True` means, on a station, that it can render depth and, on a policy, that the policy needs it. `check_compatible` refuses a policy that needs depth from a camera the station cannot render it on.
- `Driver` asks the station for depth only from the cameras its policy marks, so policies that do not need depth cost the same as before. Isaac attaches its depth renderer to a camera the first time depth is asked for and keeps it attached.
- Depth is float32 metres from the image plane, NaN where nothing was hit.
- `CameraGeometry` gives `K`, the 3×3 intrinsics in pixels, and `world_from_camera`, a 4×4 pose with OpenCV camera axes: +X right, +Y down, +Z forward. Every observation carries it for every camera, because wrist cameras move. `Station.view_geometry()` gives the same for the simulator view.
- `Tracks(label, points)` holds `points` of shape (tracks, steps, 3) in world metres, with step 0 at the present.
- `loop.save` writes each step's depth as `.npy` (metres) and `.png` (shaded for people), and its tracks as `.npz` (in full) and `.json` (at most 256 tracks per group, which the page draws). The step record itself keeps only URLs, camera geometry and track counts, so polling `/api/state` stays small.
- The page projects tracks with the same formula as `CameraGeometry.project`, onto the camera frames of that step and onto the simulator view's current camera.

In-process and remote implementations are interchangeable:

- `LeRobotStation`, the Isaac station, `OneThreadStation` and `RemoteStation` all implement `Station`.
- `PolicyHost` and `RemotePolicy` both satisfy `PolicyService`.

## LeRobot

`archscope/lerobot/` runs LeRobot checkpoints in LeRobot simulators. LeRobot is imported only when a policy or station is built.

| File | Contents |
|---|---|
| `policy.py` | `LeRobotPolicy`: a checkpoint and its processors, loaded as `lerobot-eval` loads them. One turn calls `select_action` `n_action_steps` times on one observation. Checkpoints whose queue would make that differ from `lerobot-eval` are refused. |
| `station.py` | `LeRobotStation`: a simulator built with `make_env`, stepped through the environment's own pre- and postprocessors. Frames cross as 8-bit images. Success and episode end come back in `RobotState`. |
| `embodiment.py` | `LeRobotRobot`: actions pass through unchanged. Kinds name column counts, so `lerobot.state.8` meets `lerobot.state.8`. |
| `robots.py` | Per-simulator column names, how to hold still, and where the gripper is. No LeRobot import. |
| `mujoco_scene.py` | The free view camera, its `CameraGeometry`, and movable objects, through the simulator's MuJoCo model. |

`scripts/lerobot_parity.py` compares a checkpoint's success under archscope with `lerobot-eval` on the same seeds. The test suite's `tests/fake_station.py` and `tests/fake_policies.py` are fixtures for driving the app without a simulator. They are not shipped.

## Transport

`archscope/rpc.py` carries a method name and keyword arguments, and returns a result or an error.

- Framing: each frame is a length-prefixed JSON header, followed by raw buffers for numpy arrays and bytes. Dataclasses travel as dicts of their fields, and `types.from_wire` rebuilds them.
- Threaded server: `serve_threaded` runs one thread per client. It serves the policy.
- Polled server: `serve_polled` answers every client from the calling thread. Isaac Sim needs this because Kit must own its thread. Between requests it calls the station's `idle()`.
- Handshake and addresses: [connectors.md](connectors.md). `connectors.py` reads connector files and keys; `web/links.py` opens them into the app's station, policy and stream.

## Web app

`archscope/web/` has three layers:

- `server.py`: HTTP only. It holds the route table and maps errors to status codes: 400 for bad input, 403 when another machine changes connections without the app's key, 404 for an unknown resource, 409 for an action not allowed in the current state, 503 when the station or policy fails, 500 for a bug.
- `app.py`: what the app can do, with no HTTP: run an episode, report the robot state, jog, move objects.
- `episode.py`: the state machine for the one episode that can run at a time.

The page under `static/` has no build step. Its ES modules:

- `steps.js`: the step list, the step detail and the camera frames
- `scene.js`: the simulator view and the manual controls
- `architecture.js`: the model structure and the activation colours
- `overlay.js`: projecting and drawing 3D tracks over camera images
- `connections.js`: the Connections panel
- `main.js`: wiring

## Model structure

These need only a module, not a running robot:

- `tree.py`: builds the module tree, labels each module's kind, and folds repeated stacks. A stack with a few odd layers is still folded, and the odd layers are listed. Tied weights are counted once in the total.
- `record.py`: forward hooks that record call order, tensor shapes and peak output RMS.
- `summary.py`: the terminal table.
- `graph.py`: the payload the page draws.

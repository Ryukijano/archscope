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
| `types.py` | Every value that crosses a process boundary: `PolicySpec`, `StationInfo`, `Observation`, `RobotState`, `Turn`, `Body`, `ArmPose`, `Box`. Each validates itself on construction. |
| `interfaces.py` | `Policy` (what a model author writes), `Embodiment` (the robot adapter), `Station` (the simulator), and `PolicyService` (a hosted policy as the app sees it). `check_compatible` compares a policy's declared kinds and cameras with the robot's. |
| `policy_host.py` | `PolicyHost` wraps a `Policy`. It checks each turn against the spec and, for torch models, records architecture and activations. `RemotePolicy` reaches a host in another process. |
| `station.py` | `RemoteStation`: the `Station` interface over RPC. |
| `loop.py` | `Driver.step()`: observe, ask the policy, plan joint targets, play them. `Step.record()` is the JSON shape stored in `steps.jsonl` and shown on the page. |

In-process and remote implementations are interchangeable:

- `FakeStation` and `RemoteStation` both implement `Station`.
- `PolicyHost` and `RemotePolicy` both satisfy `PolicyService`.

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
- `connections.js`: the Connections panel
- `main.js`: wiring

## Model structure

These need only a module, not a running robot:

- `tree.py`: builds the module tree, labels each module's kind, and folds repeated stacks. A stack with a few odd layers is still folded, and the odd layers are listed. Tied weights are counted once in the total.
- `record.py`: forward hooks that record call order, tensor shapes and peak output RMS.
- `summary.py`: the terminal table.
- `graph.py`: the payload the page draws.

"""Test fixtures: two policies for the fake station's planar arms. They are not shipped with archscope.

``Wave`` needs only numpy. It reads the overhead camera's depth, finds the blocks in it, and reports them and each
gripper's planned path as tracks, the outputs a point-tracking policy would give. ``TinyVisuomotor`` is an untrained
torch network
(camera -> conv encoder, state -> MLP, fused -> joint-delta chunk), there to
show archscope explaining a model that is not a language model.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from archscope.robot.interfaces import Policy
from archscope.robot.types import CameraGeometry, PolicySpec, Tracks, Turn
from tests.fake_station import ARM_HEIGHT_M, BASES, CAMERA, CAMERA_HEIGHT_M, tip

BLOCK_POINTS = 150


class Wave(Policy):
    def __init__(self) -> None:
        self.t = 0

    def describe(self) -> PolicySpec:
        return PolicySpec(
            name="Wave",
            cameras=(CAMERA,),
            state_kind="joint_pos_planar8",
            state_dim=8,
            action_kind="joint_pos_planar8",
            action_dim=8,
            chunk_steps=10,
            runtime="numpy",
            backbone="none (scripted)",
            action_meaning="absolute joint targets: per arm shoulder, elbow, wrist (rad), gripper 0..1",
            turns={
                "action": "a scripted wave; tracks show the blocks found in depth and each gripper's planned path",
                "text": "says hello",
                "done": "stops after 30 chunks",
            },
        )

    def reset(self) -> None:
        self.t = 0

    def act(self, images, state, prompt, depth=None, geometry=None):
        self.t += 1
        if self.t == 1:
            return Turn(kind="text", text=f"Hello. I ignore the task ({prompt!r}) and wave both arms.")
        if self.t > 30:
            return Turn(kind="done", text="done waving")
        steps = np.arange(10)[:, None] / 10 + self.t
        chunk = np.repeat(np.asarray(state, np.float64)[None], 10, 0)
        chunk[:, 0] = 0.5 + 0.4 * np.sin(steps[:, 0])
        chunk[:, 4] = -0.5 - 0.4 * np.sin(steps[:, 0])
        chunk[:, 3] = chunk[:, 7] = 0.5 + 0.5 * np.cos(steps[:, 0])
        tracks = [self._gripper_paths(np.asarray(state, np.float64), chunk)]
        if depth and geometry and CAMERA.key in depth:
            tracks.append(self._blocks(depth[CAMERA.key], geometry[CAMERA.key]))
        return Turn(kind="action", chunk=chunk, tokens=(f"t{self.t}",), tracks=tuple(tracks))

    @staticmethod
    def _gripper_paths(state: np.ndarray, chunk: np.ndarray) -> Tracks:
        """Each gripper now and after every step of the chunk (absolute joint targets), at gripper height."""
        paths = []
        for i, base in enumerate(BASES.values()):
            rows = [state[i * 4 : i * 4 + 3], *chunk[:, i * 4 : i * 4 + 3]]
            paths.append([[*tip(base, q), ARM_HEIGHT_M] for q in rows])
        return Tracks("gripper", np.array(paths))

    @staticmethod
    def _blocks(depth: np.ndarray, geometry: CameraGeometry) -> Tracks:
        """Pixels that stand 3 cm or more above the table, lifted to world points: one-step tracks."""
        v, u = np.nonzero(depth < CAMERA_HEIGHT_M - 0.03)
        if len(u) > BLOCK_POINTS:
            keep = np.linspace(0, len(u) - 1, BLOCK_POINTS).round().astype(int)
            u, v = u[keep], v[keep]
        points = geometry.unproject(np.stack([u + 0.5, v + 0.5], -1), depth[v, u])
        return Tracks("above the table", points.reshape(-1, 1, 3))


class TinyVisuomotor(Policy):
    """Random weights (seeded): motion is meaningless, the architecture and activations are real."""

    def __init__(self, seed: int = 0) -> None:
        import torch
        from torch import nn

        torch.manual_seed(seed)

        class Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision = nn.Sequential(
                    nn.Conv2d(3, 16, 5, stride=4),
                    nn.GELU(),
                    nn.Conv2d(16, 32, 3, stride=2),
                    nn.GELU(),
                    nn.AdaptiveAvgPool2d(4),
                    nn.Flatten(),
                    nn.Linear(512, 128),
                )
                self.state_encoder = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 128))
                self.blocks = nn.ModuleList(
                    [nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU()) for _ in range(4)]
                )
                self.action_head = nn.Linear(256, 8 * 10)

            def forward(self, image, state):
                x = torch.cat([self.vision(image), self.state_encoder(state)], -1)
                for block in self.blocks:
                    x = x + block(x)
                return torch.tanh(self.action_head(x)).view(-1, 10, 8)

        self.torch = torch
        self.net = Net().eval()

    def describe(self) -> PolicySpec:
        return PolicySpec(
            name="TinyVisuomotor",
            cameras=(dataclasses.replace(CAMERA, depth=False),),
            state_kind="joint_pos_planar8",
            state_dim=8,
            action_kind="joint_delta_planar8",
            action_dim=8,
            chunk_steps=10,
            runtime="PyTorch CPU",
            backbone="conv encoder + MLP (untrained)",
            action_meaning="per-step joint changes (rad) and gripper changes, per arm",
        )

    def module(self):
        return self.net

    def act(self, images, state, prompt):
        torch = self.torch
        with torch.inference_mode():
            img = torch.from_numpy(np.array(images[CAMERA.key])).permute(2, 0, 1)[None].float() / 255
            out = self.net(img, torch.from_numpy(np.asarray(state, np.float32))[None])[0].numpy()
        return Turn(kind="action", chunk=out * 0.03)

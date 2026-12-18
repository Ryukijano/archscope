"""Two demo policies for the fake station's planar arms.

``Wave`` needs only numpy. ``TinyVisuomotor`` is an untrained torch network
(camera -> conv encoder, state -> MLP, fused -> joint-delta chunk), there to
show archscope explaining a model that is not a language model.
"""

from __future__ import annotations

import numpy as np

from archscope.robot.interfaces import Policy

CAMERA = {"key": "top", "height": 240, "width": 320}


class Wave(Policy):
    def __init__(self) -> None:
        self.t = 0

    def describe(self) -> dict:
        return {"name": "Wave", "runtime": "numpy", "backbone": "none (scripted)",
                "inputs": {"cameras": [CAMERA], "state": {"kind": "joint_pos_planar8", "dim": 8}},
                "action": {"kind": "joint_pos_planar8", "dim": 8, "chunk_steps": 10,
                           "meaning": "absolute joint targets: per arm shoulder, elbow, wrist (rad), gripper 0..1"},
                "turns": {"action": "a scripted wave", "text": "says hello", "done": "stops after 30 chunks"}}

    def reset(self) -> None:
        self.t = 0

    def act(self, images, state, prompt):
        self.t += 1
        if self.t == 1:
            return {"turn": "text", "text": f"Hello. I ignore the task ({prompt!r}) and wave both arms."}
        if self.t > 30:
            return {"turn": "done", "text": "done waving"}
        steps = np.arange(10)[:, None] / 10 + self.t
        chunk = np.repeat(np.asarray(state, np.float64)[None], 10, 0)
        chunk[:, 0] = 0.5 + 0.4 * np.sin(steps[:, 0])
        chunk[:, 4] = -0.5 - 0.4 * np.sin(steps[:, 0])
        chunk[:, 3] = chunk[:, 7] = 0.5 + 0.5 * np.cos(steps[:, 0])
        return {"turn": "action", "chunk": chunk, "tokens": [f"t{self.t}"]}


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
                    nn.Conv2d(3, 16, 5, stride=4), nn.GELU(), nn.Conv2d(16, 32, 3, stride=2), nn.GELU(),
                    nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(512, 128))
                self.state_encoder = nn.Sequential(nn.Linear(8, 64), nn.GELU(), nn.Linear(64, 128))
                self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256), nn.GELU()) for _ in range(4)])
                self.action_head = nn.Linear(256, 8 * 10)

            def forward(self, image, state):
                x = torch.cat([self.vision(image), self.state_encoder(state)], -1)
                for block in self.blocks:
                    x = x + block(x)
                return torch.tanh(self.action_head(x)).view(-1, 10, 8)

        self.torch = torch
        self.net = Net().eval()

    def describe(self) -> dict:
        return {"name": "TinyVisuomotor", "runtime": "PyTorch CPU", "backbone": "conv encoder + MLP (untrained)",
                "inputs": {"cameras": [CAMERA], "state": {"kind": "joint_pos_planar8", "dim": 8}},
                "action": {"kind": "joint_delta_planar8", "dim": 8, "chunk_steps": 10,
                           "meaning": "per-step joint changes (rad), gripper changes, per arm"}}

    def module(self):
        return self.net

    def act(self, images, state, prompt):
        torch = self.torch
        with torch.inference_mode():
            img = torch.from_numpy(np.array(images["top"])).permute(2, 0, 1)[None].float() / 255
            out = self.net(img, torch.from_numpy(np.asarray(state, np.float32))[None])[0].numpy()
        return {"turn": "action", "chunk": out * 0.03}

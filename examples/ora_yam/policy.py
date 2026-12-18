"""Ora (Amazon FAR's vision-language-action model) as an archscope policy.

Ora's own input lowering, turn protocol and action decoder, run in plain PyTorch.
Needs Ora's repository on the path and transformers with Qwen3.5 support
(``run.sh policy`` sets both); the checkpoint comes from ``ORA_CHECKPOINT``
or the Hugging Face cache (``Amazon-FAR/Ora-BF16``).

The served Ora path is TensorRT-LLM; this is the same checkpoint and the same
tokenization through Hugging Face ``generate``, so every step can also be
hooked and explained. A turn starts with exactly one of three tokens:

- ``<think>``: Ora writes text and stops at ``<|im_end|>`` (bounded).
- the first action slot: exactly five FSQ tokens follow, each constrained to its slot.
- ``<|robot_task_done|>``: the episode is over.

Decoding is greedy (the abc-sim preset uses text T=0 and action T=0.05, top-k 25;
greedy keeps every step reproducible for replay).
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ora.data.norm_stats import NormStatsRegistry
from ora.data.types import BaseObservation
from ora.inference.checkpoint import native_config
from ora.utils.class_path import resolve_class

from archscope.robot.interfaces import Policy


def checkpoint() -> Path:
    if os.environ.get("ORA_CHECKPOINT"):
        return Path(os.environ["ORA_CHECKPOINT"])
    from huggingface_hub import snapshot_download

    return Path(snapshot_download("Amazon-FAR/Ora-BF16"))


EMBODIMENT = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"  # scripts/export/serve_trt.sh
CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
CAMERA_HW = (450, 600)  # ora/playground/presets.py abc-sim camera_shapes
POLICY_NAME = "Ora"
STATE_KIND = "yam_bimanual_eef_rot6d_20"  # must match examples/ora_yam/embodiment.py
BOX = re.compile(r"\{[^{}]*\"bbox_2d\"[^{}]*\}")
MAX_TEXT_TOKENS = 256
HISTORY_TURNS = 4  # prior (observation, reply) pairs kept in context; each observation is ~800 image tokens


def load_cfg(ckpt: Path):
    """The checkpoint's native Qwen3.5 action config, as Ora's TensorRT server loads it."""
    hf_config = json.loads((ckpt / "config.json").read_text())
    metadata, filename = native_config(hf_config)
    raw = json.loads((ckpt / metadata["path"]).read_text())
    cfg_cls = resolve_class(raw["class_path"])
    raw = cfg_cls.resolve_checkpoint_artifacts(ckpt, copy.deepcopy(raw))
    raw["pretrained"] = None
    if "pretrained_backbone" in cfg_cls.model_fields:
        raw["pretrained_backbone"] = None
    return cfg_cls.model_validate(raw)


class _CpuAnchor(torch.nn.Module):
    """Stands in for the model when only building inputs (the adapter reads ``.device`` from parameters)."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.empty(()), requires_grad=False)


class TurnProtocol:
    """Legal first tokens and the fixed five-slot action schedule (ora/inference/trtllm/turn_protocol.py)."""

    def __init__(self, adapter) -> None:
        tok = adapter.processor.tokenizer
        self.think = tok.encode("<think>", add_special_tokens=False)[0]
        self.im_end = tok.encode("<|im_end|>", add_special_tokens=False)[0]
        vocab = tok.get_vocab()
        self.task_done = vocab.get("<|robot_task_done|>")
        schedule = adapter._action_tokenizer.generation_schedule(adapter._base_tokenizer_len, self.im_end, adapter.cfg.max_action_steps)
        if schedule.cyclic or schedule.emits_stop:
            raise ValueError("expected Ora's fixed five-slot action schedule")
        self.slots = [torch.tensor(s) for s in schedule.allowed_ids_per_slot]
        self.slot0 = set(schedule.allowed_ids_per_slot[0])
        first = [self.think, *schedule.allowed_ids_per_slot[0]] + ([self.task_done] if self.task_done is not None else [])
        self.first = torch.tensor(first)

    def route(self, first_token: int) -> str:
        if first_token in self.slot0:
            return "action"
        if first_token == self.task_done:
            return "done"
        if first_token == self.think:
            return "text"
        raise ValueError(f"token {first_token} is not a legal turn start")


class _Constrain:
    """LogitsProcessor: mask everything but the legal tokens for this position of the turn."""

    def __init__(self, protocol: TurnProtocol, prompt_len: int) -> None:
        self.p, self.prompt_len = protocol, prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        n = input_ids.shape[1] - self.prompt_len
        allowed = None
        if n == 0:
            allowed = self.p.first
        elif int(input_ids[0, self.prompt_len]) in self.p.slot0 and n < len(self.p.slots):
            allowed = self.p.slots[n]
        if allowed is None:
            return scores
        mask = torch.full_like(scores, float("-inf"))
        mask[:, allowed.to(scores.device)] = 0.0
        return scores + mask


class _Stop:
    """StoppingCriteria: five action tokens, task-done, or the text stop token."""

    def __init__(self, protocol: TurnProtocol, prompt_len: int) -> None:
        self.p, self.prompt_len = protocol, prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs) -> torch.BoolTensor:
        gen = input_ids[0, self.prompt_len :]
        if len(gen) == 0:
            done = False
        else:
            route = self.p.route(int(gen[0]))
            if route == "action":
                done = len(gen) >= len(self.p.slots)
            elif route == "done":
                done = True
            else:
                done = int(gen[-1]) in (self.p.im_end, self.p.task_done) and len(gen) > 1
        return torch.tensor([done], device=input_ids.device)


class OraPolicy(Policy):
    def __init__(self, ckpt: Path | None = None, *, device: str = "cuda", load_model: bool = True) -> None:
        ckpt = Path(ckpt) if ckpt else checkpoint()
        self.ckpt = ckpt
        self.cfg = load_cfg(ckpt)
        self.adapter = self.cfg.adapter_cls(self.cfg)
        self.norm = NormStatsRegistry.from_json(str(ckpt / "norm_stats.json")).get(EMBODIMENT)
        self.protocol = TurnProtocol(self.adapter)
        self.model = None
        if load_model:
            from transformers import Qwen3_5ForConditionalGeneration

            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                ckpt, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
            ).eval().to(device)
        self.anchor = self.model if self.model is not None else _CpuAnchor()
        self.history: list = []  # alternating user / assistant Messages for this episode

    def module(self):
        return self.model

    def describe(self) -> dict:
        """What this policy is, read from its own checkpoint, for any client to display."""
        hf = json.loads((self.ckpt / "config.json").read_text())
        n_tokens = len(self.protocol.slots)
        horizon = int(getattr(self.cfg, "action_horizon", n_tokens) or n_tokens)
        return {
            "name": POLICY_NAME,
            "checkpoint": self.ckpt.name,
            "backbone": hf.get("architectures", ["?"])[0],
            "parameters": int(sum(p.numel() for p in self.model.parameters())) if self.model is not None else None,
            "runtime": "PyTorch BF16 via Hugging Face generate (greedy)",
            "inputs": {"cameras": [{"key": k, "height": CAMERA_HW[0], "width": CAMERA_HW[1]} for k in CAMERA_KEYS],
                       "state": {"kind": STATE_KIND, "dim": 20}, "history_turns": HISTORY_TURNS},
            "action": {
                "kind": f"{STATE_KIND}_chunk_relative",
                "paths": [{"name": "left gripper", "x": 0, "y": 1}, {"name": "right gripper", "x": 10, "y": 11}],
                "tokens_per_chunk": n_tokens,
                "chunk_steps": horizon,
                "dim": 20,
                "vocabulary": int(self.adapter._action_tokenizer.vocab_size),
                "meaning": "per arm: position change (3), rotation change (6), gripper (1), relative to the pose when the chunk was chosen",
            },
            "turns": {
                "action": f"{n_tokens} action tokens, decoded into a {horizon}-step chunk",
                "text": "writes its reasoning before acting",
                "done": "signals the task is finished",
            },
        }

    def reset(self) -> None:
        """Start a new episode: the next observation carries the task prompt again."""
        self.history = []

    def user_turn(self, images: dict[str, np.ndarray], state: np.ndarray, prompt: str | None):
        """Ora's training-format user turn: ``<cam>: <image>`` per camera, the state, then the task (first turn only)."""
        from ora.data.types import ImageContent, Message, RobotStateContent, TextContent

        content = []
        for key in CAMERA_KEYS:
            image = Image.fromarray(images[key])
            if image.size != (CAMERA_HW[1], CAMERA_HW[0]):
                image = image.resize((CAMERA_HW[1], CAMERA_HW[0]), Image.BILINEAR)
            content.append(TextContent(type="text", text=f"{key}: "))
            content.append(ImageContent(type="image", image=image, key=key))
        content.append(RobotStateContent(type="robot_state", state=torch.tensor(np.asarray(state, np.float32)), stats=self.norm.state))
        if prompt:
            content.append(TextContent(type="text", text=prompt))
        return Message(role="user", content=content)

    def prepare(self, images, state, prompt) -> tuple[dict, int, object]:
        """Model inputs for this observation after the kept history. Returns (inputs, prompt_len, user message)."""
        first = not self.history
        user = self.user_turn(images, state, prompt if first else None)
        keep = self.history[-2 * HISTORY_TURNS :]
        if keep and not any(c.get("type") == "text" and prompt and c.get("text") == prompt for c in keep[0]["content"]):
            # the task prompt must survive trimming: re-attach it to the oldest kept observation
            from ora.data.types import TextContent

            keep = [{**keep[0], "content": [*keep[0]["content"], TextContent(type="text", text=prompt)]}, *keep[1:]]
        obs = BaseObservation(kind="vla", messages=[*keep, user], embodiment_id=EMBODIMENT)
        obs.metadata["enable_thinking"] = True
        model_input, prompt_len = self.adapter._prepare_decode_inputs(obs, self.anchor, enable_thinking=True, is_action_generation=True)
        return model_input, prompt_len, user

    def describe_input(self, model_input: dict) -> dict:
        """Counts for the token ribbon: how much of the input is each camera, the state, and the text."""
        ids = model_input["input_ids"][0]
        mm = model_input["mm_token_type_ids"][0]
        return {
            "prompt_tokens": int(ids.numel()),
            "image_tokens": int((mm != 0).sum()),
            "text_tokens": int((mm == 0).sum()),
            "image_grid_thw": model_input["image_grid_thw"].tolist() if model_input.get("image_grid_thw") is not None else None,
        }

    @torch.inference_mode()
    def act(self, images, state, prompt) -> dict:
        if self.model is None:
            raise RuntimeError("policy was built without the model")
        from transformers import LogitsProcessorList, StoppingCriteriaList

        t0 = time.perf_counter()
        model_input, prompt_len, user = self.prepare(images, state, prompt)
        t1 = time.perf_counter()
        out = self.model.generate(
            **model_input,
            max_new_tokens=MAX_TEXT_TOKENS,
            do_sample=False,
            logits_processor=LogitsProcessorList([_Constrain(self.protocol, prompt_len)]),
            stopping_criteria=StoppingCriteriaList([_Stop(self.protocol, prompt_len)]),
        )
        t2 = time.perf_counter()
        gen = out[0, prompt_len:].tolist()
        route = self.protocol.route(gen[0])
        from ora.data.types import Message, TextContent

        result = {"turn": route, "input": {**self.describe_input(model_input), "earlier turns": len(self.history) // 2}}
        if route == "action":
            ids = gen[: len(self.protocol.slots)]
            action, token_text = self.adapter._finalize_action(ids, self.norm.action, True)
            result.update(chunk=action.actions.float().cpu().numpy().astype(np.float32), tokens=[str(i) for i in ids])
            reply = token_text
        else:
            text = self.adapter.processor.tokenizer.decode(gen, skip_special_tokens=False)
            reply = text.replace("<|im_end|>", "").replace("<|robot_task_done|>", "")
            result.update(chunk=None, text=reply.replace("<think>", "").replace("</think>", "").strip(), boxes=self.boxes(reply))
        # the acted turn joins the context verbatim, as Ora's multi-turn driver does
        self.history += [user, Message(role="assistant", content=[TextContent(type="text", text=reply)])]
        result["timings"] = {"prepare_ms": (t1 - t0) * 1e3, "generate_ms": (t2 - t1) * 1e3}
        return result

    @staticmethod
    def boxes(text: str) -> list[dict]:
        """Ora grounds objects as ``{"bbox_2d": [x0, y0, x1, y1], "label": ...}`` in 0..1000 image coordinates."""
        out = []
        for match in BOX.finditer(text):
            try:
                box = json.loads(match.group(0))
                out.append({"camera": box.get("camera"), "label": box.get("label", ""), "box": [v / 1000 for v in box["bbox_2d"]]})
            except (ValueError, KeyError, TypeError):
                continue  # a reply cut off mid-box
        return out

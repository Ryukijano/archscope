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
from ora.data.norm_stats import NormStatsRegistry
from ora.data.types import BaseObservation
from ora.inference.checkpoint import native_config
from ora.utils.class_path import resolve_class
from PIL import Image

from archscope.robot.interfaces import Policy
from archscope.robot.types import Box, Camera, Path2D, PolicySpec, Turn

CHECKPOINT_REPO = "Amazon-FAR/Ora-BF16"
CHECKPOINT_REVISION = "88b958391af7f29bcbbd166727d104d45391b713"  # the revision Ora's code pins as of c7198cb


def checkpoint() -> Path:
    """``ORA_CHECKPOINT`` (a local folder), else the pinned Hub revision (``ORA_REVISION`` overrides the pin).

    The download goes to a plain folder, not the Hub cache: the cache links files to shared blobs, and Ora
    refuses a symlinked action tokenizer.
    """
    if os.environ.get("ORA_CHECKPOINT"):
        return Path(os.environ["ORA_CHECKPOINT"])
    from huggingface_hub import snapshot_download

    revision = os.environ.get("ORA_REVISION", CHECKPOINT_REVISION)
    folder = Path.home() / ".cache" / "archscope" / f"Ora-BF16-{revision[:12]}"
    return Path(snapshot_download(CHECKPOINT_REPO, revision=revision, local_dir=folder))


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
    metadata, _ = native_config(hf_config)
    raw = json.loads((ckpt / metadata["path"]).read_text())
    cfg_cls = resolve_class(raw["class_path"])
    raw = cfg_cls.resolve_checkpoint_artifacts(ckpt, copy.deepcopy(raw))
    raw["pretrained"] = None
    if "pretrained_backbone" in cfg_cls.model_fields:
        raw["pretrained_backbone"] = None
    return cfg_cls.model_validate(raw)


class TurnProtocol:
    """Legal first tokens and the fixed five-slot action schedule (ora/inference/trtllm/turn_protocol.py)."""

    def __init__(self, adapter) -> None:
        tok = adapter.processor.tokenizer
        self.think = tok.encode("<think>", add_special_tokens=False)[0]
        self.im_end = tok.encode("<|im_end|>", add_special_tokens=False)[0]
        vocab = tok.get_vocab()
        self.task_done = vocab.get("<|robot_task_done|>")
        schedule = adapter._action_tokenizer.generation_schedule(
            adapter._base_tokenizer_len, self.im_end, adapter.cfg.max_action_steps
        )
        if schedule.cyclic or schedule.emits_stop:
            raise ValueError("expected Ora's fixed five-slot action schedule")
        self.slots = [torch.tensor(s) for s in schedule.allowed_ids_per_slot]
        self.slot0 = set(schedule.allowed_ids_per_slot[0])
        first = [self.think, *schedule.allowed_ids_per_slot[0]] + (
            [self.task_done] if self.task_done is not None else []
        )
        self.first = torch.tensor(first)
        self.first_by_kind = {"action": self.slots[0], "text": torch.tensor([self.think])}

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

    def __init__(self, protocol: TurnProtocol, prompt_len: int, first: torch.Tensor) -> None:
        self.p, self.prompt_len, self.first = protocol, prompt_len, first

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        n = input_ids.shape[1] - self.prompt_len
        allowed = None
        if n == 0:
            allowed = self.first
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
    def __init__(self, ckpt: Path | None = None, device: str = "cuda") -> None:
        from transformers import Qwen3_5ForConditionalGeneration

        self.ckpt = Path(ckpt) if ckpt else checkpoint()
        self.cfg = load_cfg(self.ckpt)
        self.adapter = self.cfg.adapter_cls(self.cfg)
        self.norm = NormStatsRegistry.from_json(str(self.ckpt / "norm_stats.json")).get(EMBODIMENT)
        self.protocol = TurnProtocol(self.adapter)
        self.model = (
            Qwen3_5ForConditionalGeneration.from_pretrained(
                self.ckpt, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True
            )
            .eval()
            .to(device)
        )
        self.history: list = []  # alternating user and assistant messages of this episode

    def module(self):
        return self.model

    def describe(self) -> PolicySpec:
        """Read from the checkpoint itself."""
        config = json.loads((self.ckpt / "config.json").read_text())
        n_tokens = len(self.protocol.slots)
        horizon = int(getattr(self.cfg, "action_horizon", n_tokens) or n_tokens)
        return PolicySpec(
            name=POLICY_NAME,
            cameras=tuple(Camera(key=k, height=CAMERA_HW[0], width=CAMERA_HW[1]) for k in CAMERA_KEYS),
            state_kind=STATE_KIND,
            state_dim=20,
            action_kind=f"{STATE_KIND}_chunk_relative",
            action_dim=20,
            chunk_steps=horizon,
            runtime="PyTorch BF16, Hugging Face generate (greedy)",
            backbone=config.get("architectures", ["?"])[0],
            action_meaning=(
                "per arm: position change (3), rotation change (6) and gripper (1), "
                "relative to the pose when the chunk was chosen"
            ),
            paths=(Path2D("left gripper", 0, 1), Path2D("right gripper", 10, 11)),
            turns={
                "action": f"{n_tokens} action tokens, decoded into a {horizon}-step chunk",
                "text": "writes its reasoning before acting",
                "done": "signals the task is finished",
            },
        )

    def reset(self) -> None:
        """Start a new episode: the next observation carries the task prompt again."""
        self.history = []

    def user_turn(self, images: dict[str, np.ndarray], state: np.ndarray, prompt: str | None):
        """Ora's training-format user turn: ``<cam>: <image>`` per camera, the state, then the task (first turn)."""
        from ora.data.types import ImageContent, Message, RobotStateContent, TextContent

        content = []
        for key in CAMERA_KEYS:
            image = Image.fromarray(images[key])
            if image.size != (CAMERA_HW[1], CAMERA_HW[0]):
                image = image.resize((CAMERA_HW[1], CAMERA_HW[0]), Image.BILINEAR)
            content.append(TextContent(type="text", text=f"{key}: "))
            content.append(ImageContent(type="image", image=image, key=key))
        content.append(
            RobotStateContent(
                type="robot_state", state=torch.tensor(np.asarray(state, np.float32)), stats=self.norm.state
            )
        )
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
        model_input, prompt_len = self.adapter._prepare_decode_inputs(
            obs, self.model, enable_thinking=True, is_action_generation=True
        )
        return model_input, prompt_len, user

    @staticmethod
    def input_counts(model_input: dict) -> dict[str, int]:
        ids = model_input["input_ids"][0]
        modality = model_input["mm_token_type_ids"][0]
        return {
            "prompt_tokens": int(ids.numel()),
            "image_tokens": int((modality != 0).sum()),
            "text_tokens": int((modality == 0).sum()),
        }

    @torch.inference_mode()
    def act(self, images, state, prompt, kind: str | None = None) -> Turn:
        """One turn. ``kind`` ("action" or "text") forces the turn type; by default Ora chooses."""
        from ora.data.types import Message, TextContent
        from transformers import LogitsProcessorList, StoppingCriteriaList

        first = self.protocol.first if kind is None else self.protocol.first_by_kind[kind]
        started = time.perf_counter()
        model_input, prompt_len, user = self.prepare(images, state, prompt)
        prepared = time.perf_counter()
        out = self.model.generate(
            **model_input,
            max_new_tokens=MAX_TEXT_TOKENS,
            do_sample=False,
            logits_processor=LogitsProcessorList([_Constrain(self.protocol, prompt_len, first)]),
            stopping_criteria=StoppingCriteriaList([_Stop(self.protocol, prompt_len)]),
        )
        generated = time.perf_counter()
        ids = out[0, prompt_len:].tolist()
        kind = self.protocol.route(ids[0])
        inputs = {**self.input_counts(model_input), "earlier_turns": len(self.history) // 2}
        timings = {"prepare_ms": (prepared - started) * 1e3, "generate_ms": (generated - prepared) * 1e3}
        if kind == "action":
            ids = ids[: len(self.protocol.slots)]
            action, reply = self.adapter._finalize_action(ids, self.norm.action, True)
            turn = Turn(
                kind="action",
                chunk=action.actions.float().cpu().numpy(),
                tokens=tuple(str(i) for i in ids),
                inputs=inputs,
                timings=timings,
            )
        else:
            reply = self.adapter.processor.tokenizer.decode(ids, skip_special_tokens=False)
            reply = reply.replace("<|im_end|>", "").replace("<|robot_task_done|>", "")
            text = reply.replace("<think>", "").replace("</think>", "").strip()
            turn = Turn(kind=kind, text=text, boxes=boxes(text), inputs=inputs, timings=timings)
        # the turn joins the context verbatim, as Ora's own multi-turn driver does
        self.history += [user, Message(role="assistant", content=[TextContent(type="text", text=reply)])]
        return turn


def boxes(text: str) -> tuple[Box, ...]:
    """Ora names objects as ``{"bbox_2d": [x0, y0, x1, y1], "label": ...}`` in 0..1000 image coordinates."""
    found = []
    for match in BOX.finditer(text):
        try:
            raw = json.loads(match.group(0))
            x0, y0, x1, y1 = (float(v) / 1000 for v in raw["bbox_2d"])
        except (ValueError, KeyError, TypeError):
            continue  # a reply that stopped in the middle of a box
        found.append(Box(label=str(raw.get("label", "")), box=(x0, y0, x1, y1), camera=str(raw.get("camera", ""))))
    return tuple(found)

"""archscope on Hugging Face ZeroGPU: watch a robot policy decide, layer by layer, and read any model's architecture.

The policy here is the Ora adapter from examples/ora_yam; a ZeroGPU Space holds one large model.
"""

from __future__ import annotations

import html
import json
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import spaces
import torch
from ora_policy import CAMERA_KEYS
from ora_policy import OraPolicy as ExamplePolicy
from PIL import Image, ImageDraw

from archscope.export import standalone_html
from archscope.graph import graph_payload
from archscope.record import Recorder
from archscope.robot.types import Turn
from archscope.summary import build_meta, summarize
from archscope.tree import build_tree

EXAMPLES = Path(__file__).parent / "examples"
HOME_STATE = np.asarray(json.loads((EXAMPLES / "home_state.json").read_text())["state"], np.float32)
DEFAULT_PROMPT = "put the plastic bottles in the bin"
TURN_CHOICES = {"Let the model choose": None, "Act (5 action tokens)": "action", "Plan in words": "text"}
ARM_PATHS = (("left gripper", 0, 1, "#2f6f9f"), ("right gripper", 10, 11, "#b4532a"))

POLICY = ExamplePolicy(device="cuda" if torch.cuda.is_available() else "cpu")
POLICY_NAME = POLICY.describe().name
TREE = build_tree(POLICY.model)
RECORDER = Recorder(POLICY.model)
TURN_LOCK = threading.Lock()  # the recorder and the policy's turn history belong to one request at a time


KERNELS_COMPILED = threading.Event()  # set in this process once a turn has finished on this machine


def gpu_seconds(top, left, right, prompt, turn_choice) -> int:
    # Measured on ZeroGPU: once warm, an action turn generates in 0.5 s and a plan in about 10 s. The first
    # turn in a fresh container compiles the linear-attention kernels first: 35-50 s. The compiled kernels
    # stay in the container's Triton cache, so later GPU workers start warm.
    if not KERNELS_COMPILED.is_set():
        return 90
    return 30 if TURN_CHOICES[turn_choice] == "action" else 45


@spaces.GPU(duration=gpu_seconds)
def policy_turn(top, left, right, prompt, turn_choice) -> tuple[Turn, dict, dict]:
    images = {key: np.asarray(image) for key, image in zip(CAMERA_KEYS, (top, left, right), strict=True)}
    with TURN_LOCK:
        POLICY.reset()
        RECORDER.start()
        try:
            turn = POLICY.act(images, HOME_STATE, prompt, kind=TURN_CHOICES[turn_choice])
        finally:
            activations = RECORDER.stop()
        graph = graph_payload(POLICY_NAME, TREE, RECORDER)
    return turn, activations, graph


def embed(document: str, height: int = 760) -> str:
    return (
        f'<iframe srcdoc="{html.escape(document, quote=True)}" style="width:100%;height:{height}px;border:0"></iframe>'
    )


def draw_boxes(image: np.ndarray, turn: Turn) -> Image.Image:
    picture = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(picture)
    w, h = picture.size
    for box in turn.boxes:
        if box.camera not in ("", CAMERA_KEYS[0]):
            continue
        x0, y0, x1, y1 = box.box
        draw.rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline="#f2c14e", width=3)
        draw.text((x0 * w + 3, max(0, y0 * h - 14)), box.label, fill="#f2c14e")
    return picture


def draw_paths(chunk: np.ndarray, size: tuple[int, int] = (360, 220)) -> Image.Image:
    """Each gripper's planned path seen from above, relative to where it starts (x forward is up, y left is left)."""
    w, h = size
    picture = Image.new("RGB", size, "#fbf9f3")
    draw = ImageDraw.Draw(picture)
    span = max(0.02, float(np.abs(chunk[:, [c for _, x, y, _ in ARM_PATHS for c in (x, y)]]).max()))
    to_px = lambda x, y: (w / 2 - y / span * (w / 2 - 20), h / 2 - x / span * (h / 2 - 20))
    draw.line([(w / 2, 6), (w / 2, h - 6)], fill="#d9d2c2")
    draw.line([(6, h / 2), (w - 6, h / 2)], fill="#d9d2c2")
    draw.text((w / 2 + 4, 6), "+x forward", fill="#6d675b")
    draw.text((w - 90, h - 16), f"±{span * 100:.1f} cm", fill="#6d675b")
    for k, (name, x, y, color) in enumerate(ARM_PATHS):
        points = [to_px(0.0, 0.0)] + [to_px(row[x], row[y]) for row in chunk]
        draw.line(points, fill=color, width=3)
        for px, py in points[1:]:
            draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color)
        draw.text((8, 8 + 14 * k), name, fill=color)
    return picture


def run_policy(top, left, right, prompt, turn_choice):
    if top is None or left is None or right is None:
        raise gr.Error(f"{POLICY_NAME} needs all three camera frames.")
    turn, activations, graph = policy_turn(top, left, right, prompt.strip() or DEFAULT_PROMPT, turn_choice)
    KERNELS_COMPILED.set()
    timings = ", ".join(f"{k.removesuffix('_ms')} {v / 1000:.1f} s" for k, v in turn.timings.items())
    inputs = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in turn.inputs.items())
    if turn.kind == "action":
        tokens = " ".join(turn.tokens)
        said = f"**{POLICY_NAME} acted.** Action tokens: `{tokens}`, decoded into a {len(turn.chunk)}-step move."
        paths = draw_paths(turn.chunk)
    else:
        what = "wrote a plan" if turn.kind == "text" else "said the task is done"
        said = f"**{POLICY_NAME} {what}:**\n\n> {turn.text}"
        paths = None
    summary = f"{said}\n\n{timings}. Input: {inputs}."
    view = embed(standalone_html(graph, {0: activations}, step=0))
    return summary, draw_boxes(np.asarray(top), turn), paths, view


def describe_model(model_id: str):
    model_id = model_id.strip()
    if not model_id:
        raise gr.Error("Enter a model id, for example Qwen/Qwen3.5-9B.")
    try:
        tree = build_tree(build_meta(model_id))
    except (ImportError, OSError, ValueError) as exc:
        raise gr.Error(f"Could not build {model_id}: {str(exc).strip().splitlines()[0]}") from exc
    return f"```\n{summarize(tree, depth=3)}\n```", embed(standalone_html(graph_payload(model_id, tree)))


def example(prefix: str) -> list[str]:
    return [str(EXAMPLES / f"{prefix}_{key}.jpg") for key in CAMERA_KEYS]


with gr.Blocks(title="archscope") as demo:
    gr.Markdown(
        "# archscope\n"
        "See inside a robot policy while it decides. The local app runs any PyTorch policy that has an archscope "
        "adapter; this Space runs one example, [Ora](https://huggingface.co/Amazon-FAR/Ora-BF16), a 9.4B "
        "vision-language-action model. It reads three camera frames, the robot's pose and a task, then either writes "
        "a plan or emits five action tokens that move two arms. Below, every module is coloured by how "
        "strongly it responded. [Code and local app](https://github.com/Ryukijano/archscope)."
    )
    with gr.Tab(f"Example policy ({POLICY_NAME})"):
        with gr.Row():
            top = gr.Image(label="overhead camera", type="numpy", height=200)
            left = gr.Image(label="left wrist camera", type="numpy", height=200)
            right = gr.Image(label="right wrist camera", type="numpy", height=200)
        with gr.Row():
            prompt = gr.Textbox(label="task", value=DEFAULT_PROMPT, scale=3)
            turn_choice = gr.Radio(list(TURN_CHOICES), value="Act (5 action tokens)", label="turn", scale=2)
            go = gr.Button("Run", variant="primary", scale=1)
        gr.Examples(
            [
                [*example("isaac"), DEFAULT_PROMPT, "Act (5 action tokens)"],
                [*example("isaac"), DEFAULT_PROMPT, "Plan in words"],
                [*example("mujoco"), DEFAULT_PROMPT, "Let the model choose"],
            ],
            inputs=[top, left, right, prompt, turn_choice],
            example_labels=["Isaac Sim scene, act", "Isaac Sim scene, plan", "Ora's own MuJoCo scene, model chooses"],
        )
        gr.Markdown(
            "The robot is at its home pose, and each run is a single turn with no earlier context. An action turn "
            "takes about 3 s and a written plan about 10 s. The first run after the Space starts also compiles "
            "kernels, which takes 30 to 50 s."
        )
        with gr.Row():
            said = gr.Markdown()
        with gr.Row():
            boxed = gr.Image(label="what the model pointed at (overhead camera)", interactive=False, height=260)
            paths = gr.Image(label="planned gripper paths, seen from above", interactive=False, height=260)
        arch_view = gr.HTML()
        go.click(run_policy, [top, left, right, prompt, turn_choice], [said, boxed, paths, arch_view])
    with gr.Tab("Any model's architecture"):
        gr.Markdown(
            "Any Hugging Face model, built without downloading its weights: repeated layers are folded into patterns "
            "and each module is labelled by what it does. Runs on CPU."
        )
        with gr.Row():
            model_id = gr.Textbox(value="Qwen/Qwen3.5-9B", label="model id", scale=4)
            show = gr.Button("Show", scale=1)
        table = gr.Markdown()
        model_view = gr.HTML()
        show.click(describe_model, model_id, [table, model_view])

if __name__ == "__main__":
    demo.launch()

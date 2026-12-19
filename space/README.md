---
title: archscope
emoji: 🔭
colorFrom: yellow
colorTo: blue
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
license: apache-2.0
models:
  - Amazon-FAR/Ora-BF16
short_description: See inside a robot policy while it decides
---

# archscope on ZeroGPU

Two tabs:

- **Ora on ZeroGPU.** Give [Ora](https://huggingface.co/Amazon-FAR/Ora-BF16) three camera frames and a task. It acts or writes a plan. You see what it pointed at, where it would move each gripper, and how strongly each of its modules responded.
- **Any model's architecture.** Any Hugging Face model id, shown with its repeated layers folded. It runs on CPU and downloads no weights.

The full app, which drives a robot in a simulator and lets you take control, runs locally. See [github.com/Ryukijano/archscope](https://github.com/Ryukijano/archscope).

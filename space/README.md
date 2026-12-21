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

archscope shows what a robot policy does inside while it decides. This Space runs one example policy, [Ora](https://huggingface.co/Amazon-FAR/Ora-BF16), because a ZeroGPU Space holds one large model. The local app runs any PyTorch policy that has an archscope adapter.

Two tabs:

- Example policy (Ora): give the policy three camera frames and a task. It acts or writes a plan. You see what it pointed at, where it would move each gripper, and how strongly each of its modules responded.
- Any model's architecture: enter a Hugging Face model id to see its modules with repeated layers folded. It runs on CPU and downloads no weights.

The full app, which drives a robot in a simulator and lets you take control, runs locally. See [github.com/Ryukijano/archscope](https://github.com/Ryukijano/archscope).

## Credits

- Ora: [Ora](https://github.com/amazon-far/Ora) by Amazon FAR (Apache-2.0). The weights are [Amazon-FAR/Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16) at revision `88b95839`.
- Example frames: these render Ora's `abc_sim` bottles scene, in Isaac Sim and in MuJoCo. They include:
  - the YAM arms from [i2rt](https://github.com/i2rt-robotics) (MIT);
  - bottles from the [RoboCasa](https://github.com/robocasa/robocasa) Objaverse pack. These are objects from [Objaverse 1.0](https://objaverse.allenai.org/objaverse-1.0), made by individual Sketchfab creators and licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

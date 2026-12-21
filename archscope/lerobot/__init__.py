"""LeRobot checkpoints and simulators in archscope: ``LeRobotPolicy``, ``LeRobotStation`` and their robot adapter.

Importing this package does not import LeRobot; the policy and the station do, when they are built.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

MIN_PYTHON = (3, 12)  # LeRobot 0.7's own requirement


def choose_mujoco_renderer() -> None:
    """On Linux, render headless when the user has not chosen: EGL with a GPU device, OSMesa (software) without.
    Must run before MuJoCo is imported."""
    if not sys.platform.startswith("linux") or "MUJOCO_GL" in os.environ:
        return
    renderer = "egl" if Path("/dev/nvidia0").exists() or Path("/dev/dri").exists() else "osmesa"
    os.environ["MUJOCO_GL"] = renderer
    os.environ.setdefault("PYOPENGL_PLATFORM", renderer)


def lerobot_missing() -> str:
    """Why LeRobot cannot be used here, or ''."""
    from importlib.util import find_spec

    if sys.version_info < MIN_PYTHON:
        return f"LeRobot needs Python 3.12 or newer; this is Python {sys.version_info.major}.{sys.version_info.minor}"
    if find_spec("lerobot") is None:
        return 'LeRobot is not installed: pip install "archscope[lerobot]"'
    return ""

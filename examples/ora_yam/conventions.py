"""Ora's bimanual YAM station conventions, shared by the Isaac scene and the robot adapter.

Every value here is read from Ora's own simulator (abc_sim) so the Isaac twin
speaks the policy's language: the 14-D joint state, the gripper scaling, and
the three cameras. This module imports neither Isaac nor MuJoCo.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ASSETS = Path(os.environ.get("ORA_YAM_ASSETS", Path(__file__).with_name("assets")))
CELL_WALLS = ("back_wall", "left_wall", "right_wall")  # playground/stations/abc.py: hidden from Ora's cameras

# abc_sim.env: [left_arm_6, left_gripper, right_arm_6, right_gripper]
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
POLICY_JOINTS = tuple(
    [f"left_{j}" for j in ARM_JOINTS] + ["left_gripper"] + [f"right_{j}" for j in ARM_JOINTS] + ["right_gripper"]
)
GRIPPER_INDICES = (6, 13)
GRIPPER_CTRL_MAX = 0.0475  # abc_sim.env._GRIPPER_CTRL_MAX: policy 1.0 == finger fully open, metres

# abc_sim camera name -> Ora observation key (playground/station_server.py CAMERA_KEYS)
ORA_CAMERA_KEYS = {"top": "base_0_rgb", "left": "left_wrist_0_rgb", "right": "right_wrist_0_rgb"}
CAMERA_LABELS = {"base_0_rgb": "overhead", "left_wrist_0_rgb": "left wrist", "right_wrist_0_rgb": "right wrist"}

ROBOT_NAME = "YAM bimanual station"
ROBOT_SUMMARY = "two 6-joint arms with parallel grippers on a tabletop"
CAMERA_HW = (
    450,
    600,
)  # ora/playground/presets.py abc-sim camera_shapes (same 4:3 aspect as the 480x640 abc_sim render)


def policy_to_dof(q14: np.ndarray, dof_names: list[str]) -> np.ndarray:
    """Map a 14-D policy joint vector onto an articulation's DOF order.

    Grippers drive both fingers: ``<arm>_left_finger = g * max`` and the
    mirrored ``<arm>_right_finger = -g * max`` (the MJCF equality constraint).
    """
    q14 = np.asarray(q14, dtype=np.float64).reshape(14)
    out = np.full(len(dof_names), np.nan)
    index = {name: i for i, name in enumerate(dof_names)}
    for k, name in enumerate(POLICY_JOINTS):
        if k in GRIPPER_INDICES:
            arm = name.split("_", 1)[0]
            g = float(np.clip(q14[k], 0.0, 1.0)) * GRIPPER_CTRL_MAX
            for finger, sign in (("left_finger", 1.0), ("right_finger", -1.0)):
                if f"{arm}_{finger}" in index:
                    out[index[f"{arm}_{finger}"]] = sign * g
        elif name in index:
            out[index[name]] = q14[k]
    missing = [n for n in POLICY_JOINTS if n not in index and not n.endswith("gripper")]
    if missing:
        raise KeyError(f"articulation lacks policy joints {missing}")
    return out


def dof_to_policy(dof_pos: np.ndarray, dof_names: list[str]) -> np.ndarray:
    """Project articulation DOF positions to Ora's 14-D policy joint state."""
    index = {name: i for i, name in enumerate(dof_names)}
    q = np.zeros(14, dtype=np.float32)
    for k, name in enumerate(POLICY_JOINTS):
        if k in GRIPPER_INDICES:
            arm = name.split("_", 1)[0]
            q[k] = np.clip(dof_pos[index[f"{arm}_left_finger"]] / GRIPPER_CTRL_MAX, 0.0, 1.0)
        else:
            q[k] = dof_pos[index[name]]
    return q


@dataclass(frozen=True)
class CameraSpec:
    """One abc_sim camera: its parent body, pose, and vertical field of view."""

    name: str
    body: str
    pos_local: tuple[float, float, float]
    quat_local_wxyz: tuple[float, float, float, float]
    xpos_world: tuple[float, float, float]
    xmat_world: tuple[float, ...]
    fovy_deg: float

    @property
    def ora_key(self) -> str:
        return ORA_CAMERA_KEYS[self.name]

    def usd_lens(self, height: int, width: int, horizontal_aperture_mm: float = 20.955) -> dict[str, float]:
        """USD lens giving the same pinhole as MuJoCo's ``fovy`` at this image size.

        MuJoCo and USD cameras share axes (look along -Z, +Y up), so poses copy
        across unchanged; only the lens needs converting.
        """
        vertical = horizontal_aperture_mm * height / width
        focal = (vertical / 2.0) / math.tan(math.radians(self.fovy_deg) / 2.0)
        return {"focal_length": focal, "horizontal_aperture": horizontal_aperture_mm, "vertical_aperture": vertical}


def seed_info(seed: int = 0) -> dict:
    """One abc_sim reset exported by export_abc_seed.py: scene, cameras, free-body poses, home state."""
    path = ASSETS / f"abc_bottles_seed{seed}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run export_seed.py --seed {seed} (see README)")
    return json.loads(path.read_text())


def scene_xml(seed: int = 0) -> Path:
    return ASSETS / seed_info(seed)["scene_xml"]


def load_cameras(seed: int = 0) -> dict[str, CameraSpec]:
    """The three cameras Ora sees, keyed by abc_sim name."""
    raw = seed_info(seed)["cameras"]
    return {
        name: CameraSpec(
            name=name,
            body=raw[name]["body"],
            pos_local=tuple(raw[name]["pos_local"]),
            quat_local_wxyz=tuple(raw[name]["quat_local"]),
            xpos_world=tuple(raw[name]["xpos_world"]),
            xmat_world=tuple(raw[name]["xmat_world"]),
            fovy_deg=raw[name]["fovy"],
        )
        for name in ORA_CAMERA_KEYS
    }


def home_state(seed: int = 0) -> np.ndarray:
    """abc_sim's reset pose for this seed, in policy coordinates."""
    return np.asarray(seed_info(seed)["state_home"], dtype=np.float32)


def mjcf_drives(xml: Path) -> dict[str, dict[str, float]]:
    """Joint PD gains and force limits from the MJCF ``<general>`` actuators.

    MuJoCo position-style actuators use ``gainprm=kp`` and ``biasprm=0 -kp -kd``;
    class defaults are overridden by attributes on the actuator itself.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(xml).getroot()
    defaults: dict[str, dict[str, str]] = {}

    def walk(node, inherited):
        for child in node.findall("default"):
            cls = child.get("class", "main")
            merged = dict(inherited)
            general = child.find("general")
            if general is not None:
                merged.update(general.attrib)
            defaults[cls] = merged
            walk(child, merged)

    walk(root.find("default") if root.find("default") is not None else root, {})
    drives = {}
    for act in root.iter("general"):
        if act.get("joint") is None:
            continue
        attrs = {**defaults.get(act.get("class", "main"), {}), **act.attrib}
        kp = float(attrs.get("gainprm", "1").split()[0])
        bias = [float(v) for v in attrs.get("biasprm", "0 0 0").split()] + [0.0, 0.0, 0.0]
        force = [float(v) for v in attrs.get("forcerange", "0 0").split()]
        drives[act.get("joint")] = {"kp": kp, "kd": -bias[2], "max_force": max(abs(f) for f in force) if force else 0.0}
    return drives


def gravcomp_bodies(xml: Path) -> list[str]:
    """Bodies MuJoCo gravity-compensates (``gravcomp="1"``): the YAM arm links."""
    import xml.etree.ElementTree as ET

    return [b.get("name") for b in ET.parse(xml).getroot().iter("body") if float(b.get("gravcomp", "0")) >= 1.0]

"""A free view camera and movable objects for a LeRobot simulator built on MuJoCo.

LeRobot's simulators keep their MuJoCo model and data in different places; ``find_mujoco`` knows where.
The view camera is MuJoCo's free camera, so it does not change anything the policy's cameras see.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from archscope.robot.types import Body, CameraGeometry

UP = np.array([0.0, 0.0, 1.0])
BACKGROUND = np.array([231, 226, 214], np.uint8)  # the page's viewport colour, where the camera sees no geometry


def find_mujoco(env: Any) -> tuple[Any, Any] | None:
    """The ``(MjModel, MjData)`` behind one LeRobot env, or None if it is not a MuJoCo simulator we know."""
    import mujoco

    candidates = [
        lambda e: (e._env.sim.model._model, e._env.sim.data._data),  # LIBERO (robosuite)
        lambda e: (e.unwrapped._env.physics.model.ptr, e.unwrapped._env.physics.data.ptr),  # ALOHA (dm_control)
        lambda e: (e.unwrapped.model, e.unwrapped.data),  # Meta-World and other Gymnasium MuJoCo envs
    ]
    for get in candidates:
        try:
            model, data = get(env)
        except AttributeError:
            continue
        if isinstance(model, mujoco.MjModel) and isinstance(data, mujoco.MjData):
            return model, data
    return None


class MujocoScene:
    def __init__(self, model: Any, data: Any, height: int = 480, width: int = 854) -> None:  # the page's 16:9
        import mujoco

        self.mujoco, self.model, self.data = mujoco, model, data
        self.height, self.width = height, width
        # The offscreen buffer is sized when a renderer's context is created, so growing it here leaves the
        # simulator's own renderers as they are.
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
        self.renderer = mujoco.Renderer(model, height, width)
        self.segmenter = mujoco.Renderer(model, height, width)
        self.segmenter.enable_segmentation_rendering()
        self.has_sky = any(int(t) == mujoco.mjtTexture.mjTEXTURE_SKYBOX for t in model.tex_type)
        self.camera = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, self.camera)
        self._frame_the_robot()
        self.free = {
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.jnt_bodyid[j])): j
            for j in range(model.njnt)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        }

    def _frame_the_robot(self) -> None:
        """Aim at the bodies that have mass (robot, table, objects), not MuJoCo's default, which frames floors and
        walls too: the median of their positions, from 2.6 times the distance that holds 90% of them."""
        positions = self.data.xpos[1:][self.model.body_mass[1:] > 0]
        if len(positions) < 2:
            return
        centre = np.median(positions, axis=0)
        spread = float(np.percentile(np.linalg.norm(positions - centre, axis=1), 90))
        self.camera.lookat[:] = centre
        self.camera.distance = max(0.5, 2.6 * spread)
        self.camera.elevation = -30.0

    def home(self) -> dict[str, Any]:
        """The default view in the page's terms: target, distance, and the eye's yaw and pitch around the target in
        degrees. MuJoCo's azimuth and elevation give the viewing direction, which points the opposite way."""
        c = self.camera
        return {
            "target": [round(float(v), 3) for v in c.lookat],
            "dist": round(float(c.distance), 3),
            "yaw": round((float(c.azimuth) + 360.0) % 360.0 - 180.0, 1),
            "pitch": round(float(-c.elevation), 1),
        }

    def look(self, eye: list[float], target: list[float]) -> None:
        eye_v, target_v = np.asarray(eye, np.float64), np.asarray(target, np.float64)
        offset = target_v - eye_v
        distance = float(np.linalg.norm(offset))
        if distance < 1e-6:
            raise ValueError("the camera's eye and target are the same point")
        forward = offset / distance
        self.camera.lookat[:] = target_v
        self.camera.distance = distance
        self.camera.azimuth = math.degrees(math.atan2(forward[1], forward[0]))
        self.camera.elevation = math.degrees(math.asin(float(np.clip(forward[2], -1.0, 1.0))))

    def close(self) -> None:
        self.renderer.close()
        self.segmenter.close()

    def render(self) -> np.ndarray:
        """The view; in a scene without a skybox, the empty background takes the page's colour instead of black."""
        self.renderer.update_scene(self.data, self.camera)
        image = self.renderer.render()
        if not self.has_sky:
            self.segmenter.update_scene(self.data, self.camera)
            image = image.copy()
            image[self.segmenter.render()[..., 0] < 0] = BACKGROUND
        return image

    def geometry(self) -> CameraGeometry:
        """The view camera's pinhole model, with MuJoCo's vertical field of view and the image centre."""
        az, el = math.radians(self.camera.azimuth), math.radians(self.camera.elevation)
        forward = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
        eye = np.asarray(self.camera.lookat, np.float64) - self.camera.distance * forward
        right = np.cross(forward, UP)
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, down, forward, eye
        focal = 0.5 * self.height / math.tan(math.radians(float(self.model.vis.global_.fovy)) / 2)
        k = np.array([[focal, 0.0, self.width / 2], [0.0, focal, self.height / 2], [0.0, 0.0, 1.0]])
        return CameraGeometry(K=k, world_from_camera=pose)

    def bodies(self) -> list[Body]:
        out = []
        for name, joint in sorted(self.free.items()):
            adr = int(self.model.jnt_qposadr[joint])
            pos, quat = self.data.qpos[adr : adr + 3], self.data.qpos[adr + 3 : adr + 7]
            out.append(
                Body(name=name, pos=tuple(np.round(pos, 4).tolist()), quat_wxyz=tuple(np.round(quat, 4).tolist()))
            )
        return out

    def set_body(self, name: str, pos: list[float]) -> None:
        joint = self.free.get(name)
        if joint is None:
            raise KeyError(f"no movable object named {name!r}; objects: {sorted(self.free)}")
        adr, dof = int(self.model.jnt_qposadr[joint]), int(self.model.jnt_dofadr[joint])
        self.data.qpos[adr : adr + 3] = np.asarray(pos, np.float64)
        self.data.qvel[dof : dof + 6] = 0.0
        self.mujoco.mj_forward(self.model, self.data)

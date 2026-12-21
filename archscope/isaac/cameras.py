"""Depth and geometry from Isaac Sim cameras (``isaacsim.sensors.camera.Camera``), in archscope's conventions."""

from __future__ import annotations

from typing import Any

import numpy as np

from archscope.robot.types import CameraGeometry

# USD cameras look down -Z with +Y up; OpenCV cameras look down +Z with +Y down. Same +X.
USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def geometry(camera: Any) -> CameraGeometry:
    """The camera's intrinsics and its pose now. Read on every observation: wrist cameras move with the arm."""
    position, quat = camera.get_world_pose(camera_axes="usd")
    world_from_camera = np.eye(4)
    world_from_camera[:3, :3] = quat_wxyz_to_matrix(np.asarray(quat)) @ USD_TO_OPENCV
    world_from_camera[:3, 3] = np.asarray(position, np.float64)
    return CameraGeometry(K=np.asarray(camera.get_intrinsics_matrix(), np.float64), world_from_camera=world_from_camera)


class DepthReader:
    """Distance to the image plane, attached to a camera the first time it is asked for, so cameras nobody reads
    depth from cost nothing extra to render."""

    def __init__(self) -> None:
        self.attached: set[int] = set()

    def needs_render(self, camera: Any) -> bool:
        """Attach the depth annotator if this camera has none yet; True if a render must happen before reading."""
        if id(camera) in self.attached:
            return False
        camera.add_distance_to_image_plane_to_frame()
        self.attached.add(id(camera))
        return True

    @staticmethod
    def ready(camera: Any) -> bool:
        depth = camera.get_depth()
        return depth is not None and np.size(depth) > 0

    @staticmethod
    def read(camera: Any, key: str) -> np.ndarray:
        depth = camera.get_depth()
        if depth is None or np.size(depth) == 0:
            raise RuntimeError(f"camera {key} returned no depth")
        depth = np.asarray(depth, np.float32).copy()
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        return depth

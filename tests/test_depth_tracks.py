"""Depth, camera geometry and tracks: projection, the wire, compatibility, recording and the HTTP side."""

import dataclasses
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

from archscope import connectors, rpc
from archscope.policies.demo import Wave
from archscope.robot.fake import CAMERA, OBJECTS, FakeStation, PlanarArms
from archscope.robot.interfaces import STATION_METHODS, Policy, check_compatible
from archscope.robot.loop import Driver, save
from archscope.robot.policy_host import POLICY_METHODS, PolicyHost, RemotePolicy
from archscope.robot.station import RemoteStation
from archscope.robot.types import CameraGeometry, Observation, Tracks, Turn, from_wire


class GeometryTest(unittest.TestCase):
    def test_project_and_unproject_are_inverse_for_a_tilted_camera(self):
        angle = np.deg2rad(30)
        pose = np.eye(4)
        pose[:3, :3] = [[1, 0, 0], [0, np.cos(angle), -np.sin(angle)], [0, np.sin(angle), np.cos(angle)]]
        pose[:3, 3] = [0.2, -0.1, 0.5]
        g = CameraGeometry(K=[[500, 0, 320], [0, 480, 240], [0, 0, 1]], world_from_camera=pose)
        uv = np.array([[10.5, 20.5], [320, 240], [600, 470]])
        depth = np.array([0.3, 1.0, 2.5])
        back, z = g.project(g.unproject(uv, depth))
        np.testing.assert_allclose(back, uv, atol=1e-9)
        np.testing.assert_allclose(z, depth, atol=1e-12)

    def test_a_point_behind_the_camera_has_negative_depth(self):
        g = CameraGeometry(K=np.eye(3), world_from_camera=np.eye(4))
        self.assertLess(g.project(np.array([0, 0, -1.0]))[1], 0)

    def test_bad_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            CameraGeometry(K=np.eye(4), world_from_camera=np.eye(4))
        with self.assertRaises(ValueError):
            Tracks("x", np.zeros((3, 2)))
        with self.assertRaises(ValueError):
            Tracks("x", np.full((1, 2, 3), np.nan))


class FakeCameraTest(unittest.TestCase):
    def test_the_fake_camera_sees_each_block_where_its_geometry_says(self):
        station = FakeStation()
        obs = station.observe(depth=(CAMERA.key,))
        g, image, depth = obs.geometry[CAMERA.key], obs.frames[CAMERA.key], obs.depth[CAMERA.key]
        for body in station.bodies():
            (u, v), z = g.project(np.array([body.pos[0], body.pos[1], 0.04]))
            colour = OBJECTS[body.name][2]
            self.assertEqual("#" + bytes(image[int(v), int(u)]).hex(), colour, body.name)
            self.assertAlmostEqual(float(depth[int(v), int(u)]), float(z), places=4)

    def test_depth_is_rendered_only_when_asked(self):
        self.assertEqual(FakeStation().observe().depth, {})
        with self.assertRaisesRegex(ValueError, "no depth camera"):
            FakeStation().observe(depth=("wrist",))


class CompatibilityTest(unittest.TestCase):
    def test_a_depth_policy_is_refused_on_a_station_without_depth(self):
        station = dataclasses.replace(FakeStation().info(), cameras=(dataclasses.replace(CAMERA, depth=False),))
        problems = check_compatible(Wave().describe(), PlanarArms(station), station)
        self.assertEqual(problems, ["policy needs depth from camera 'top'; the station cannot render depth there"])


class Recorder(Policy):
    """Remembers what it was called with."""

    def __init__(self, depth: bool) -> None:
        self.wants_depth, self.calls = depth, []

    def describe(self):
        return dataclasses.replace(
            Wave().describe(), name="recorder", cameras=(dataclasses.replace(CAMERA, depth=self.wants_depth),)
        )

    def act(self, images, state, prompt, **extra):
        self.calls.append(extra)
        return Turn(kind="text", text="ok")


class DriverTest(unittest.TestCase):
    def test_only_a_policy_that_asks_gets_depth_and_geometry(self):
        for wants in (False, True):
            policy = Recorder(wants)
            station = FakeStation()
            Driver(station, PolicyHost(policy), PlanarArms(station.info()), "x").step()
            if wants:
                self.assertEqual(set(policy.calls[0]), {"depth", "geometry"})
                self.assertEqual(policy.calls[0]["depth"][CAMERA.key].dtype, np.float32)
                self.assertIsInstance(policy.calls[0]["geometry"][CAMERA.key], CameraGeometry)
            else:
                self.assertEqual(policy.calls[0], {})

    def test_a_step_saves_depth_and_tracks_and_keeps_its_record_small(self):
        station = FakeStation()
        driver = Driver(station, PolicyHost(Wave()), PlanarArms(station.info()), "x")
        steps = [driver.step() for _ in range(3)]
        with tempfile.TemporaryDirectory() as tmp:
            record = save(Path(tmp), steps[2], "/runs/e")
            self.assertEqual([t["label"] for t in record["tracks"]], ["gripper", "above the table"])
            self.assertEqual(record["depth_frames"], {CAMERA.key: "/runs/e/0002_top_depth.png"})
            self.assertLess(len(json.dumps(record)), 4000)
            shown = json.loads((Path(tmp) / "0002_tracks.json").read_text())["groups"]
            self.assertEqual(np.array(shown[0]["points"]).shape, (2, 11, 3))
            full = np.load(Path(tmp) / "0002_tracks.npz")
            self.assertEqual(sorted(full.files), ["0_gripper", "1_above the table"])
            depth = np.load(Path(tmp) / "0002_top_depth.npy")
            self.assertEqual(depth.shape, (CAMERA.height, CAMERA.width))
            g = CameraGeometry(**record["geometry"][CAMERA.key])
            np.testing.assert_allclose(g.K, steps[2].observation.geometry[CAMERA.key].K, atol=1e-4)


def serve(target, methods) -> int:
    ready, port = threading.Event(), []
    threading.Thread(
        target=rpc.serve_threaded,
        args=(target, methods, 0),
        kwargs={"log": lambda m: None, "ready": lambda p: (port.append(p), ready.set())},
        daemon=True,
    ).start()
    ready.wait(5)
    return port[0]


class WireTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.environ[connectors.KEY_ENV] = os.path.join(tmp.name, "key")

    def test_depth_geometry_and_tracks_cross_the_wire_intact(self):
        station = FakeStation()
        remote_station = RemoteStation(("127.0.0.1", serve(station, STATION_METHODS)))
        local, remote = station.observe(depth=(CAMERA.key,)), remote_station.observe(depth=(CAMERA.key,))
        self.assertIsInstance(remote, Observation)
        np.testing.assert_array_equal(remote.depth[CAMERA.key], local.depth[CAMERA.key])
        np.testing.assert_allclose(remote.geometry[CAMERA.key].K, local.geometry[CAMERA.key].K)
        self.assertIsInstance(remote_station.view_geometry(), CameraGeometry)

        host = PolicyHost(Wave())
        policy = RemotePolicy(("127.0.0.1", serve(host, POLICY_METHODS)))
        policy.reset()
        state = PlanarArms(station.info()).state(local.joints)
        policy.act(local.frames, state, "x", depth=local.depth, geometry=local.geometry)  # the text turn
        turn = policy.act(local.frames, state, "x", depth=local.depth, geometry=local.geometry)
        self.assertEqual([t.label for t in turn.tracks], ["gripper", "above the table"])
        self.assertIsInstance(turn.tracks[0], Tracks)
        self.assertEqual(turn.tracks[1].points.shape[1:], (1, 3))
        remote_station.proxy.close()
        policy.proxy.close()

    def test_a_turn_with_tracks_round_trips_through_from_wire(self):
        turn = Turn(kind="text", text="x", tracks=(Tracks("a", np.zeros((2, 3, 3))),))
        back = from_wire(
            Turn, {"kind": "text", "text": "x", "tracks": [{"label": "a", "points": turn.tracks[0].points}]}
        )
        self.assertEqual(back.tracks[0].points.shape, (2, 3, 3))


class SpecTest(unittest.TestCase):
    def test_policies_that_do_not_ask_for_depth_are_unchanged(self):
        from archscope.policies.demo import TinyVisuomotor

        self.assertFalse(any(c.depth for c in TinyVisuomotor().describe().cameras))


if __name__ == "__main__":
    unittest.main()

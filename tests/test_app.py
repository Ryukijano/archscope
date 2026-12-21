"""The app on the fake station: policies with different action spaces, the remote path, and the HTTP API."""

import dataclasses
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

from archscope import connectors, rpc
from archscope.robot.interfaces import check_compatible
from archscope.robot.loop import Driver
from archscope.robot.policy_host import POLICY_METHODS, PolicyHost, RemotePolicy
from archscope.robot.types import Camera, PolicySpec, Turn
from archscope.web.app import App, ConnectedPolicy, ConnectedRobot
from archscope.web.server import make_handler
from tests.fake_station import FakeStation, PlanarArms


def host(name: str) -> PolicyHost:
    return PolicyHost(rpc.load_object(f"tests.fake_policies:{name}")())


def drive(policy: PolicyHost, steps: int):
    station = FakeStation()
    embodiment = PlanarArms(station.info())
    driver = Driver(station, policy, embodiment, "push the red block")
    return [driver.step() for _ in range(steps)]


class LoopTest(unittest.TestCase):
    def test_wave_speaks_then_moves(self):
        steps = drive(host("Wave"), 3)
        self.assertEqual([s.turn.kind for s in steps], ["text", "action", "action"])
        self.assertGreater(np.abs(steps[2].observation.joints - steps[1].observation.joints).max(), 0.01)

    def test_torch_policy_records_activations_each_step(self):
        steps = drive(host("TinyVisuomotor"), 2)
        self.assertIn("blocks.0", steps[1].turn.activations["rms"])
        self.assertEqual(steps[1].turn.activations["calls"]["blocks.3"], 1)

    def test_a_mismatched_policy_is_refused_with_every_reason(self):
        station = FakeStation().info()
        spec = PolicySpec(
            name="x",
            cameras=(Camera("wrist", 10, 10),),
            state_kind="eef",
            state_dim=3,
            action_kind="eef",
            action_dim=3,
            chunk_steps=1,
        )
        self.assertEqual(len(check_compatible(spec, PlanarArms(station), station)), 3)

    def test_jog_moves_the_gripper_by_the_requested_distance(self):
        station = FakeStation()
        arms = PlanarArms(station.info())
        before = arms.poses(station.state().joints)["left"].pos
        station.play(arms.jog(station.state().joints, "left", np.array([0.03, 0, 0]), None))
        after = arms.poses(station.state().joints)["left"].pos
        self.assertAlmostEqual(after[0] - before[0], 0.03, delta=0.004)

    def test_a_chunk_of_the_wrong_width_is_rejected(self):
        class Wide(rpc.load_object("tests.fake_policies:Wave")):
            def act(self, images, state, prompt, **depth_and_geometry):
                return Turn(kind="action", chunk=np.zeros((10, 9)))

        with self.assertRaisesRegex(ValueError, "9 wide"):
            drive(PolicyHost(Wide()), 1)


class RemotePolicyTest(unittest.TestCase):
    def test_remote_and_local_turns_match(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        os.environ[connectors.KEY_ENV] = os.path.join(tmp.name, "key")
        local = host("TinyVisuomotor")
        ready, port = threading.Event(), []
        threading.Thread(
            target=rpc.serve_threaded,
            args=(local, POLICY_METHODS, 0),
            kwargs={"log": lambda m: None, "ready": lambda p: (port.append(p), ready.set())},
            daemon=True,
        ).start()
        ready.wait(5)
        remote = RemotePolicy(("127.0.0.1", port[0]))
        self.assertEqual(remote.info(), local.info())
        self.assertIn("blocks", remote.graph()["nodes"])
        image = {"top": np.zeros((240, 320, 3), np.uint8)}
        np.testing.assert_allclose(
            remote.act(image, np.zeros(8), "x").chunk, local.act(image, np.zeros(8), "x").chunk, atol=1e-6
        )
        remote.proxy.close()


class HttpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        station, policy = FakeStation(), host("TinyVisuomotor")
        self.app = App(
            ConnectedRobot(station, PlanarArms(station.info())),
            ConnectedPolicy(policy, policy.info()),
            policy.graph(),
            runs=self.tmp.name,
        )
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def request(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(
                urllib.request.Request(
                    self.base + path, data, {"Content-Type": "application/json"}, method="POST" if data else "GET"
                )
            ) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as error:
            return error.code, error.read()

    def json(self, path, body=None):
        status, raw = self.request(path, body)
        return status, json.loads(raw)

    def wait_for_episode(self):
        for _ in range(200):
            _, state = self.json("/api/state")
            if state["status"] in ("done", "error", "stopped"):
                return state
            time.sleep(0.05)
        self.fail("episode did not finish")

    def test_an_episode_runs_through_the_api(self):
        self.assertEqual(self.json("/api/run", {"prompt": "push", "chunks": 3})[0], 200)
        state = self.wait_for_episode()
        self.assertEqual(state["status"], "done", state["error"])
        self.assertEqual([s["seq"] for s in state["steps"]], [0, 1, 2])
        self.assertEqual(self.request(state["steps"][0]["frames"]["top"])[0], 200)
        self.assertTrue(self.json("/api/activations?seq=1")[1]["rms"])

    def test_the_page_and_its_modules_are_served(self):
        for path in ("/", "/style.css", "/js/main.js", "/js/architecture.js"):
            self.assertEqual(self.request(path)[0], 200, path)
        self.assertEqual(self.request("/../pyproject.toml")[0], 404)

    def test_status_codes_say_whose_fault_it_is(self):
        self.assertEqual(self.json("/api/run", {"prompt": " "})[0], 400)
        self.assertEqual(self.json("/api/jog", {"arm": "middle", "delta": [0.01, 0, 0]})[0], 400)
        self.assertEqual(self.json("/api/jog", {"arm": "left", "delta": [0.01, 0]})[0], 400)
        self.assertEqual(self.json("/api/body", {"name": "anvil", "pos": [0, 0, 0]})[0], 400)
        self.assertEqual(self.json("/api/activations?seq=x")[0], 400)
        self.assertEqual(self.json("/api/activations?seq=99")[0], 404)
        self.assertEqual(self.json("/api/nothing", {})[0], 404)

    def test_an_unknown_object_is_a_400_and_a_failing_station_a_503(self):
        station = self.app.robot.station
        self.assertEqual(self.json("/api/body", {"name": "anvil", "pos": [0, 0, 0]})[0], 400)

        def failing():
            raise rpc.RemoteError("station.bodies: RuntimeError: physics view lost")

        station.bodies = failing
        self.assertEqual(self.json("/api/body", {"name": "anvil", "pos": [0, 0, 0]})[0], 503)

    def test_a_bug_is_a_500_not_a_400(self):
        def broken(*args, **kwargs):
            raise KeyError("left")

        self.app.robot.embodiment.poses = broken
        self.assertEqual(self.json("/api/robot")[0], 500)

    def test_jog_closes_the_loop_when_the_robot_lags(self):
        station = self.app.robot.station
        play = station.play

        def lagging(knots):  # the robot covers only half of each move it is given
            start = station.state().joints
            reached = play(knots).joints
            station.joints = start + 0.5 * (reached - start)
            return station.state()

        station.play = lagging
        before = self.json("/api/robot")[1]["arms"]["left"]["pos"]
        status, body = self.json("/api/jog", {"arm": "left", "delta": [0.03, 0, 0]})
        self.assertEqual(status, 200, body)
        np.testing.assert_allclose(np.subtract(body["arms"]["left"]["pos"], before), [0.03, 0, 0], atol=0.004)

    def test_after_the_episode_ends_only_a_reset_is_allowed(self):
        self.app.robot.station.ended = True
        for path, body in (
            ("/api/jog", {"arm": "left", "delta": [0.01, 0, 0]}),
            ("/api/body", {"name": "red_block", "pos": [0.3, 0.1, 0.02]}),
            ("/api/sim/step", {"seconds": 0.5}),
            ("/api/shuffle", {}),
        ):
            status, reply = self.json(path, body)
            self.assertEqual(status, 409, path)
            self.assertIn("reset the scene", reply["error"])
        self.assertTrue(self.json("/api/robot")[1]["ended"])
        self.assertEqual(self.json("/api/sim/reset", {})[0], 200)
        self.assertEqual(self.json("/api/jog", {"arm": "left", "delta": [0.01, 0, 0]})[0], 200)

    def test_a_station_that_cannot_run_freely_or_hold_says_so(self):
        info = self.app.robot.embodiment.info
        self.app.robot.embodiment.info = dataclasses.replace(info, can_free_run=False, can_hold=False)
        status, reply = self.json("/api/sim/free_run", {"on": True})
        self.assertEqual(status, 409)
        self.assertIn("only when given actions", reply["error"])
        self.assertEqual(self.json("/api/sim/step", {"seconds": 0.5})[0], 409)
        self.assertEqual(self.json("/api/config")[1]["station"]["can_free_run"], False)

    def test_manual_control_is_refused_while_the_policy_drives(self):
        self.json("/api/run", {"prompt": "push", "chunks": 200})
        status, body = self.json("/api/jog", {"arm": "left", "delta": [0.01, 0, 0]})
        self.assertEqual(status, 409, body)
        self.json("/api/stop", {})
        self.assertEqual(self.wait_for_episode()["status"], "stopped")

    def test_a_failing_station_is_a_503(self):
        def broken(*args, **kwargs):
            raise rpc.RemoteError("station.state: RuntimeError: physics view lost")

        self.app.robot.station.state = broken
        self.assertEqual(self.json("/api/robot")[0], 503)


if __name__ == "__main__":
    unittest.main()

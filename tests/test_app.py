"""The whole app on the fake station: two policies with different action spaces, the RPC path, the HTTP API."""

import json
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

from archscope.robot.fake import FakeStation, PlanarArms
from archscope.robot.interfaces import check_compatible
from archscope.robot.loop import Driver
from archscope.robot.policy_host import LocalPolicy, PolicyHost, RemotePolicy
from archscope.robot.station import SharedStation
from archscope.rpc import load_object, serve_threaded
from archscope.web import server


class LoopTest(unittest.TestCase):
    def run_policy(self, spec: str, steps: int = 3):
        station = SharedStation(local=FakeStation())
        policy = LocalPolicy(spec)
        emb = PlanarArms(station.info)
        self.assertEqual(check_compatible(policy.info(), emb, station.info["cameras"]), [])
        driver = Driver(station, policy, emb, "push the red block")
        return [driver.step() for _ in range(steps)]

    def test_wave_text_then_actions(self):
        out = self.run_policy("archscope.policies.demo:Wave")
        self.assertEqual([o["turn"] for _, o in out], ["text", "action", "action"])
        self.assertGreater(np.abs(out[2][1]["joints_after"] - out[1][0]["joints"]).max(), 0.01)

    def test_torch_policy_records_activations(self):
        out = self.run_policy("archscope.policies.demo:TinyVisuomotor", 2)
        acts = out[0][1]["activations"]
        self.assertIn("blocks.0", acts["rms"])
        self.assertEqual(acts["calls"]["blocks.3"], 1)

    def test_incompatible_policy_is_refused(self):
        emb = PlanarArms(FakeStation().info)
        bad = {"inputs": {"cameras": [{"key": "wrist"}], "state": {"kind": "eef"}}, "action": {"kind": "eef"}}
        self.assertEqual(len(check_compatible(bad, emb, FakeStation().info["cameras"])), 3)

    def test_jog_moves_the_tip(self):
        st, emb = FakeStation(), PlanarArms(FakeStation().info)
        before = emb.arms(st.joints)["left"]["pos"]
        st.call("play", knots=emb.jog(st.joints, "left", [0.03, 0, 0], None).tolist())
        after = emb.arms(st.joints)["left"]["pos"]
        self.assertAlmostEqual(after[0] - before[0], 0.03, delta=0.004)


class RpcTest(unittest.TestCase):
    def test_remote_policy_matches_local(self):
        host = PolicyHost(load_object("archscope.policies.demo:TinyVisuomotor")(), warmup=True)
        port = 18797
        threading.Thread(target=serve_threaded, args=(port, host.handle, lambda m: None), daemon=True).start()
        time.sleep(0.3)
        remote = RemotePolicy(port)
        self.assertEqual(remote.info()["name"], "TinyVisuomotor")
        self.assertIn("blocks", remote.graph()["nodes"])
        img = {"top": np.zeros((240, 320, 3), np.uint8)}
        a = remote.act(img, np.zeros(8), "x")["chunk"]
        b = host.act(img, np.zeros(8), "x")["chunk"]
        np.testing.assert_allclose(a, b, atol=1e-6)


class HttpTest(unittest.TestCase):
    def test_episode_through_the_api(self):
        server.APP = server.App(SharedStation(local=FakeStation()), LocalPolicy("archscope.policies.demo:TinyVisuomotor"), runs="/tmp/archscope-test-runs")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def get(path):
            return json.loads(urllib.request.urlopen(base + path).read())

        def post(path, body):
            req = urllib.request.Request(base + path, json.dumps(body).encode(), method="POST")
            return json.loads(urllib.request.urlopen(req).read())

        cfg = get("/api/config")
        self.assertEqual(cfg["problems"], [])
        self.assertTrue(cfg["station"]["can_jog"])
        self.assertTrue(get("/api/graph")["groups"])
        post("/api/run", {"prompt": "push", "chunks": 3})
        for _ in range(100):
            st = get("/api/state")
            if st["status"] in ("done", "error"):
                break
            time.sleep(0.05)
        self.assertEqual(st["status"], "done", st.get("error"))
        self.assertEqual(len(st["steps"]), 3)
        self.assertTrue(get(f"/api/activations?seq=1")["rms"])
        self.assertEqual(urllib.request.urlopen(base + st["steps"][0]["frames"]["top"]).status, 200)
        self.assertGreater(len(urllib.request.urlopen(base + "/api/view.jpg").read()), 1000)
        httpd.shutdown()


if __name__ == "__main__":
    unittest.main()

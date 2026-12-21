import os
import socket
import tempfile
import threading
import unittest
from dataclasses import dataclass

import numpy as np

from xraybot import connectors, rpc


@dataclass
class Reading:
    name: str
    values: np.ndarray


class Echo:
    def __init__(self) -> None:
        self.calls = 0

    def echo(self, **kwargs):
        self.calls += 1
        return kwargs

    def reading(self) -> Reading:
        return Reading("probe", np.arange(6, dtype=np.float32).reshape(2, 3))

    def fail(self) -> None:
        raise KeyError("missing")

    def secret(self) -> str:
        return "not exposed"


def start(target, methods=("echo", "reading", "fail")) -> int:
    ready = threading.Event()
    port: list[int] = []
    threading.Thread(
        target=rpc.serve_threaded,
        args=(target, methods, 0),
        kwargs={"log": lambda m: None, "ready": lambda p: (port.append(p), ready.set())},
        daemon=True,
    ).start()
    ready.wait(5)
    return port[0]


class RpcTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        os.environ[connectors.KEY_ENV] = os.path.join(cls.tmp.name, "key")
        cls.port = start(Echo())

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_arrays_bytes_and_nesting_round_trip(self):
        image = np.random.default_rng(0).integers(0, 255, (45, 60, 3), dtype=np.uint8)
        out = rpc.Proxy(("127.0.0.1", self.port), "echo").call(
            "echo", image=image, raw=b"\x00\x01", nested={"x": [1.5, image[:2]]}
        )
        np.testing.assert_array_equal(out["image"], image)
        self.assertEqual(out["raw"], b"\x00\x01")
        np.testing.assert_array_equal(out["nested"]["x"][1], image[:2])
        self.assertTrue(out["image"].flags.writeable)

    def test_dataclasses_travel_as_field_dicts(self):
        out = rpc.Proxy(("127.0.0.1", self.port), "echo").call("reading")
        self.assertEqual(out["name"], "probe")
        self.assertEqual(out["values"].shape, (2, 3))

    def test_remote_exception_names_its_type(self):
        with self.assertRaisesRegex(rpc.RemoteError, "KeyError"):
            rpc.Proxy(("127.0.0.1", self.port), "echo").call("fail")

    def test_only_listed_methods_are_callable(self):
        with self.assertRaisesRegex(rpc.RemoteError, "unknown method 'secret'"):
            rpc.Proxy(("127.0.0.1", self.port), "echo").call("secret")

    def test_a_wrong_key_is_refused_by_name(self):
        with self.assertRaises(rpc.UnauthorizedError):
            rpc.Proxy(("127.0.0.1", self.port), "echo", secret=b"xrb_not-the-key").call("echo")

    def test_the_key_never_crosses_the_wire_and_the_server_proves_it_holds_it(self):
        key = connectors.default_key()
        with socket.create_connection(("127.0.0.1", self.port)) as sock:
            hello = rpc.receive(sock)
            self.assertEqual(hello["xraybot_rpc"], rpc.PROTOCOL)
            mine = "ab" * 16
            answer = {"mac": rpc._mac(key, "client", hello["nonce"], mine), "nonce": mine}
            self.assertNotIn(key.decode(), str(answer))
            rpc.send(sock, answer)
            verdict = rpc.receive(sock)
            self.assertEqual(verdict, {"ok": True, "mac": rpc._mac(key, "server", hello["nonce"], mine)})

    def test_a_replayed_answer_fails_against_a_new_nonce(self):
        key, mine = connectors.default_key(), "cd" * 16
        with socket.create_connection(("127.0.0.1", self.port)) as sock:
            first = rpc.receive(sock)["nonce"]
        with socket.create_connection(("127.0.0.1", self.port)) as sock:
            rpc.receive(sock)
            rpc.send(sock, {"mac": rpc._mac(key, "client", first, mine), "nonce": mine})
            self.assertEqual(rpc.receive(sock), {"error": "unauthorized"})

    def test_a_server_that_accepts_without_the_key_is_caught(self):
        impostor = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(impostor.close)

        def greet_and_accept():
            conn, _ = impostor.accept()
            with conn:
                rpc.send(conn, {"xraybot_rpc": rpc.PROTOCOL, "nonce": "ef" * 16})
                rpc.receive(conn)
                rpc.send(conn, {"ok": True, "mac": "00" * 32})
                conn.recv(1)

        threading.Thread(target=greet_and_accept, daemon=True).start()
        with self.assertRaisesRegex(rpc.UnauthorizedError, "could not prove"):
            rpc.Proxy(impostor.getsockname(), "x").call("echo")

    def test_a_server_that_never_greets_is_reported_as_another_protocol(self):
        silent = socket.create_server(("127.0.0.1", 0))
        self.addCleanup(silent.close)
        old, rpc.HANDSHAKE_TIMEOUT_S = rpc.HANDSHAKE_TIMEOUT_S, 0.2
        self.addCleanup(setattr, rpc, "HANDSHAKE_TIMEOUT_S", old)
        with self.assertRaisesRegex(rpc.ProtocolError, "not an xraybot server"):
            rpc.Proxy(silent.getsockname(), "x").call("echo")

    def test_an_oversized_first_frame_is_refused_before_it_is_read(self):
        with socket.create_connection(("127.0.0.1", self.port)) as sock:
            rpc.receive(sock)
            sock.sendall(rpc._LENGTH.pack(1 << 40))
            with self.assertRaises((ConnectionError, OSError)):
                rpc.receive(sock)

    def test_clients_are_independent(self):
        a, b = rpc.Proxy(("127.0.0.1", self.port), "a"), rpc.Proxy(("127.0.0.1", self.port), "b")
        self.assertEqual(a.call("echo", n=1), {"n": 1})
        self.assertEqual(b.call("echo", n=2), {"n": 2})
        a.close()
        self.assertEqual(a.call("echo", n=3), {"n": 3})  # reconnects
        a.close()
        b.close()


class PolledServerTest(unittest.TestCase):
    def test_idle_runs_and_two_clients_are_served(self):
        tmp = tempfile.TemporaryDirectory()
        os.environ[connectors.KEY_ENV] = os.path.join(tmp.name, "key")
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
        probe.close()
        idles = []
        threading.Thread(
            target=rpc.serve_polled,
            args=(Echo(), ("echo",), port, lambda: idles.append(1)),
            kwargs={"log": lambda m: None},
            daemon=True,
        ).start()
        for _ in range(100):
            try:
                a = rpc.Proxy(("127.0.0.1", port), "a")
                a.call("echo")
                break
            except OSError:
                threading.Event().wait(0.02)
        b = rpc.Proxy(("127.0.0.1", port), "b")
        self.assertEqual(b.call("echo", k="v"), {"k": "v"})
        self.assertEqual(a.call("echo", k="w"), {"k": "w"})
        for _ in range(50):
            if idles:
                break
            threading.Event().wait(0.02)
        self.assertTrue(idles)
        a.close()
        b.close()
        tmp.cleanup()


if __name__ == "__main__":
    unittest.main()

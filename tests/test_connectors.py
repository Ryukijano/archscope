"""The connector specification (docs/connectors.md), and the app's Connections API built on it."""

import json
import os
import re
import stat
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from archscope import connectors, rpc
from archscope.connectors import Connector, ConnectorError, KeyRef, SavedKeys
from archscope.robot.policy_host import POLICY_METHODS, PolicyHost
from archscope.web import server
from archscope.web.app import App
from archscope.web.links import Links

SPEC = Path(__file__).resolve().parents[1] / "docs" / "connectors.md"


class Isolated(unittest.TestCase):
    """Each test gets its own config folder, so no test reads or writes the real ~/.config/archscope."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patcher = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(self.dir)})
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(connectors.KEY_ENV, None)


class SpecTest(Isolated):
    def test_every_example_in_the_specification_parses(self):
        blocks = re.findall(r"```json\n(.*?)```", SPEC.read_text(), re.S)
        self.assertGreaterEqual(len(blocks), 1)
        for block in blocks:
            links = connectors.parse(json.loads(block))
            self.assertEqual(connectors.parse(connectors.dump(links)), links)

    def test_unknown_versions_and_fields_are_refused_with_the_reason(self):
        for data, reason in [
            ({"archscope_connectors": 2}, "must be 1"),
            ({"archscope_connectors": 1, "robot": {}}, "unknown fields"),
            ({"archscope_connectors": 1, "policy": {"address": "tcp://a:1", "token": "x"}}, "unknown fields"),
            ({"archscope_connectors": 1, "policy": {"address": "http://a:1"}}, "tcp://HOST:PORT"),
            ({"archscope_connectors": 1, "policy": {"address": "tcp://a"}}, "tcp://HOST:PORT"),
            ({"archscope_connectors": 1, "stream": {"address": "http://{host}:8211/", "key": "default"}}, "no key"),
            ({"archscope_connectors": 1, "policy": {"address": "tcp://a:1", "key": "asc_abc"}}, "key must be"),
        ]:
            with self.subTest(data=data), self.assertRaisesRegex(ConnectorError, reason):
                connectors.parse(data)

    def test_a_key_written_into_a_connector_file_is_refused(self):
        with self.assertRaises(ConnectorError):
            KeyRef.parse(connectors.new_key())

    def test_new_keys_are_prefixed_and_distinct(self):
        a, b = connectors.new_key(), connectors.new_key()
        self.assertRegex(a, r"^asc_[A-Za-z0-9_-]{43}$")
        self.assertNotEqual(a, b)
        self.assertNotEqual(connectors.fingerprint(a.encode()), connectors.fingerprint(b.encode()))

    def test_key_sources_resolve(self):
        key = connectors.new_key()
        (self.dir / "k").write_text(key + "\n")
        SavedKeys().save("lab", key)
        with mock.patch.dict(os.environ, {"LAB_KEY": key}):
            for ref in ("env:LAB_KEY", f"file:{self.dir / 'k'}", "saved:lab"):
                self.assertEqual(KeyRef.parse(ref).resolve(), key.encode(), ref)
        with self.assertRaisesRegex(ConnectorError, "not set"):
            KeyRef.parse("env:ARCHSCOPE_UNSET_FOR_TEST").resolve()

    def test_key_files_are_private(self):
        connectors.default_key()
        SavedKeys().save("lab", connectors.new_key())
        for path in (connectors.default_key_file(), SavedKeys().path):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600, path)

    def test_a_raw_key_file_from_0_1_reads_as_hex_everywhere(self):
        raw = bytes(range(32))
        path = self.dir / "archscope" / "rpc.key"
        path.parent.mkdir()
        path.write_bytes(raw)
        self.assertEqual(connectors.default_key(), raw.hex().encode())
        with mock.patch.dict(os.environ, {"PASTED": raw.hex()}):
            self.assertEqual(KeyRef.parse("env:PASTED").resolve(), connectors.default_key())

    def test_the_app_key_is_not_the_link_key(self):
        self.assertNotEqual(connectors.app_key(), connectors.default_key())
        self.assertEqual(connectors.app_key(), connectors.app_key())


def serve_policy(secret: bytes) -> int:
    ready, port = threading.Event(), []
    host = PolicyHost(rpc.load_object("archscope.policies.demo:Wave")())
    threading.Thread(
        target=rpc.serve_threaded,
        args=(host, POLICY_METHODS, 0),
        kwargs={"log": lambda m: None, "ready": lambda p: (port.append(p), ready.set()), "secret": secret},
        daemon=True,
    ).start()
    ready.wait(5)
    return port[0]


class ConnectionsApiTest(Isolated):
    def setUp(self):
        super().setUp()
        self.key = connectors.new_key()
        self.policy_port = serve_policy(self.key.encode())
        self.file = self.dir / "connectors.json"
        self.app = App(runs=self.dir / "runs")
        self.links = Links(self.file)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(self.app, self.links, lambda: b"app-key"))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def call(self, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Content-Type": "application/json", **(headers or {})}
        request = urllib.request.Request(self.base + path, data, headers, method="POST" if data else "GET")
        try:
            with urllib.request.urlopen(request) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_a_wrong_key_is_reported_as_a_wrong_key(self):
        address = f"tcp://127.0.0.1:{self.policy_port}"
        status, result = self.call("/api/connectors/test", {"role": "policy", "address": address, "key": "default"})
        self.assertEqual((status, result["state"]), (200, "wrong key"))
        status, result = self.call("/api/connectors/test", {"role": "policy", "address": "tcp://127.0.0.1:9"})
        self.assertEqual(result["state"], "unreachable")

    def test_a_pasted_key_connects_is_saved_privately_and_is_never_returned(self):
        address = f"tcp://127.0.0.1:{self.policy_port}"
        status, link = self.call("/api/connectors", {"role": "policy", "address": address, "entered_key": self.key})
        self.assertEqual((status, link["state"], link["key"]), (200, "connected", "saved:policy"))
        self.assertEqual(self.app.policy.spec.name, "Wave")
        self.assertEqual(json.loads(self.file.read_text())["policy"], {"address": address, "key": "saved:policy"})
        self.assertEqual(SavedKeys().get("policy"), self.key.encode())
        for path in ("/api/connectors", "/api/config"):
            self.assertNotIn(self.key, json.dumps(self.call(path)[1]), path)
        self.assertNotIn(self.key, self.file.read_text())

    def test_a_server_on_a_0_1_key_accepts_its_key_pasted_as_printed(self):
        path = self.dir / "old.key"
        path.write_bytes(bytes(range(32)))
        printed = KeyRef.parse(f"file:{path}").resolve().decode()  # what `archscope key show file:...` prints
        port = serve_policy(printed.encode())
        address = f"tcp://127.0.0.1:{port}"
        _, result = self.call("/api/connectors/test", {"role": "policy", "address": address, "entered_key": printed})
        self.assertEqual(result["state"], "connected")

    def test_a_wrong_pasted_key_changes_nothing(self):
        address = f"tcp://127.0.0.1:{self.policy_port}"
        self.call("/api/connectors", {"role": "policy", "address": address, "entered_key": self.key})
        status, _ = self.call("/api/connectors", {"role": "policy", "address": address, "entered_key": "asc_wrong"})
        self.assertEqual(status, 409)
        self.assertEqual(SavedKeys().get("policy"), self.key.encode())  # the good key is still saved
        _, links = self.call("/api/connectors")
        self.assertEqual((links[1]["state"], links[1]["key"]), ("connected", "saved:policy"))
        self.assertEqual(self.app.policy.spec.name, "Wave")

    def test_a_failed_test_reports_the_fingerprint_it_tried(self):
        address = f"tcp://127.0.0.1:{self.policy_port}"
        _, result = self.call("/api/connectors/test", {"role": "policy", "address": address})
        self.assertEqual(result["state"], "wrong key")
        self.assertEqual(result["fingerprint"], connectors.fingerprint(connectors.default_key()))

    def test_a_form_post_or_another_site_cannot_change_connections(self):
        body = json.dumps({"role": "stream", "address": "http://evil/"}).encode()
        form = urllib.request.Request(self.base + "/api/connectors", body, {"Content-Type": "text/plain"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(form)
        self.assertEqual(caught.exception.code, 415)
        status, _ = self.call("/api/connectors", json.loads(body), {"Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        self.assertIsNone(self.app.stream_url)

    def test_another_machine_needs_the_app_key_to_change_connections(self):
        body = {"role": "stream", "address": "http://{host}:8211/"}
        with mock.patch.object(server, "_is_loopback", return_value=False):
            self.assertEqual(self.call("/api/connectors", body)[0], 403)
            self.assertEqual(self.call("/api/connectors", body, {server.KEY_HEADER: "wrong"})[0], 403)
            self.assertEqual(self.call("/api/connectors", body, {server.KEY_HEADER: "app-key"})[0], 200)
            self.assertEqual(self.call("/api/connectors")[0], 200)  # reading the state needs no key
        self.assertEqual(self.app.stream_url, "http://{host}:8211/")

    def test_links_from_a_file_open_at_startup(self):
        address = f"tcp://127.0.0.1:{self.policy_port}"
        SavedKeys().save("lab", self.key)
        links = Links(
            None,
            connectors.parse(
                {
                    "archscope_connectors": 1,
                    "policy": {"address": address, "key": "saved:lab"},
                    "stream": {"address": "http://{host}:8211/"},
                }
            ),
        )
        links.open_all(self.app)
        self.assertEqual([s["state"] for s in links.status()], ["not set", "connected", "set"])
        self.assertEqual(self.app.stream_url, "http://{host}:8211/")

    def test_a_link_that_fails_at_startup_is_reported_not_fatal(self):
        links = Links(None, {"policy": Connector("policy", "tcp://127.0.0.1:9")})
        links.open_all(self.app)
        self.assertEqual(links.status()[1]["state"], "unreachable")
        self.assertIsNone(self.app.policy)


if __name__ == "__main__":
    unittest.main()

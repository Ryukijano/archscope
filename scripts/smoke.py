"""Start `archscope demo`, run a short episode over HTTP and check it finished.

Used by CI against a no-torch install; also handy after any local change:
    python scripts/smoke.py [--archscope PATH] [--port N]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request


def call(port: int, path: str, body: dict | None = None) -> dict:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.loads(response.read())


def wait(predicate, seconds: float, what: str) -> float:
    start = time.monotonic()
    while time.monotonic() - start < seconds:
        try:
            if predicate():
                return time.monotonic() - start
        except OSError:
            pass
        time.sleep(0.05)
    raise SystemExit(f"timed out after {seconds:.0f} s waiting for {what}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archscope", default="archscope")
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args()
    process = subprocess.Popen([args.archscope, "demo", "--port", str(args.port), "--runs", "/tmp/archscope-smoke"])
    try:
        up = wait(lambda: call(args.port, "/api/config") is not None, 30, "the page")
        config = call(args.port, "/api/config")
        call(args.port, "/api/run", {"prompt": "smoke test", "chunks": 3})
        ran = wait(lambda: call(args.port, "/api/state")["status"] in ("done", "stopped", "error"), 60, "the episode")
        state = call(args.port, "/api/state")
        if state["status"] == "error" or not state["steps"]:
            raise SystemExit(f"episode did not run: {state['status']} {state.get('error')}")
        print(f"page up in {up:.2f} s, {len(state['steps'])} steps in {ran:.2f} s, policy {config['policy']['name']}")
    finally:
        process.terminate()
        process.wait(10)


if __name__ == "__main__":
    sys.exit(main())

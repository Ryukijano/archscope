"""Start `archscope demo`, run a short episode over HTTP and check it finished.

Used by CI; also handy after any local change. The first run downloads the checkpoint, so it may take minutes:
    python scripts/smoke.py [aloha|libero] [--archscope PATH] [--port N] [--chunks N]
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
    parser.add_argument("preset", nargs="?", default="aloha")
    parser.add_argument("--archscope", default="archscope")
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--chunks", type=int, default=2)
    args = parser.parse_args()
    command = [args.archscope, "demo", args.preset, "--port", str(args.port), "--runs", "/tmp/archscope-smoke"]
    process = subprocess.Popen(command)
    try:
        up = wait(lambda: call(args.port, "/api/config") is not None, 900, "the page")
        config = call(args.port, "/api/config")
        if config["problems"]:
            raise SystemExit(f"the policy cannot drive this robot: {config['problems']}")
        call(args.port, "/api/run", {"prompt": config["station"]["suggested_prompt"], "chunks": args.chunks})
        ran = wait(lambda: call(args.port, "/api/state")["status"] in ("done", "stopped", "error"), 900, "the episode")
        state = call(args.port, "/api/state")
        if state["status"] == "error" or not state["steps"]:
            raise SystemExit(f"episode did not run: {state['status']} {state.get('error')}")
        actions = sum(len(s["chunk"] or []) for s in state["steps"])
        print(
            f"page up in {up:.1f} s; {len(state['steps'])} turns, {actions} actions in {ran:.1f} s; "
            f"policy {config['policy']['name']} on {config['station']['simulator']}"
        )
    finally:
        process.terminate()
        process.wait(10)


if __name__ == "__main__":
    sys.exit(main())

"""archscope command line.

    archscope summary Qwen/Qwen3-0.6B          # the model as a folded table, no weights downloaded
    archscope view Qwen/Qwen3-0.6B             # the same, as a web page
    archscope demo                             # fake robot + demo policy, no GPU or simulator
    archscope policy my_policy.py:MyPolicy     # serve a policy (often in its own Python env)
    archscope serve --station-port 8796 --policy-port 8797   # the app against a simulator and a policy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _web_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 to allow other machines)")
    p.add_argument("--port", type=int, default=8798)
    p.add_argument("--runs", type=Path, default=Path("runs"), help="where episodes are saved")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="archscope")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("summary", help="print a model's folded structure")
    p.add_argument("model", help="Hugging Face id or local folder")
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--trust-remote-code", action="store_true")

    p = sub.add_parser("view", help="architecture page for a model")
    p.add_argument("model")
    p.add_argument("--trust-remote-code", action="store_true")
    _web_args(p)

    p = sub.add_parser("demo", help="the full app on a fake robot, CPU only")
    p.add_argument("--policy", default="archscope.policies.demo:TinyVisuomotor", help="or archscope.policies.demo:Wave (no torch)")
    _web_args(p)

    p = sub.add_parser("policy", help="serve a policy over RPC")
    p.add_argument("spec")
    p.add_argument("--port", type=int, default=8797)
    p.add_argument("--no-warmup", action="store_true")

    p = sub.add_parser("serve", help="the app against a running station and policy")
    p.add_argument("--station-port", type=int, default=8796)
    p.add_argument("--policy-port", type=int, help="a policy served by `archscope policy`")
    p.add_argument("--policy", help="or a policy to load in this process, module:Class")
    p.add_argument("--embodiment", help="robot adapter module:Class (default: the one the station names)")
    p.add_argument("--stream-url", help="optional interactive stream page, e.g. http://{host}:8211/")
    _web_args(p)

    args = parser.parse_args(argv)
    if args.cmd == "summary":
        from archscope.summary import build_meta, summary

        try:
            model = build_meta(args.model, args.trust_remote_code)
        except (ImportError, OSError, ValueError) as exc:
            sys.exit(f"could not build {args.model}: {str(exc).strip().splitlines()[0]}")
        print(summary(model, args.depth))
    elif args.cmd == "view":
        from archscope.summary import build_meta
        from archscope.tree import build_tree
        from archscope.web.server import App, serve

        tree = build_tree(build_meta(args.model, args.trust_remote_code))
        graph = {"name": args.model, "params": tree["params"], "modules": tree["modules"], "groups": tree["groups"],
                 "nodes": {p: {**n, "in": None, "out": None, "first_call": i} for i, (p, n) in enumerate(tree["nodes"].items())},
                 "order": list(tree["nodes"])}
        serve(App(graph=graph, runs=args.runs), args.host, args.port)
    elif args.cmd == "demo":
        from archscope.robot.fake import FakeStation
        from archscope.robot.policy_host import LocalPolicy
        from archscope.robot.station import SharedStation
        from archscope.web.server import App, serve

        serve(App(SharedStation(local=FakeStation()), LocalPolicy(args.policy), runs=args.runs), args.host, args.port)
    elif args.cmd == "policy":
        from archscope.robot.policy_host import main as policy_main

        policy_main([args.spec, "--port", str(args.port), *(["--no-warmup"] if args.no_warmup else [])])
    elif args.cmd == "serve":
        from archscope.robot.policy_host import LocalPolicy, RemotePolicy
        from archscope.robot.station import SharedStation
        from archscope.web.server import App, serve

        if bool(args.policy_port) == bool(args.policy):
            sys.exit("give exactly one of --policy-port or --policy")
        policy = RemotePolicy(args.policy_port) if args.policy_port else LocalPolicy(args.policy)
        app = App(SharedStation(port=args.station_port), policy, args.embodiment, runs=args.runs, stream_url=args.stream_url)
        serve(app, args.host, args.port)


if __name__ == "__main__":
    main()

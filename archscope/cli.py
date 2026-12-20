"""archscope command line; the one place where stations, robot adapters, policies and the web app are wired together.

archscope summary Qwen/Qwen3.5-9B            # the model as a folded table, no weights downloaded
archscope view Qwen/Qwen3.5-9B               # the same, as a web page
archscope demo                               # fake robot and demo policy, no GPU or simulator
archscope policy my_policy.py:MyPolicy       # serve a policy (often from its own Python environment)
archscope serve --station-port 8796 --policy-port 8797
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _web_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 lets other machines connect")
    parser.add_argument("--port", type=int, default=8798)
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="where episodes are saved")
    parser.add_argument("--open", action="store_true", help="open the page in a browser")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="archscope", description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("summary", help="print a model's structure with repeated layers folded")
    p.add_argument("model", help="Hugging Face model id or local folder")
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--html", type=Path, help="also write the interactive architecture view to this file")

    p = commands.add_parser("view", help="a model's structure as a web page")
    p.add_argument("model")
    p.add_argument("--trust-remote-code", action="store_true")
    _web_options(p)

    p = commands.add_parser("demo", help="the full app on a fake robot, CPU only")
    p.add_argument(
        "--policy",
        help="module:Class; default TinyVisuomotor (a small torch network), or Wave when torch is not installed",
    )
    _web_options(p)

    p = commands.add_parser("policy", help="serve a policy to the app")
    p.add_argument("spec", help="module:Class or path/to/file.py:Class")
    p.add_argument("--port", type=int, default=8797)
    p.add_argument("--no-warmup", action="store_true")

    p = commands.add_parser("serve", help="the app against a running station and policy")
    p.add_argument("--station-port", type=int, default=8796)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--policy-port", type=int, help="a policy served by `archscope policy`")
    source.add_argument("--policy", help="a policy to load in this process, module:Class")
    p.add_argument("--embodiment", help="robot adapter module:Class; default: the one the station names")
    p.add_argument("--stream-url", help="an interactive stream page to offer, e.g. http://{host}:8211/")
    _web_options(p)
    return parser


def _summary(args: argparse.Namespace) -> None:
    from archscope.summary import build_meta, summary

    try:
        model = build_meta(args.model, args.trust_remote_code)
    except (ImportError, OSError, ValueError) as exc:
        sys.exit(f"could not build {args.model}: {str(exc).strip().splitlines()[0]}")
    print(summary(model, args.depth))
    if args.html:
        from archscope.export import standalone_html
        from archscope.graph import graph_payload
        from archscope.tree import build_tree

        args.html.write_text(standalone_html(graph_payload(args.model, build_tree(model))))
        print(f"wrote {args.html}")


def _view(args: argparse.Namespace) -> None:
    from archscope.graph import graph_payload
    from archscope.summary import build_meta
    from archscope.tree import build_tree
    from archscope.web.app import App
    from archscope.web.server import serve

    graph = graph_payload(args.model, build_tree(build_meta(args.model, args.trust_remote_code)))
    serve(App(graph=graph, runs=args.runs), args.host, args.port, args.open)


def _app(station, policy, embodiment_spec: str | None, args: argparse.Namespace, stream_url: str | None = None) -> None:
    from archscope.rpc import load_object
    from archscope.web.app import App, ConnectedPolicy, ConnectedRobot
    from archscope.web.server import serve

    info = station.info()
    spec = embodiment_spec or info.embodiment
    if not spec:
        sys.exit("the station names no robot adapter; pass --embodiment module:Class")
    robot = ConnectedRobot(station, load_object(spec)(info))
    app = App(robot, ConnectedPolicy(policy, policy.info()), policy.graph(), args.runs, stream_url)
    serve(app, args.host, args.port, args.open)


def _demo_policy() -> str:
    from importlib.util import find_spec

    if find_spec("torch") is not None:
        return "archscope.policies.demo:TinyVisuomotor"
    print("torch is not installed: using the numpy Wave policy (pip install 'archscope[torch]' for a real network)")
    return "archscope.policies.demo:Wave"


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "summary":
        _summary(args)
    elif args.command == "view":
        _view(args)
    elif args.command == "policy":
        from archscope.robot.policy_host import main as serve_policy

        serve_policy([args.spec, "--port", str(args.port), *(["--no-warmup"] if args.no_warmup else [])])
    elif args.command == "demo":
        from archscope.robot.fake import FakeStation
        from archscope.robot.policy_host import PolicyHost
        from archscope.rpc import load_object

        _app(FakeStation(), PolicyHost(load_object(args.policy or _demo_policy())()), None, args)
    elif args.command == "serve":
        from archscope.robot.policy_host import PolicyHost, RemotePolicy
        from archscope.robot.station import RemoteStation
        from archscope.rpc import load_object

        policy = RemotePolicy(args.policy_port) if args.policy_port else PolicyHost(load_object(args.policy)())
        _app(RemoteStation(args.station_port), policy, args.embodiment, args, args.stream_url)


if __name__ == "__main__":
    main()

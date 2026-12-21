"""archscope command line; the one place where stations, robot adapters, policies and the web app are wired together.

archscope summary Qwen/Qwen3.5-9B            # the model as a folded table, no weights downloaded
archscope view Qwen/Qwen3.5-9B               # the same, as a web page
archscope demo                               # fake robot and demo policy, no GPU or simulator
archscope policy my_policy.py:MyPolicy       # serve a policy (often from its own Python environment)
archscope serve --station tcp://127.0.0.1:8796 --policy tcp://127.0.0.1:8797
archscope connectors check                   # test every link in the connector file
archscope key show                           # this user's link key, for the other end of a link
archscope key app                            # the key another machine needs to change the app's connections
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
    p.add_argument("--host", default="127.0.0.1", help="address to listen on; 0.0.0.0 for every interface")
    p.add_argument("--key", default="default", help="default, env:NAME, file:PATH or saved:NAME (docs/connectors.md)")
    p.add_argument("--no-warmup", action="store_true")

    p = commands.add_parser("serve", help="the app, linked to a station, a policy and a stream by connectors")
    _connectors_option(p)
    p.add_argument("--station", metavar="tcp://HOST:PORT", help="overrides the connector file's station address")
    p.add_argument(
        "--policy", metavar="tcp://HOST:PORT|module:Class", help="a policy server, or a policy to load in this process"
    )
    p.add_argument("--stream", metavar="URL", help="the simulator's stream page, e.g. http://{host}:8211/")
    p.add_argument("--embodiment", help="robot adapter module:Class; default: the one the station names")
    _web_options(p)

    p = commands.add_parser("connectors", help="check a connector file and test each of its links")
    p.add_argument("action", choices=["check"])
    _connectors_option(p)

    p = commands.add_parser("key", help="show a key, print the app's key, or write a new key file")
    keys = p.add_subparsers(dest="action", required=True)
    k = keys.add_parser("show", help="print a key and its fingerprint")
    k.add_argument("ref", nargs="?", default="default", help="default, env:NAME, file:PATH or saved:NAME")
    k = keys.add_parser("new", help="write a new key to a file only you can read")
    k.add_argument("file", type=Path)
    keys.add_parser("app", help="print the key another machine sends to change the app's connections")
    return parser


def _connectors_option(parser: argparse.ArgumentParser) -> None:
    from archscope.connectors import config_dir

    parser.add_argument(
        "--connectors",
        type=Path,
        default=config_dir() / "connectors.json",
        help="connector file (docs/connectors.md); default %(default)s",
    )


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


def _app(app_parts: dict, links, args: argparse.Namespace) -> None:
    from archscope.connectors import app_key
    from archscope.web.app import App
    from archscope.web.server import serve

    app = App(runs=args.runs, **app_parts)
    links.open_all(app)
    for state in links.status():
        if state["state"] != "not set":
            key = f" key {state['key']} ({state['fingerprint']})" if state["fingerprint"] else ""
            print(f"[archscope] {state['role']}: {state['state']} {state['address']}{key} {state['detail']}".rstrip())
    serve(app, args.host, args.port, args.open, links=links, app_key=app_key)


def _serve(args: argparse.Namespace) -> None:
    from archscope import connectors
    from archscope.connectors import Connector, ConnectorError, Role
    from archscope.robot.policy_host import PolicyHost
    from archscope.rpc import load_object
    from archscope.web.app import ConnectedPolicy
    from archscope.web.links import Links

    try:
        found = connectors.load(args.connectors) if args.connectors.exists() else {}
        flags: tuple[tuple[Role, str | None], ...] = (
            ("station", args.station),
            ("policy", args.policy),
            ("stream", args.stream),
        )
        for role, address in flags:
            if address is None or (role == "policy" and not address.startswith("tcp://")):
                continue
            previous = found.get(role)
            found[role] = Connector(role, address, previous.key if previous else None)
    except ConnectorError as exc:
        sys.exit(f"{args.connectors}: {exc}")
    parts: dict = {}
    in_process: dict[Role, str] = {}
    if args.policy and not args.policy.startswith("tcp://"):
        host = PolicyHost(load_object(args.policy)())
        parts = {"policy": ConnectedPolicy(host, host.info()), "graph": host.graph()}
        in_process["policy"] = f"{host.spec.name} (in this process)"
        found.pop("policy", None)
    _app(parts, Links(args.connectors, found, args.embodiment, in_process=in_process), args)


def _connectors_check(args: argparse.Namespace) -> None:
    from archscope import connectors
    from archscope.connectors import ConnectorError
    from archscope.web.links import OK_STATES, Links

    try:
        found = connectors.load(args.connectors)
    except (ConnectorError, OSError) as exc:
        sys.exit(f"{args.connectors}: {exc}")
    links = Links(None, found)
    failed = False
    for role, connector in found.items():
        result = links.test(connector)
        failed |= result["state"] not in OK_STATES
        key = f" key {connector.key} {result.get('fingerprint', '')}".rstrip() if connector.key else ""
        print(f"{role:8} {result['state']:13} {connector.address}{key}  {result['detail']}")
    sys.exit(1 if failed else 0)


def _key(args: argparse.Namespace) -> None:
    from archscope.connectors import ConnectorError, KeyRef, fingerprint, new_key

    if args.action == "new":
        if args.file.exists():
            sys.exit(f"{args.file} exists; choose another name")
        from archscope.connectors import write_private

        key = new_key()
        write_private(args.file, (key + "\n").encode())
        print(
            f"wrote a new key to {args.file} (fingerprint {fingerprint(key.encode())}); refer to it as file:{args.file}"
        )
        return
    if args.action == "app":
        from archscope.connectors import app_key

        print(app_key().decode())
        return
    try:
        secret = KeyRef.parse(args.ref).resolve()
    except ConnectorError as exc:
        sys.exit(str(exc))
    print(secret.decode())
    print(f"fingerprint {fingerprint(secret)}", file=sys.stderr)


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

        forwarded = [args.spec, "--port", str(args.port), "--host", args.host, "--key", args.key]
        serve_policy(forwarded + (["--no-warmup"] if args.no_warmup else []))
    elif args.command == "demo":
        from archscope.robot.fake import FakeStation, PlanarArms
        from archscope.robot.policy_host import PolicyHost
        from archscope.rpc import load_object
        from archscope.web.app import ConnectedPolicy, ConnectedRobot
        from archscope.web.links import Links

        station = FakeStation()
        host = PolicyHost(load_object(args.policy or _demo_policy())())
        parts = {
            "robot": ConnectedRobot(station, PlanarArms(station.info())),
            "policy": ConnectedPolicy(host, host.info()),
            "graph": host.graph(),
        }
        _app(
            parts,
            Links(
                None,
                in_process={
                    "station": "fake planar arms (in this process)",
                    "policy": f"{host.spec.name} (in this process)",
                },
            ),
            args,
        )
    elif args.command == "serve":
        _serve(args)
    elif args.command == "connectors":
        _connectors_check(args)
    elif args.command == "key":
        _key(args)


if __name__ == "__main__":
    main()

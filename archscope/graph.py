"""The architecture payload the web page draws: the module tree, repeated stacks, and (once a forward pass was
recorded) execution order and tensor shapes."""

from __future__ import annotations

from typing import Any


def graph_payload(name: str, tree: dict[str, Any], recorder: Any = None) -> dict[str, Any]:
    order = list(recorder.order) if recorder is not None else list(tree["nodes"])
    rank = {path: i for i, path in enumerate(order)}
    io = recorder.io if recorder is not None else {}
    nodes = {
        path: {
            **node,
            "in": io.get(path, {}).get("in"),
            "out": io.get(path, {}).get("out"),
            "first_call": rank.get(path),
        }
        for path, node in tree["nodes"].items()
    }
    return {
        "name": name,
        "params": tree["params"],
        "modules": tree["modules"],
        "groups": tree["groups"],
        "nodes": nodes,
        "order": order,
    }

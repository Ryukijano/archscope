"""``torch.summary``, but it folds repeated layers, names what each part is, and works on a 9B model in a second.

Hugging Face models are built on the meta device, so no weights are downloaded
or allocated: only ``config.json`` is fetched.
"""

from __future__ import annotations

from archscope.tree import build_tree


def build_meta(model_id: str, trust_remote_code: bool = False):
    """A Hugging Face model with its real structure and no memory: parameters live on the meta device."""
    import torch
    import transformers
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    # The class the checkpoint was saved from comes first: a generic Auto head can pick a
    # different variant (Whisper's causal-LM head is its decoder alone).
    named = [arch for arch in getattr(config, "architectures", None) or () if hasattr(transformers, arch)]
    first_error: Exception | None = None
    with torch.device("meta"):
        for name in named:
            try:
                return getattr(transformers, name)(config)
            except Exception as exc:  # any failure here falls back to the Auto classes below
                first_error = first_error or exc
        for name in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"):
            auto = getattr(transformers, name, None)
            if auto is None:
                continue
            try:
                return auto.from_config(config, trust_remote_code=trust_remote_code)
            except (ValueError, KeyError) as exc:
                first_error = first_error or exc
    raise ValueError(f"no class builds {model_id}: {first_error}")


def _fmt(n: int) -> str:
    for unit, size in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if n >= size:
            return f"{n / size:.2f}{unit}"
    return str(n)


def summarize(tree: dict, depth: int = 3) -> str:
    """A table of the module tree to ``depth``, with each repeated stack shown once as ``N × [pattern]``."""
    nodes = tree["nodes"]
    groups = {g["container"]: g for g in tree["groups"] if len(g["members"]) > 1}
    rows = [("module", "class", "kind", "params")]
    holds: dict[str, bool] = {}

    def holds_repeat(path: str) -> bool:  # stacks are always shown, however deep they sit
        if path not in holds:
            holds[path] = path in groups or any(holds_repeat(c) for c in nodes[path]["children"])
        return holds[path]

    def walk(path: str, level: int) -> None:
        for child in nodes[path]["children"]:
            node = nodes[child]
            indent = "  " * level
            if child in groups:
                g = groups[child]
                rows.append((f"{indent}{node['name']}", g["formula"], "repeat", _fmt(node["params"])))
                if not g["clean"]:
                    rows.append((f"{indent}  ! pattern breaks at", ", ".join(map(str, g["breaks"])), "", ""))
                first = g["members"][: g["period"]]
                if level + 1 < depth:
                    for m in first:
                        sub = nodes[m]
                        rows.append(
                            (
                                f"{indent}  {sub['name']} (one of {g['repeats'] or '?'})",
                                sub["label"],
                                sub["kind"],
                                _fmt(sub["params"]),
                            )
                        )
                        if level + 2 < depth:
                            walk(m, level + 2)
            else:
                rows.append((f"{indent}{node['name']}", node["label"], node["kind"], _fmt(node["params"])))
                if level + 1 < depth or holds_repeat(child):
                    walk(child, level + 1)

    walk("", 0)
    widths = [max(len(r[i]) for r in rows) for i in range(4)]
    line = lambda r: "  ".join(
        c.ljust(w) if i < 3 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True))
    )
    out = [line(rows[0]), "-" * (sum(widths) + 6), *map(line, rows[1:]), "-" * (sum(widths) + 6)]
    tied = tree.get("params_tied", 0)
    note = f" ({_fmt(tied)} tied weights counted once)" if tied else ""
    out.append(f"total {tree['params']:,} parameters in {tree['modules']} modules{note}")
    return "\n".join(out)


def summary(model, depth: int = 3) -> str:
    """For a module you already have: ``print(archscope.summary(model))``."""
    return summarize(build_tree(model), depth)

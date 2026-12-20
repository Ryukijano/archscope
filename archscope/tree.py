"""The architecture of any torch.nn.Module as plain data: a module tree, repeated stacks, kinds.

Nothing here knows a model family. Kinds come from class-name patterns, and
repeated layers are found by structural signature, so a hybrid stack like
``[DeltaNet, DeltaNet, DeltaNet, Attention] x 8`` is discovered, not declared.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter

# (kind, pattern on the class name, then on the attribute name); first match wins
KIND_RULES = [
    ("position", r"rotary|rope|pos_?embed|position"),
    ("embedding", r"embed"),
    ("attention", r"attention|attn(?!_?norm)|selfattn"),
    ("recurrent", r"deltanet|delta|mamba|ssm|rwkv|recurren|linear_?attn|retention|gru|lstm"),
    ("mlp", r"mlp|feedforward|ffn|swiglu|expert|moe"),
    ("norm", r"norm"),
    ("conv", r"conv"),
    ("head", r"lm_head|head$|classifier"),
    ("activation", r"silu|gelu|relu|activation|act_fn|tanh|sigmoid"),
    ("dropout", r"dropout"),
    ("vision", r"vision|visual|vit\b|patch|merger"),
    ("linear", r"^linear$"),
]


GENERIC_CLASSES = {"Linear", "Sequential", "ModuleList", "ModuleDict", "Identity", "Conv1d", "Conv2d", "Conv3d"}


def kind_of(cls: str, name: str) -> str:
    """A descriptive class name decides; for generic blocks (``Linear``...) the attribute name goes first."""
    order = (name, cls) if cls in GENERIC_CLASSES else (cls, name)
    for text in order:
        for kind, pattern in KIND_RULES:
            if re.search(pattern, text, re.I):
                return kind
    return "block"


def short_class(cls: str) -> str:
    """Drop a model-family prefix such as ``Qwen3_5`` or ``Llama4``: ``Qwen3_5GatedDeltaNet`` -> ``GatedDeltaNet``."""
    stripped = re.sub(r"^[A-Z][A-Za-z]*\d+(?:_\d+)*(?=[A-Z])", "", cls)
    return stripped or cls


def build_tree(model) -> dict:
    """Every named module with its class, kind, own weights, and parameter totals."""
    nodes: dict[str, dict] = {}
    first_owner: dict[int, str] = {}  # tied weights (an output head sharing the embedding) are counted once in totals
    for full, param in model.named_parameters(remove_duplicate=False):
        first_owner.setdefault(id(param), full)
    for path, module in model.named_modules():
        cls = type(module).__name__
        name = path.rsplit(".", 1)[-1] if path else "model"
        own = []
        for n, p in module.named_parameters(recurse=False):
            tensor = {
                "name": n,
                "shape": list(p.shape),
                "dtype": str(p.dtype).replace("torch.", ""),
                "params": p.numel(),
            }
            owner = first_owner.get(id(p), "")
            if owner != (f"{path}.{n}" if path else n):
                tensor["tied_to"] = owner
            own.append(tensor)
        nodes[path] = {
            "path": path,
            "name": name,
            "cls": cls,
            "label": short_class(cls),
            "kind": kind_of(cls, name),
            "parent": path.rsplit(".", 1)[0] if "." in path else ("" if path else None),
            "children": [f"{path}.{c}" if path else c for c, _ in module.named_children()],
            "params_own": sum(t["params"] for t in own),
            "tensors": own,
        }
    for path in sorted(nodes, key=lambda p: -p.count(".") if p else 1):  # leaves first, root last
        node = nodes[path]
        node["params"] = node["params_own"] + sum(nodes[c]["params"] for c in node["children"])
    _signatures(nodes, "")
    groups = find_repeats(nodes)
    unique = sum(p.numel() for p in model.parameters())
    return {
        "nodes": nodes,
        "groups": groups,
        "params": unique,
        "params_tied": nodes[""]["params"] - unique,
        "modules": len(nodes) - 1,
    }


def _signatures(nodes: dict, path: str) -> str:
    """Structural signature: class, own weight shapes, and the children's signatures in order."""
    node = nodes[path]
    parts = [node["cls"], *(f"{t['name']}{t['shape']}" for t in node["tensors"])]
    parts += [f"{c.rsplit('.', 1)[-1]}={_signatures(nodes, c)}" for c in node["children"]]
    node["sig"] = hashlib.sha1("|".join(parts).encode()).hexdigest()[:10]
    return node["sig"]


def _member_label(nodes: dict, member: str, members: list[str]) -> str:
    """Name a repeated member by what sets it apart from its siblings (e.g. its mixer), else by its class."""
    node = nodes[member]
    sibling_children = Counter(c.rsplit(".", 1)[-1] for m in members for c in nodes[m]["children"])
    distinct = [c for c in node["children"] if sibling_children[c.rsplit(".", 1)[-1]] < len(members)]
    if distinct:
        return nodes[distinct[0]]["label"]
    return node["label"]


def _period(sigs: list[str]) -> tuple[int, list[int]] | None:
    """Smallest period that tiles ``sigs``, allowing a few odd members once there are 3+ repeats.

    Returns (period, indices that break it), or None when nothing repeats.
    """
    n = len(sigs)
    for p in range(1, n // 2 + 1):
        if n % p:
            continue
        majority = [Counter(sigs[j::p]).most_common(1)[0][0] for j in range(p)]
        bad = [i for i in range(n) if sigs[i] != majority[i % p]]
        if not bad or (n // p >= 3 and len(bad) <= max(1, n // 8)):
            return p, bad
    return None


def find_repeats(nodes: dict) -> list[dict]:
    """Containers whose numbered children repeat a pattern: ``8 × [DeltaNet ×3, Attention]``, odd members listed."""
    groups = []
    for path, node in nodes.items():
        kids = node["children"]
        if len(kids) < 2 or not all(k.rsplit(".", 1)[-1].isdigit() for k in kids):
            continue
        found = _period([nodes[k]["sig"] for k in kids])
        if found is None:
            continue  # e.g. an nn.Sequential of different layers: a pipeline, not a stack
        period, breaks = found
        labels = [_member_label(nodes, k, kids) for k in kids]
        pattern = _compress(labels[:period])
        groups.append(
            {
                "container": path,
                "members": kids,
                "member_labels": labels,
                "period": period,
                "repeats": len(kids) // period,
                "formula": f"{len(kids) // period} × [{pattern}]" if period > 1 else f"{len(kids)} × [{labels[0]}]",
                "clean": not breaks,
                "breaks": breaks,
            }
        )
    return groups


def _compress(labels: list[str]) -> str:
    out, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        out.append(labels[i] if j == i else f"{labels[i]} ×{j - i + 1}")
        i = j + 1
    return ", ".join(out)

"""Forward hooks that record a model's execution: call order, input/output shapes, and activation strength.

One GPU scalar per module per call is kept (the peak RMS of its output); the
activation tensors themselves are never retained, so recording a 9B model's
forward costs a few hundred small kernels, not memory.
"""

from __future__ import annotations

import torch


def _first_tensor(value):
    if torch.is_tensor(value):
        return value
    if isinstance(value, (tuple, list)):
        for item in value:
            found = _first_tensor(item)
            if found is not None:
                return found
    for name in ("logits", "last_hidden_state", "pooler_output"):
        found = getattr(value, name, None)
        if torch.is_tensor(found):
            return found
    return None


def _shapes(args, kwargs) -> list:
    out = [list(a.shape) for a in args if torch.is_tensor(a)]
    out += [list(v.shape) for v in kwargs.values() if torch.is_tensor(v)]
    return out[:4]


class Recorder:
    """Attach once; call ``start()`` before a forward/generate and ``stop()`` after to read the overlay."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.paths = [p for p, _ in model.named_modules() if p]
        self.index = {p: i for i, p in enumerate(self.paths)}
        self.order: list[str] = []  # first-call execution order, kept from the first recorded pass
        self.io: dict[str, dict] = {}
        self.active = False
        self._peak: dict[str, torch.Tensor] = {}
        self._calls: dict[str, int] = {}
        for path, module in model.named_modules():
            if path:
                module.register_forward_hook(self._hook(path), with_kwargs=True)

    def _hook(self, path: str):
        def hook(_module, args, kwargs, output) -> None:  # returns None: never replaces the output
            if not self.active:
                return
            self._calls[path] = self._calls.get(path, 0) + 1
            if path not in self.io:
                out = _first_tensor(output)
                self.io[path] = {"in": _shapes(args, kwargs), "out": list(out.shape) if out is not None else None}
                self.order.append(path)
            out = _first_tensor(output)
            if out is None or not out.is_floating_point() or out.numel() == 0:
                return
            rms = out.detach().float().pow(2).mean().sqrt()
            prev = self._peak.get(path)
            self._peak[path] = rms if prev is None else torch.maximum(prev, rms)

        return hook

    def start(self) -> None:
        self._peak, self._calls, self.active = {}, {}, True

    def stop(self) -> dict:
        """The overlay for the recorded pass: peak output RMS and call count per module."""
        self.active = False
        names = list(self._peak)
        values = torch.stack([self._peak[n].reshape(()) for n in names]).cpu().tolist() if names else []
        return {"rms": {n: round(float(v), 5) for n, v in zip(names, values, strict=True)}, "calls": dict(self._calls)}

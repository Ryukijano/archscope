import unittest

import torch
from torch import nn

from archscope import Recorder, build_tree, short_class


class Mix(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        return self.proj(x)


class ToyDeltaNet(Mix):
    pass


class ToyAttention(Mix):
    pass


class Layer(nn.Module):
    def __init__(self, d, full: bool, wide: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        if full:
            self.self_attn = ToyAttention(d)
        else:
            self.linear_attn = ToyDeltaNet(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * wide), nn.SiLU(), nn.Linear(d * wide, d))

    def forward(self, x):
        mixer = self.self_attn if hasattr(self, "self_attn") else self.linear_attn
        x = x + mixer(self.norm(x))
        return x + self.mlp(x)


class Toy(nn.Module):
    def __init__(self, perturb: int | None = None, n_layers: int = 8):
        super().__init__()
        self.embed_tokens = nn.Embedding(10, 8)
        self.layers = nn.ModuleList(Layer(8, full=(i % 4 == 3), wide=8 if i == perturb else 4) for i in range(n_layers))
        self.lm_head = nn.Linear(8, 10)

    def forward(self, ids):
        x = self.embed_tokens(ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(x)


class TreeTest(unittest.TestCase):
    def group(self, model):
        return next((g for g in build_tree(model)["groups"] if g["container"] == "layers"), None)

    def test_hybrid_stack_is_discovered(self):
        g = self.group(Toy())
        self.assertEqual(g["formula"], "2 × [ToyDeltaNet ×3, ToyAttention]")
        self.assertTrue(g["clean"])

    def test_one_changed_layer_breaks_the_pattern(self):
        g = self.group(Toy(perturb=5))
        self.assertTrue(g is None or not g["clean"])  # two repeats with one odd: not called a clean 2 ×

    def test_odd_layer_is_named_in_a_long_stack(self):
        g = self.group(Toy(perturb=5, n_layers=16))
        self.assertEqual(g["formula"], "4 × [ToyDeltaNet ×3, ToyAttention]")
        self.assertFalse(g["clean"])
        self.assertEqual(g["breaks"], [5])

    def test_a_pipeline_is_not_a_stack(self):
        seq = nn.Sequential(nn.Conv2d(3, 4, 3), nn.GELU(), nn.Flatten(), nn.Linear(4, 2))
        self.assertEqual(build_tree(seq)["groups"], [])

    def test_params_and_kinds(self):
        tree = build_tree(Toy())
        self.assertEqual(tree["params"], sum(p.numel() for p in Toy().parameters()))
        nodes = tree["nodes"]
        self.assertEqual(nodes["embed_tokens"]["kind"], "embedding")
        self.assertEqual(nodes["layers.3.self_attn"]["kind"], "attention")
        self.assertEqual(nodes["layers.0.linear_attn"]["kind"], "recurrent")
        self.assertEqual(nodes["lm_head"]["kind"], "head")

    def test_tied_weights_are_counted_once(self):
        model = Toy()
        model.lm_head.weight = model.embed_tokens.weight
        tree = build_tree(model)
        self.assertEqual(tree["params"], sum(p.numel() for p in model.parameters()))
        self.assertEqual(tree["params_tied"], model.embed_tokens.weight.numel())
        head = next(t for t in tree["nodes"]["lm_head"]["tensors"] if t["name"] == "weight")
        self.assertEqual(head["tied_to"], "embed_tokens.weight")
        self.assertNotIn("tied_to", tree["nodes"]["embed_tokens"]["tensors"][0])

    def test_family_prefix_is_dropped(self):
        self.assertEqual(short_class("Qwen3_5GatedDeltaNet"), "GatedDeltaNet")
        self.assertEqual(short_class("Linear"), "Linear")

    def test_recorder_order_shapes_and_overlay(self):
        model = Toy()
        rec = Recorder(model)
        rec.start()
        model(torch.zeros(1, 5, dtype=torch.long))
        overlay = rec.stop()
        self.assertEqual(rec.order[0], "embed_tokens")
        self.assertLess(rec.order.index("layers.0"), rec.order.index("layers.7"))
        self.assertEqual(rec.io["lm_head"]["out"], [1, 5, 10])
        self.assertGreater(overlay["rms"]["layers.7"], 0.0)
        self.assertEqual(overlay["calls"]["layers.0.norm"], 1)
        rec.start()
        model(torch.zeros(1, 3, dtype=torch.long))
        self.assertEqual(len(rec.stop()["rms"]), len(overlay["rms"]))  # second pass: same modules, order kept


if __name__ == "__main__":
    unittest.main()

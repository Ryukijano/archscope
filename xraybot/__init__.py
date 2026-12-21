"""xraybot: see a PyTorch model's structure, repeated stacks, call order and activations, and watch a robot
policy built on it act in a simulator.

The app itself needs only numpy and Pillow; torch is imported when a model is inspected.
"""

__version__ = "0.2.0"
__all__ = ["Recorder", "build_tree", "find_repeats", "kind_of", "short_class", "summary"]


def __getattr__(name):
    if name == "Recorder":
        from xraybot.record import Recorder

        return Recorder
    if name == "summary":
        from xraybot.summary import summary

        return summary
    if name in ("build_tree", "find_repeats", "kind_of", "short_class"):
        from xraybot import tree

        return getattr(tree, name)
    raise AttributeError(name)

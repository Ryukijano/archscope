"""archscope: see inside any PyTorch model — its structure, repeated stacks, execution and live activations —
and watch a robot policy built on it act in a simulator.

The app itself needs only numpy and Pillow; torch is imported when a model is inspected.
"""

__version__ = "0.1.0"
__all__ = ["Recorder", "build_tree", "find_repeats", "kind_of", "short_class", "summary"]


def __getattr__(name):
    if name == "Recorder":
        from archscope.record import Recorder

        return Recorder
    if name == "summary":
        from archscope.summary import summary

        return summary
    if name in ("build_tree", "find_repeats", "kind_of", "short_class"):
        from archscope import tree

        return getattr(tree, name)
    raise AttributeError(name)

"""Verify the original Torch reference paths and count calls in benchmark processes."""
from contextlib import contextmanager
from functools import wraps
import inspect
import sys


@contextmanager
def original_delta(model):
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    stats = dict(used=0, original=0, recurrent=0)
    layers = [x for x in model.modules() if isinstance(x, m.Qwen3_5GatedDeltaNet)]
    if getattr(model.config, "model_type", "") == "qwen3_5" and not layers:
        raise RuntimeError("Expected Qwen DeltaNet layers")
    def counted(fn, key):
        @wraps(fn)
        def call(*args, **kwargs):
            stats[key] += 1
            return fn(*args, **kwargs)
        return call
    installed = []
    try:
        for layer in layers:
            for attr, key in (("chunk_gated_delta_rule", "original"),
                              ("recurrent_gated_delta_rule", "recurrent")):
                fn = getattr(m, "torch_" + attr)
                if (getattr(layer, attr) is not fn or fn.__module__ != m.__name__
                        or inspect.getsourcefile(fn) != m.__file__):
                    raise RuntimeError("Unexpected DeltaNet implementation " + attr)
                wrapper = counted(fn, key)
                installed.append((layer, attr, fn, wrapper))
                setattr(layer, attr, wrapper)
        yield stats
        if layers and not stats["original"]:
            raise RuntimeError("Reference path never executed")
        if any(x in sys.modules for x in ("qwen_short_delta", "qwen_trajectory_delta", "qwen_delta_training")):
            raise RuntimeError("Specialized DeltaNet imported")
    finally:
        changed = False
        for layer, attr, fn, wrapper in installed:
            if getattr(layer, attr) is wrapper:
                setattr(layer, attr, fn)
            else:
                changed = True
        if changed:
            raise RuntimeError("DeltaNet ownership changed")

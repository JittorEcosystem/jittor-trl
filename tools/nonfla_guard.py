"""Verify the original Torch reference paths and count calls in benchmark processes."""
from contextlib import contextmanager
from functools import wraps
import ast
import hashlib
from pathlib import Path
import inspect
import sys


def validate_scale_options(parser, opts):
    if opts.public_train_scale and not (
            opts.public_scaled and opts.nonfla and opts.cuda_extension and opts.backend == "jittor"):
        parser.error("--public-train-scale requires --public-scaled and the isolated Jittor CUDA candidate")


def verify_scale_backward(stats):
    norms = stats.get("norms", {})
    if (not norms.get("scale_gradient") or not norms.get("scale_dot")
            or norms.get("scale_sum") != 0):
        raise RuntimeError("Missing strict FP32 scale backward or precision changed")


def add_roster_options(parser):
    """Declare independent opt-ins, with all optimizations off by default."""
    parser.add_argument("--public-roster", action="store_true")
    parser.add_argument("--public-static-roster", action="store_true")
    parser.add_argument("--public-mode", action="store_true")
    parser.add_argument("--public-fixed-children", action="store_true")


def validate_roster_options(parser, opts):
    if opts.public_fixed_children or opts.public_static_roster or getattr(opts,"public_mode",False):
        if not opts.public_roster:
            parser.error("Training traversal options require --public-roster")
    if opts.public_roster:
        if opts.public_clear:
            parser.error("--public-roster already owns gradient clearing")
        if not (opts.nonfla and opts.cuda_extension and opts.backend == "jittor"):
            parser.error("--public-roster requires the isolated CUDA candidate")


def _reference(m, fn, attr):
    name = "torch_" + attr
    digest = {"torch_chunk_gated_delta_rule": "1066875a52cdd601582d9b3b8ebb31aa6a3d563de5dc34eb500ae860febbc7d0",
              "torch_recurrent_gated_delta_rule": "deb51ab402b0127b55e20faf565c33f06ff6b85735d729e4ec33d26751a5cea4"}[name]
    if fn.__module__ == m.__name__ and inspect.getsourcefile(fn) == m.__file__:
        if hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() == digest:
            return fn
    if attr != "recurrent_gated_delta_rule" or not getattr(fn, "_jittor_transformers_qwen35_functional", False):
        raise RuntimeError("Unrecognized DeltaNet override")
    # Rebind only the verified upstream function for the duration of the run.
    source = Path(m.__file__).read_text()
    node, = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    body = ast.get_source_segment(source, node) + "\n"
    if hashlib.sha256(body.encode()).hexdigest() != digest:
        raise RuntimeError("Reference source changed")
    namespace = dict(vars(m))
    exec(compile(body, m.__file__, "exec"), namespace)
    return namespace[name]


@contextmanager
def original_delta(model, *, count_public=True, blocks=False, norms=False, expansions=False, nonexpanding=False, readout=False, scaled=False, power=False, train_scale=False, clear=False, roster=None, short=False, static_roster=False, fixed_children=False, stable_mode=False, gates=False, functional_l2=False):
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
    refs = {}
    try:
        for layer in layers:
            for attr, key in (("chunk_gated_delta_rule", "original"),
                              ("recurrent_gated_delta_rule", "recurrent")):
                fn = getattr(m, "torch_" + attr)
                if getattr(layer, attr) is not fn:
                    raise RuntimeError("Unexpected layer DeltaNet implementation")
                if attr not in refs:
                    refs[attr] = _reference(m, fn, attr)
                wrapper = counted(refs[attr], key)
                installed.append((layer, attr, fn, wrapper))
                setattr(layer, attr, wrapper)
        from contextlib import ExitStack
        with ExitStack() as stack:
            if (blocks or norms or expansions or nonexpanding or readout or scaled or power or short
                    or gates or functional_l2 or (count_public and (roster is not None or clear))):
                from jittor_trl_cuda.training import optimizations
                owner = roster if count_public else None
                active_clear = bool(clear and count_public)
                stats.update(stack.enter_context(optimizations(
                    model, trainer=owner, fixed_topology=owner is not None or active_clear,
                    fixed_trainability=static_roster, fixed_children=fixed_children,
                    stable_mode=stable_mode, clear=active_clear, blocks=blocks, short=short,
                    gates=gates, expansions=expansions, nonexpanding=nonexpanding, readout=readout,
                    formulas=("offset",)*norms + ("scaled",)*scaled + ("power",)*power,
                    functional_l2=functional_l2, train_scale=bool(power or train_scale))))
            if count_public and "jittor_trl_cuda" in sys.modules:
                from jittor_trl_cuda import count_calls
                stats["public_calls"] = stack.enter_context(count_calls())
            yield stats
            if functional_l2 and not stats["functional_l2"]["packed"]:
                raise RuntimeError("Functional L2 layout was requested but never selected")
            if train_scale:
                verify_scale_backward(stats)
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

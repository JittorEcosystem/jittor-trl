"""Verify the original Torch reference paths and count calls in benchmark processes."""
from contextlib import contextmanager
from functools import wraps
import ast
import hashlib
from pathlib import Path
import inspect
import sys


def add_roster_options(parser):
    """Declare independent opt-ins, with all optimizations off by default."""
    parser.add_argument("--public-roster", action="store_true")
    parser.add_argument("--public-static-roster", action="store_true")
    parser.add_argument("--public-fixed-children", action="store_true")


def validate_roster_options(parser, opts):
    if opts.public_fixed_children or opts.public_static_roster:
        if not opts.public_roster:
            parser.error("Static trainability and fixed children require --public-roster")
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
def original_delta(model, *, count_public=True, blocks=False, norms=False, expansions=False, readout=False, scaled=False, power=False, clear=False, roster=None, short=False, static_roster=False, fixed_children=False, stable_mode=False, gates=False):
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
            if blocks or norms or expansions or readout or scaled or power or short or gates:
                import jittor_transformers_cuda as transformers_cuda
                if gates:
                    gate_scope = transformers_cuda.frozen_gates(model, packed=True) if expansions else transformers_cuda.frozen_gates(model)
                    stats["gates"]=stack.enter_context(gate_scope)
                    # Packed gates own both projections. Leave unmatched layers alone.
                    expansions=False
                if short:
                    stats["short"]=stack.enter_context(transformers_cuda.short_attention(model))
                if blocks:
                    stats["blocks"] = stack.enter_context(transformers_cuda.frozen_blocks(model))
                if expansions or readout:
                    stats["projections"] = stack.enter_context(transformers_cuda.linear_projections(
                        model, expansions=expansions, readout=readout))
                if norms or scaled or power:
                    formulas = ("offset",) * norms + ("scaled",) * scaled + ("power",) * power
                    stats["norms"] = stack.enter_context(transformers_cuda.frozen_norms(model, formulas=formulas, train_scale=bool(power)))
            if roster is not None and count_public:
                if clear or roster.model is not model:
                    raise ValueError("Expected one stable trainer for this model")
                from jittor_trl_cuda.training import stable_trainer
                stats["roster"] = stack.enter_context(stable_trainer(roster, fixed_topology=True, fixed_trainability=static_roster, fixed_children=fixed_children, stable_mode=stable_mode))
            if clear and count_public:
                from jittor_trl_cuda.training import stable_gradient_clear
                stats["clear"] = stack.enter_context(stable_gradient_clear(model, fixed_topology=True))
            if count_public and "jittor_trl_cuda" in sys.modules:
                from jittor_trl_cuda import count_calls
                stats["public_calls"] = stack.enter_context(count_calls())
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

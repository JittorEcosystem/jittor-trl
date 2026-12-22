"""Scoped GRPO/GSPO log-probability compatibility for two completions."""
from contextlib import contextmanager
from hashlib import sha256
from importlib import metadata
from pathlib import Path

from paired_dpo import _UTILS_SHA, _adapt

_GRPO_SHA = "4dfc47d910cdc4c9319d040d0eeb37d68b92899bf3559c4301ea34dd982c0ee5"


@contextmanager
def _scoped(module, utils, *, jt=None):
    if metadata.version("trl") != "0.29.1" or (
        sha256(Path(module.__file__).read_bytes()).hexdigest() != _GRPO_SHA
        or sha256(Path(utils.__file__).read_bytes()).hexdigest() != _UTILS_SHA
    ):
        raise RuntimeError("Expected pinned TRL 0.29.1 GRPO sources")
    original = utils.selective_log_softmax
    if (module.selective_log_softmax is not original
            or original.__module__ != "trl.trainer.utils"
            or Path(original.__code__.co_filename).resolve() != Path(utils.__file__).resolve()):
        raise RuntimeError("Unexpected GRPO log-probability function owner")
    replacement = _adapt(original, module.torch)
    calls = [0]
    if jt is not None:
        from dpo_scores import _operation, _route
        apply = _operation(module.torch, jt)

        def count(x, ids):
            calls[0] += 1
            return apply(x, ids)

        replacement = _route(replacement, count, module.torch)
    module.selective_log_softmax = replacement
    try:
        yield calls
    finally:
        if module.selective_log_softmax is not replacement:
            raise RuntimeError("GRPO log-probability function changed during training")
        module.selective_log_softmax = original


@contextmanager
def paired_grpo(*, fused=False):
    """Use only within a standalone Jittor validation process."""
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import grpo_trainer, utils

    if namespace_owner(grpo_trainer.torch) is not jt:
        raise RuntimeError("Expected Jittor torch frontend")
    with _scoped(grpo_trainer, utils, jt=jt if fused else None) as calls:
        yield calls

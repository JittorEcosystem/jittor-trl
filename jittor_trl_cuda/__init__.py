"""Optional CUDA extension for TRL, installed with jittor-trl."""


def enable():
    """Enable first-order kernels in the current Jittor torch process."""
    from jittor.compat.module_patcher import install_module_patches, register_module_patch
    from jittor_trl import arm
    from ._cuda import TARGETS, patch
    arm()
    for path in TARGETS:
        register_module_patch(path, patch)
    report = install_module_patches(load_entry_points=False)
    if not report.ok:
        raise RuntimeError("Could not enable the TRL CUDA adapter")
    return report


from contextlib import contextmanager
from contextvars import ContextVar

_active_counts = ContextVar("trl_cuda_calls", default=None)


@contextmanager
def count_calls():
    """Count public CUDA operator calls in this context without recording tensors."""
    counts = {}
    token = _active_counts.set(counts)
    try:
        yield counts
    finally:
        _active_counts.reset(token)


def _count(name):
    counts = _active_counts.get()
    if counts is not None:
        counts[name] = counts.get(name, 0) + 1


def enable_score_compatibility():
    """Use ordinary torch primitives for FP32 GRPO scoring without row iteration.

    For an independent baseline process only. Do not combine with enable().
    """
    from jittor.compat.module_patcher import install_module_patches, register_module_patch
    from jittor_trl import arm
    from ._cuda import compatibility_patch
    arm()
    register_module_patch("trl.trainer.grpo_trainer", compatibility_patch)
    report = install_module_patches(load_entry_points=False)
    if not report.ok:
        raise RuntimeError("Could not enable the GRPO scoring compatibility path")
    return report

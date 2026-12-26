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
from jittor_trl_cuda._scope import CallScope

_active_counts = CallScope("trl_cuda_calls", default=None)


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


def enable_score_compatibility(*, task="grpo"):
    """Use ordinary torch primitives for compatible CUDA scores.

    Vectorize FP32 and preserve row-wise log_softmax via indexing for FP16/BF16.

    ORPO keeps the original odds ratio loss in FP32 under CUDA autocast.
    For an independent baseline process only. Do not combine with enable().
    """
    from jittor.compat.module_patcher import install_module_patches, register_module_patch
    from jittor_trl import arm
    from ._cuda import compatibility_patch
    arm()
    targets={"kto":"trl.experimental.kto.kto_trainer",
             "bco":"trl.experimental.bco.bco_trainer",
             "cpo":"trl.experimental.cpo.cpo_trainer",
             "orpo":"trl.experimental.orpo.orpo_trainer",
             "nash_md":"trl.experimental.nash_md.nash_md_trainer",
             "xpo":"trl.experimental.xpo.xpo_trainer","rloo":"trl.trainer.rloo_trainer","grpo":"trl.trainer.grpo_trainer", "dpo":"trl.trainer.dpo_trainer"}
    if task not in targets:
        raise ValueError("Expected grpo, dpo, xpo, nash_md, orpo, rloo, kto, bco or cpo")
    register_module_patch(targets[task], compatibility_patch)
    report = install_module_patches(load_entry_points=False)
    if not report.ok:
        raise RuntimeError("Could not enable the scoring compatibility path")
    return report

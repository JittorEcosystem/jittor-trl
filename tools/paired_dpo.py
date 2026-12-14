"""Avoid split backward for FP32 paired DPO log probabilities in TRL 0.29.1."""
from functools import wraps
from hashlib import sha256
from importlib import metadata
from pathlib import Path
import sys

_TARGET = "trl.trainer.dpo_trainer"
_UTILS = "trl.trainer.utils"
_UTILS_SHA = "e1a6acd42c169f731056bb02b14f0096008c6def977822f325c1a7bf1f645d1f"
_DPO_SHAS = frozenset((
    "cf824042450a3799a78292f20003f9258fa0e5c8c0f33ee81f2e51e9b5d5d6ee",  # pinned release
    "98b4a4568c81ef98d22a82bf35b9d0feae616bb22715f08ee3f4811a4ed32e6d",  # image positions
    "4ff9680e7b4c06950e6c5dca76f74dfd865f530a69228afa4a8f1928efe0dd7b",  # packed metrics
))
_MAX_ELEMENTS = 2 * 28 * 262144


def _adapt(original, torch):
    @wraps(original)
    def selected(logits, index):
        if (not torch.is_grad_enabled() or not logits.requires_grad
                or logits.device.type not in ("cpu", "cuda")
                or logits.dtype != torch.float32 or logits.ndim != 3
                or logits.shape[0] != 2 or not logits.numel()
                or tuple(index.shape) != tuple(logits.shape[:-1])):
            return original(logits, index)
        # One selected token per row. Distinct offsets avoid duplicate scatter
        # destinations, and the bounds check prevents crossing into another row.
        rows, vocab = index.numel(), logits.shape[-1]
        if (index.dtype == torch.int64 and logits.device.type == "cuda"
                and rows * vocab < 2**31 and index.device == logits.device):
            if not ((index >= 0) & (index < vocab)).all().item():
                raise IndexError("Token index outside vocabulary")
            offsets = torch.arange(rows, dtype=torch.int64, device=logits.device) * vocab
            flat_ids = offsets + index.reshape(-1)
            values = logits.reshape(-1)[flat_ids].reshape(*index.shape, 1)
        else:
            values = torch.gather(logits, dim=-1, index=index.unsqueeze(-1))
        # Avoid torch iteration, which uses unbind -> split in the compatibility
        # frontend. Keep the upstream row memory bound for larger vocabularies.
        if logits.numel() <= _MAX_ELEMENTS:
            norm = torch.logsumexp(logits, dim=-1)
        else:
            norm = torch.stack([torch.logsumexp(logits[i], dim=-1) for i in range(2)])
        return (values - norm.unsqueeze(-1)).squeeze(-1)

    selected._jittor_trl_paired_dpo = original
    return selected


def patch(module, *, _replace=None):
    if module.__name__ != _TARGET or metadata.version("trl") != "0.29.1":
        raise RuntimeError("DPO adapter requires TRL 0.29.1")
    utils = sys.modules[_UTILS]
    if (sha256(Path(module.__file__).read_bytes()).hexdigest() not in _DPO_SHAS
            or sha256(Path(utils.__file__).read_bytes()).hexdigest() != _UTILS_SHA):
        raise RuntimeError("DPO source does not match the pinned adapter")
    original = utils.selective_log_softmax
    bound = module.selective_log_softmax
    if getattr(bound, "_jittor_trl_paired_dpo", None) is original:
        return False
    if bound is not original or original.__module__ != _UTILS or (
            Path(original.__code__.co_filename).resolve() != Path(utils.__file__).resolve()):
        raise RuntimeError("DPO log-probability function changed ownership")
    if _replace is None:
        from jittor.compat.module_patcher import patch_method as _replace
        from jittor.compat.torch.publication import namespace_owner
        import jittor as jt
        if namespace_owner(module.torch) is not jt:
            return False
    _replace(module, "selective_log_softmax", _adapt(original, module.torch), expected=original)
    return True


from contextlib import contextmanager


@contextmanager
def paired_dpo():
    """Install only around Jittor training in the single-process validation scripts."""
    import trl.trainer.dpo_trainer as module
    original = module.selective_log_softmax
    if not patch(module):
        raise RuntimeError("Unexpected backend or existing DPO override")
    replacement = module.selective_log_softmax
    try:
        yield sha256(Path(__file__).read_bytes()).hexdigest()
    finally:
        if module.selective_log_softmax is not replacement:
            raise RuntimeError("Cannot restore a DPO hook owned by another integration")
        module.selective_log_softmax = original

"""Opt-in FP32 decoder projections for the frozen-backbone benchmarks."""
from functools import wraps
from math import isfinite

from frozen_ops import frozen_rms
from frozen_projection import projection_candidate


def _eligible(x, module, weight, torch):
    return (module.weight is weight and x.ndim == 3 and min(x.shape) > 0
            and x.shape[-1] == weight.shape[-1] and x.numel() < 2**31
            and x.dtype == weight.dtype == torch.float32
            and x.device.type == "cuda" and weight.device == x.device)


def norm_entry(module, torch, jt):
    original, weight = module.forward, module.weight

    @wraps(original)
    def norm(x):
        eps = float(module.variance_epsilon)
        if (not _eligible(x, module, weight, torch) or x.requires_grad or weight.ndim != 1
                or x.shape[-1] > 16384 or not isfinite(eps) or eps < 0):
            return original(x)
        if weight.requires_grad:
            # Keep the actual scale in the autograd graph.
            unit = torch.ones_like(weight).detach()
            return frozen_rms(x, unit, eps, torch, jt) * weight
        return frozen_rms(x, weight, eps, torch, jt)
    return module, "forward", norm


def readout_entry(module, torch):
    original, weight = module.forward, module.weight

    @wraps(original)
    def linear(x):
        if (not _eligible(x, module, weight, torch) or weight.requires_grad
                or module.bias is not None or weight.ndim != 2
                or x.shape[0] * x.shape[1] * weight.shape[0] >= 2**31):
            return original(x)
        x = x.contiguous()
        x.sync()
        if x.requires_grad:
            from readout_backward import operation
            return operation(torch)(x, weight)
        rows = x.reshape(-1, x.shape[-1])
        return torch.nn.functional.linear(rows, weight).reshape(*x.shape[:-1], -1)
    return module, "forward", linear


def ordered_entries(text, head, torch, jt, *, readout=True):
    """Match the pinned operator implementations, independent of checkpoint or shape."""
    from transformers.models.llama.modeling_llama import LlamaMLP, LlamaRMSNorm

    def plain(layer):
        return (type(layer) is torch.nn.Linear and layer.bias is None
                and not layer.weight.requires_grad and "forward" not in vars(layer))

    if not plain(head):
        raise ValueError("Expected a frozen bias-free readout")
    entries = [readout_entry(head, torch)] if readout else []
    for layer in text.modules():
        if type(layer) is LlamaRMSNorm:
            entries.append(norm_entry(layer, torch, jt))
        elif type(layer) is LlamaMLP:
            for projection in (layer.gate_proj, layer.up_proj):
                if plain(projection):
                    entries.append(projection_candidate(projection, torch, jt))
    return entries


def batch_entry(module, torch, jt):
    """Use a singleton BMM for the frozen readout, retaining gradients into x."""
    if (type(module) is not torch.nn.Linear or module.bias is not None
            or module.weight.requires_grad or "forward" in vars(module)):
        raise ValueError("Expected a plain frozen readout")
    original, weight = module.forward, module.weight

    @wraps(original)
    def linear(x):
        if (not _eligible(x, module, weight, torch) or weight.requires_grad
                or module.bias is not None or weight.ndim != 2 or not weight.is_contiguous()
                or x.shape[0] * x.shape[1] * weight.shape[0] >= 2**31):
            return original(x)
        flat = x.contiguous().reshape(1, -1, x.shape[-1])
        y = jt.nn.bmm_transpose(flat, weight.unsqueeze(0))
        return y.reshape(*x.shape[:-1], -1)
    return module, "forward", linear

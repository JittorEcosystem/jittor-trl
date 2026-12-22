"""Ordered RMS for frozen activations with a trainable multiplicative scale."""
from functools import wraps
from math import isfinite

from frozen_ops import frozen_rms
from ordered_frozen import _eligible


def scale_entry(module, torch, jt):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    if type(module) is Gemma4RMSNorm and module.with_scale:
        field = "eps"
    elif type(module) is LlamaRMSNorm:
        field = "variance_epsilon"
    else:
        raise ValueError("Unsupported RMS scale semantics")
    old, weight = module.forward, module.weight

    @wraps(old)
    def scaled(hidden_states):
        x = hidden_states
        eps = float(getattr(module, field))
        if (weight.ndim != 1 or not weight.requires_grad or x.requires_grad
                or not _eligible(x, module, weight, torch) or x.shape[-1] > 16384
                or not isfinite(eps) or eps < 0 or not getattr(module, "with_scale", True)):
            return old(x)
        # Only the activation is frozen. Preserve differentiation of the scale.
        return frozen_rms(x, torch.ones_like(weight).detach(), eps, torch, jt) * weight
    return module, "forward", scaled

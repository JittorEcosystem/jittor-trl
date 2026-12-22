"""Preserve native Linear dispatch. Only verified frozen norms are eligible."""
from contextlib import contextmanager
from importlib.metadata import version

from fixed_training import _temporary


@contextmanager
def frozen_norms(root, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1" or torch.cuda.device_count() != 1):
        raise RuntimeError("Unexpected projection runtime")
    entries = []
    # Match the operator implementation, never a checkpoint name. Only
    # install wrappers owned by the pinned Transformers source.
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from gemma_frozen import norm_entry
    for layer in root.modules():
        if type(layer) is Gemma4RMSNorm and not any(p.requires_grad for p in layer.parameters()):
            entries.append(norm_entry(layer, torch, jt))
    with _temporary(entries):
        yield {}

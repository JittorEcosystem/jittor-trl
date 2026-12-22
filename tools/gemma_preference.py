"""Scoped FP32 Gemma 4 E2B projections for two-sequence preference batches."""
from contextlib import contextmanager
from frozen_projection import frozen_projection
from importlib.metadata import version

from fixed_training import _temporary
from gemma_frozen import _check, _norm_entries
from smol_frozen import _frozen


_WIDTHS = frozenset({4096, 6144, 8960, 12288})


def _projection(layer, torch, jt):
    weight = layer.weight
    if (weight.requires_grad or layer.bias is not None or len(weight.shape) != 2
            or weight.shape[0] not in _WIDTHS or weight.shape[1] != 1536):
        raise ValueError("Expected a supported frozen, bias-free projection")

    return frozen_projection(layer, torch, jt=jt, shape=(2, 256, 1536))


@contextmanager
def gemma_preference(model, torch, jt):
    """Restrict to the pinned, text-only, final-norm-only benchmark."""
    from jittor.compat.torch.publication import namespace_owner
    from transformers.models.gemma4 import modeling_gemma4 as gemma

    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1" or model.config.model_type != "gemma4"
            or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise RuntimeError("Unexpected model, runtime or hardware")
    text = model.model.language_model
    _check(text, gemma.__file__)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if len(trainable) != 1 or trainable[0] is not text.norm.weight:
        raise RuntimeError("Only the final text norm may be trainable")

    entries = list(_norm_entries(text, torch, jt))
    entries.append(_projection(text.per_layer_model_projection, torch, jt))
    for block in text.layers:
        entries.append((block, "forward", _frozen(block, torch)))
        for layer in (block.self_attn.q_proj, block.mlp.gate_proj, block.mlp.up_proj):
            if layer.weight.shape[0] in _WIDTHS:
                entries.append(_projection(layer, torch, jt))
    with _temporary(entries):
        yield

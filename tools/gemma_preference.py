"""Scoped FP32 Gemma 4 E2B projections for two-sequence preference batches."""
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version

from fixed_training import _temporary
from gemma_frozen import _check, _norm_entries
from smol_frozen import _frozen


_WIDTHS = frozenset({4096, 6144, 8960, 12288})


def _projection(layer, torch, jt):
    original = layer.forward
    weight = layer.weight
    if (weight.requires_grad or layer.bias is not None or len(weight.shape) != 2
            or weight.shape[0] not in _WIDTHS or weight.shape[1] != 1536):
        raise ValueError("Expected a supported frozen, bias-free projection")

    @wraps(original)
    def forward(x):
        if (tuple(x.shape) != (2, 256, 1536) or x.requires_grad or x.device.type != "cuda"
                or weight.device != x.device or x.dtype != torch.float32 or weight.dtype != x.dtype
                or layer.weight is not weight or layer.bias is not None or weight.requires_grad):
            return original(x)
        # Flatten only the batch and token axes. Preserve every reduction channel.
        flat = x.contiguous().reshape(1, 512, 1536)
        return jt.nn.bmm_transpose(flat, weight.unsqueeze(0)).reshape(2, 256, weight.shape[0])

    return layer, "forward", forward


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

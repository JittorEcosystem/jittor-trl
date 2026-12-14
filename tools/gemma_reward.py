"""Frozen Gemma 4 E2B FP32 projections for the 4 x 256 reward benchmark."""
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version

from fixed_training import _temporary
from gemma_frozen import _check, _norm_entries


_CUTS = {6144: (0, 2304, 4608, 6144), 4096: (0, 3584, 4096), 8960: (0, 4352, 8960)}


def _tile(target, torch):
    width, d = target.weight.shape
    if d != 1536 or width not in _CUTS:
        return None
    if target.bias is not None or target.weight.requires_grad:
        raise RuntimeError("Expected a frozen bias-free projection")
    cuts = _CUTS[width]
    original = target.forward

    @wraps(original)
    def tiled(x):
        if (tuple(x.shape) != (4, 256, 1536) or x.requires_grad or x.dtype != torch.float32
                or x.device.type != "cuda" or target.weight.requires_grad or target.bias is not None
                or target.weight.device != x.device or target.weight.dtype != x.dtype):
            return original(x)
        # Only split output channels. The reduction dimension is unchanged.
        parts = [torch.nn.functional.linear(x, target.weight[i:j]) for i, j in zip(cuts, cuts[1:])]
        return torch.cat(parts, dim=-1)
    return target, "forward", tiled


@contextmanager
def gemma_reward(text, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1" or any(p.requires_grad for p in text.parameters())
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise RuntimeError("Expected pinned, frozen Gemma reward configuration")
    _check(text, gemma.__file__)
    entries = list(_norm_entries(text, torch, jt))
    targets = [text.per_layer_model_projection]
    for block in text.layers:
        targets.extend((block.mlp.gate_proj, block.mlp.up_proj, block.self_attn.q_proj))
    for target in targets:
        item = _tile(target, torch)
        if item is not None:
            entries.append(item)
    with _temporary(entries):
        yield

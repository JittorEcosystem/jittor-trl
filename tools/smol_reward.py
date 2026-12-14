"""Frozen SmolVLM2 MLP for the local UltraFeedback FP32 benchmark."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from fixed_training import _temporary
from smol_frozen import _norm_entries

_SOURCE = "46d313ec0f1116bcc1bb7f2379467ab249c140415c64fb758e2d5915cd8b89a5"


def _combined(m, torch):
    gate, up = m.gate_proj, m.up_proj
    if (any(p.requires_grad for p in m.parameters()) or gate.bias is not None or up.bias is not None
            or tuple(gate.weight.shape) != (8192, 2048) or tuple(up.weight.shape) != (8192, 2048)):
        raise RuntimeError("Expected two frozen bias-free projections")
    original = m.forward

    @wraps(original)
    def combined(x):
        if (x.requires_grad or x.device.type != "cuda" or x.dtype != torch.float32
                or tuple(x.shape) != (4, 256, 2048) or gate.weight.requires_grad or up.weight.requires_grad
                or gate.weight.dtype != x.dtype or up.weight.dtype != x.dtype
                or gate.weight.device != x.device or up.weight.device != x.device):
            return original(x)
        y = torch.nn.functional.linear(x, torch.cat([gate.weight, up.weight], dim=0))
        return m.down_proj(m.act_fn(y[:, :, :8192]) * y[:, :, 8192:])
    return m, "forward", combined


@contextmanager
def reward_mlp(text, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from transformers.models.llama import modeling_llama as llama
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1"
            or sha256(Path(llama.__file__).read_bytes()).hexdigest() != _SOURCE
            or len(text.layers) != 24 or any(p.requires_grad for p in text.parameters())
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise RuntimeError("Expected the pinned frozen SmolVLM2 reward benchmark")
    entries = list(_norm_entries(text, torch, jt, include_final=True))
    entries.extend(_combined(block.mlp, torch) for block in text.layers)
    with _temporary(entries):
        yield

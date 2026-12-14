"""Local CUDA projection tiling for frozen Qwen3.5-2B RewardTrainer benchmarks."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from fixed_training import _temporary

_SOURCE = "d67880b98f47d55a9d40679c901a740aa0618b97458824cab2abe9a1f7861be6"
# Preserve every input channel. These output partitions were checked against
# unpartitioned PyTorch on the 4090 at 4 x 256 text positions.
_TILES = {6144: (0, 1536, 3072, 4608, 6144), 4096: (0, 3584, 4096)}


def _projection(target, width, torch):
    original = target.forward
    w = target.weight
    if (type(target) is not torch.nn.Linear or tuple(w.shape) != (width, 2048)
            or w.requires_grad or target.bias is not None or width not in _TILES):
        raise RuntimeError("Expected a frozen bias-free projection")
    bounds = _TILES[width]

    @wraps(original)
    def tiled(x):
        if (tuple(x.shape) != (4, 256, 2048) or x.requires_grad or w.requires_grad
                or x.device.type != "cuda" or w.device != x.device
                or x.dtype != torch.float32 or w.dtype != torch.float32
                or target.weight is not w or target.bias is not None):
            return original(x)
        return torch.cat([torch.nn.functional.linear(x, w[i:j])
                          for i, j in zip(bounds, bounds[1:])], dim=-1)
    return target, "forward", tiled


@contextmanager
def reward_tiles(text, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1"
            or sha256(Path(qwen.__file__).read_bytes()).hexdigest() != _SOURCE
            or len(text.layers) != 24 or any(p.requires_grad for p in text.parameters())
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise RuntimeError("Expected the pinned frozen Qwen3.5-2B reward benchmark")
    entries = []
    for layer in text.layers:
        if hasattr(layer, "linear_attn"):
            entries.append(_projection(layer.linear_attn.in_proj_qkv, 6144, torch))
        else:
            entries.append(_projection(layer.self_attn.q_proj, 4096, torch))
        for p in (layer.mlp.gate_proj, layer.mlp.up_proj):
            entries.append(_projection(p, 6144, torch))
    with _temporary(entries):
        yield

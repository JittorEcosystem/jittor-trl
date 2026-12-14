"""Scoped FP32 readout for paired, short SmolVLM2 suffixes."""
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version

from fixed_training import _temporary


def _entry(head, torch, jt, length):
    if length not in (3, 15):
        raise ValueError("Only measured RLOO and NeMo Gym suffixes are supported")
    weight = head.weight
    if head.bias is not None or weight.requires_grad or tuple(weight.shape) != (49280, 2048):
        raise RuntimeError("Expected the frozen, bias-free SmolVLM2 readout")
    original = head.forward

    class FrozenReadout(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(w)
            parts = []
            with torch.no_grad():
                for i in range(0, 49280, 8192):
                    block = w[i:i + 8192]
                    y = jt.nn.bmm_transpose(x, block.unsqueeze(0).expand(2, -1, -1))
                    # Bound the lifetime of the expanded weights to one tile.
                    y.sync()
                    parts.append(y)
            return torch.cat(parts, dim=-1)

        @staticmethod
        def backward(ctx, grad):
            w, = ctx.saved_tensors
            return grad @ w, None

    @wraps(original)
    def project(x):
        if (tuple(x.shape) != (2, length, 2048) or x.device.type != "cuda" or x.dtype != torch.float32
                or head.weight is not weight or weight.requires_grad or head.bias is not None
                or weight.device != x.device or weight.dtype != x.dtype):
            return original(x)
        return FrozenReadout.apply(x, weight)
    return head, "forward", project


@contextmanager
def frozen_readout(model, torch, jt, *, task):
    from jittor.compat.torch.publication import namespace_owner
    length = {"rloo": 3, "nemo_gym": 15}[task]
    if (namespace_owner(torch) is not jt or model.config.model_type != "smolvlm"
            or version("transformers") != "5.9.0" or version("trl") != "0.29.1"
            or type(model.lm_head) is not torch.nn.Linear
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise RuntimeError("Unexpected readout owner, model, device or stack")
    with _temporary([_entry(model.lm_head, torch, jt, length)]):
        yield

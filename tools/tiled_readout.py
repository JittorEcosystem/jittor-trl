"""Bound the workspace for per-example frozen output projection gradients."""
from functools import wraps


def tile_width(batch, vocab, width, budget=128 << 20):
    if min(batch, vocab, width) <= 0:
        return 0
    # FP32. Cap the logical expanded right operand even for materializing runtimes.
    return min(width, 64, budget // (4 * batch * vocab))


def tiled_grad(grad, weight, torch, tile, sync):
    columns = []
    for i in range(0, weight.shape[1], tile):
        block = weight[:, i:i + tile].contiguous()
        y = torch.bmm(grad, block.unsqueeze(0).expand(grad.shape[0], -1, -1))
        sync(y)
        columns.append(y)
    return torch.cat(columns, dim=-1)


def tiled_entry(module, torch, stats):
    if (type(module) is not torch.nn.Linear or module.bias is not None
            or module.weight.requires_grad or "forward" in vars(module)):
        raise ValueError("Expected a frozen plain linear readout")
    original, weight = module.forward, module.weight

    class Projection(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(w)
            return torch.nn.functional.linear(x, w)

        @staticmethod
        def backward(ctx, grad):
            w, = ctx.saved_tensors
            tile = tile_width(grad.shape[0], *w.shape)
            stats["backward"] += 1
            return tiled_grad(grad, w, torch, tile, lambda y: y.sync()), None

    @wraps(original)
    def apply(x):
        if (x.ndim != 3 or not x.requires_grad or x.device.type != "cuda"
                or x.dtype != torch.float32 or weight.dtype != x.dtype or x.device != weight.device
                or module.weight is not weight or weight.requires_grad or module.bias is not None
                or weight.ndim != 2 or weight.shape[1] != x.shape[-1] or min(x.shape) <= 0
                or max(x.numel(), weight.numel(), x.shape[0]*x.shape[1]*weight.shape[0]) >= 2**31
                or not tile_width(x.shape[0], *weight.shape)):
            return original(x)
        return Projection.apply(x, weight)

    return module, "forward", apply

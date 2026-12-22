"""Shared frozen linear candidates for standalone CUDA benchmarks only."""
from functools import wraps


def frozen_projection(layer, torch, *, cuts=None, jt=None, shape=None):
    """Choose output partitions or a single flattened BMM, never split K."""
    w = layer.weight
    if len(w.shape) != 2 or layer.bias is not None or w.requires_grad:
        raise ValueError("Expected a frozen bias-free projection")
    n, k = w.shape
    if (cuts is None) == (jt is None):
        raise ValueError("Choose exactly one projection strategy")
    if cuts is not None:
        cuts = tuple(cuts)
        if (len(cuts) < 2 or cuts[0] != 0 or cuts[-1] != n
                or any(type(i) is not int for i in cuts)
                or any(i >= j for i, j in zip(cuts, cuts[1:]))):
            raise ValueError("Invalid channel partition")
    original = layer.forward

    @wraps(original)
    def forward(x):
        if (layer.weight is not w or layer.bias is not None or w.requires_grad
                or tuple(w.shape) != (n, k) or x.requires_grad
                or len(x.shape) != 3 or x.shape[-1] != k or min(x.shape) <= 0
                or (shape is not None and tuple(x.shape) != shape)
                or x.device.type != "cuda" or w.device != x.device
                or x.dtype != torch.float32 or w.dtype != x.dtype):
            return original(x)
        if cuts is not None:
            return torch.cat([torch.nn.functional.linear(x, w[i:j])
                              for i, j in zip(cuts, cuts[1:])], dim=-1)
        b, t, _ = x.shape
        flat = x.contiguous().reshape(1, b * t, k)
        return jt.nn.bmm_transpose(flat, w.unsqueeze(0)).reshape(b, t, n)

    return layer, "forward", forward


def projection_candidate(layer, torch, jt, *, tile=None):
    """Explicit opt-in for a plain linear layer. No model or shape whitelist."""
    from jittor.compat.torch.publication import namespace_owner
    if (namespace_owner(torch) is not jt or type(layer) is not torch.nn.Linear
            or "forward" in vars(layer)):
        raise ValueError("Expected an unmodified Jittor Linear")
    if tile is None:
        return frozen_projection(layer, torch, jt=jt)
    n = layer.weight.shape[0]
    if type(tile) is not int or tile <= 0 or tile >= n:
        raise ValueError("Expected a positive tile smaller than the output width")
    return frozen_projection(layer, torch, cuts=(*range(0, n, tile), n))

def tiled_readout(x, w, torch, jt, tile=8192):
    """Frozen short-sequence output projection, inside a custom forward."""
    batch = x.shape[0]
    parts = []
    with torch.no_grad():
        for start in range(0, w.shape[0], tile):
            block = w[start:start + tile]
            scores = jt.nn.bmm_transpose(x, block.unsqueeze(0).expand(batch, -1, -1))
            scores.sync()
            parts.append(scores)
    return torch.cat(parts, dim=-1)


def gated_projection(x, gate, up, activation, torch):
    """Two frozen, bias-free weight matrices with identical shape."""
    if len(gate.shape) != 2 or tuple(gate.shape) != tuple(up.shape):
        raise ValueError("Mismatched gated projection weights")
    width = gate.shape[0]
    y = torch.nn.functional.linear(x, torch.cat([gate, up], dim=0))
    return activation(y[..., :width]) * y[..., width:]

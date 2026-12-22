"""Numerically calibrated projection partitions for the FP32 Reward benchmark."""
from contextlib import contextmanager
from importlib.metadata import version

from fixed_training import _temporary
from frozen_projection import frozen_projection

# (rows, input channels, output channels) -> ordered output boundaries.
# Only installed for measured CUDA configurations. Unseen sizes keep Linear.
_PARTITIONS = {
    (1024, 2048, 6144): (0, 1536, 3072, 4608, 6144),
    (1024, 2048, 4096): (0, 3584, 4096),
    (1024, 1536, 6144): (0, 2304, 4608, 6144),
    (1024, 1536, 4096): (0, 3584, 4096),
    (1024, 1536, 8960): (0, 4352, 8960),
}


def entry(layer, torch, hits):
    if (type(layer) is not torch.nn.Linear or layer.bias is not None
            or "forward" in vars(layer) or layer.weight.requires_grad
            or layer.weight.dtype != torch.float32 or layer.weight.device.type != "cuda"
            or not layer.weight.is_contiguous() or len(layer.weight.shape) != 2):
        return None
    weight = layer.weight
    n, k = weight.shape
    options = {m: cuts for (m, d, w), cuts in _PARTITIONS.items() if (k, n) == (d, w)}
    if not options:
        return None
    original = layer.forward
    paths = {rows: frozen_projection(layer, torch, cuts=cuts)[2] for rows, cuts in options.items()}

    def project(x):
        if (len(x.shape) != 3 or x.shape[-1] != k or x.requires_grad or layer.weight is not weight
                or x.dtype != torch.float32 or x.device != weight.device or layer.bias is not None
                or weight.requires_grad or weight.dtype != torch.float32 or tuple(weight.shape) != (n, k)
                or not x.is_contiguous() or not weight.is_contiguous()):
            return original(x)
        rows = x.shape[0] * x.shape[1]
        if rows not in paths:
            return original(x)
        key = f"{rows}x{k}x{n}"
        hits[key] = hits.get(key, 0) + 1
        return paths[rows](x)
    return layer, "forward", project


@contextmanager
def calibrated_projections(root, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1" or torch.cuda.device_count() != 1):
        raise RuntimeError("Unexpected projection runtime")
    hits = {}
    if torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090":
        yield hits
        return
    entries = [spec for layer in root.modules() if (spec := entry(layer, torch, hits)) is not None]
    # Match the operator implementation, never a checkpoint name. Only
    # install wrappers owned by the pinned Transformers source.
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from gemma_frozen import norm_entry
    for layer in root.modules():
        if type(layer) is Gemma4RMSNorm and not any(p.requires_grad for p in layer.parameters()):
            entries.append(norm_entry(layer, torch, jt))
    with _temporary(entries):
        yield hits

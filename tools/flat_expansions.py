"""Optional frozen text expansion using one flattened batch matrix multiply."""
from contextlib import contextmanager
from fixed_training import _temporary
from frozen_projection import projection_candidate


def expansion(layer, width, torch):
    return (type(layer) is torch.nn.Linear and "forward" not in vars(layer)
            and layer.bias is None and not layer.weight.requires_grad
            and layer.weight.ndim == 2 and layer.weight.shape[1] == width
            and layer.weight.shape[0] >= 2 * width and layer.weight.dtype == torch.float32
            and layer.weight.device.type == "cuda" and layer.weight.is_contiguous())


@contextmanager
def flat_expansions(text, torch, jt):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from gemma_frozen import norm_entry
    width = text.config.hidden_size
    hits = {}
    entries = []

    def wrap(layer):
        obj, attr, fast = projection_candidate(layer, torch, jt)
        original = layer.forward
        weight = layer.weight

        def project(x):
            if (x.ndim != 3 or x.shape[-1] != width or min(x.shape) <= 0 or x.requires_grad
                    or x.dtype != torch.float32 or x.device != weight.device
                    or layer.weight is not weight or weight.requires_grad or layer.bias is not None
                    or weight.dtype != torch.float32 or not weight.is_contiguous()
                    or x.shape[0] * x.shape[1] * weight.shape[0] >= 2**31):
                return original(x)
            key = f"{x.shape[0] * x.shape[1]}x{width}x{weight.shape[0]}"
            hits[key] = hits.get(key, 0) + 1
            return fast(x)
        return obj, attr, project

    for layer in text.modules():
        if expansion(layer, width, torch):
            entries.append(wrap(layer))
        elif type(layer) is Gemma4RMSNorm and not any(p.requires_grad for p in layer.parameters()):
            entries.append(norm_entry(layer, torch, jt))
    with _temporary(entries):
        yield hits

"""Bounded selective log probabilities for the pinned online trainers."""
from functools import wraps


def selected_scores(original, torch):
    @wraps(original)
    def scores(logits, index):
        if (logits.ndim != 3 or logits.dtype != torch.float32 or logits.device.type != "cuda"
                or index.dtype != torch.int64 or index.device != logits.device
                or tuple(index.shape) != tuple(logits.shape[:-1])
                or not 0 < logits.numel() <= (64 << 20) // 4):
            return original(logits, index)
        width = logits.shape[-1]
        if not ((index >= 0) & (index < width)).all().item():
            raise IndexError("Invalid token index")
        offsets = torch.arange(index.numel(), device=index.device, dtype=index.dtype) * width
        flat = logits.contiguous()
        selected = flat.reshape(-1)[index.reshape(-1) + offsets]
        return selected.reshape(*index.shape) - torch.logsumexp(flat, dim=-1)
    return scores

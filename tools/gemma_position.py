"""Bounded Gemma 4 image-position lookup for frozen CUDA FP32 tables."""
from frozen_ops import axis_positions as lookup
from contextlib import contextmanager
from hashlib import sha256
import inspect
from pathlib import Path

_SOURCE = "dec6d7f852f814e882e0977bf98c79217589f24b3ff5f7790bb2a3c91cda80e2"


def position_table(table):
    # The pinned embedding sums an x coordinate and a y coordinate.
    return len(table.shape) == 3 and table.shape[0] == 2 and min(table.shape) > 0


@contextmanager
def frozen_image_positions(torch, model):
    """Replace one instance method only for a verified, frozen vision table."""
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner

    if namespace_owner(torch) is not jt:
        raise RuntimeError("Expected Jittor torch frontend")
    patch = model.model.vision_tower.patch_embedder
    source = Path(inspect.getfile(type(patch)))
    if (type(patch).__name__ != "Gemma4VisionPatchEmbedder"
            or sha256(source.read_bytes()).hexdigest() != _SOURCE
            or "_position_embeddings" in vars(patch)):
        raise RuntimeError("Unexpected Gemma 4 patch embedder")
    original = patch._position_embeddings
    table = patch.position_embedding_table
    if (table.requires_grad or not position_table(table)
            or table.device.type != "cuda" or table.dtype != torch.float32):
        raise RuntimeError("Expected frozen Gemma 4 CUDA FP32 positions")
    if not torch.isfinite(table).all().item():
        raise RuntimeError("Nonfinite position table")
    first = True
    version = getattr(table, "_version", None)

    def selected(pixel_position_ids, padding_positions):
        nonlocal first
        if (patch.position_embedding_table is not table or table.requires_grad
                or getattr(table, "_version", None) != version or not position_table(table)
                or table.device != pixel_position_ids.device or table.device != padding_positions.device
                or table.dtype != torch.float32
                or pixel_position_ids.dtype not in (torch.int32, torch.int64)
                or pixel_position_ids.ndim != 3 or pixel_position_ids.shape[-1] != 2
                or tuple(padding_positions.shape) != tuple(pixel_position_ids.shape[:-1])
                or padding_positions.dtype != torch.bool
                or pixel_position_ids.device.type != "cuda" or padding_positions.device.type != "cuda"):
            return original(pixel_position_ids, padding_positions)
        result = lookup(torch, table, pixel_position_ids, padding_positions)
        if first:
            baseline = original(pixel_position_ids, padding_positions)
            if not (baseline == result).all().item():
                raise RuntimeError("Position lookup disagrees with one-hot multiplication")
            first = False
        return result

    patch._position_embeddings = selected
    try:
        yield sha256(Path(__file__).read_bytes()).hexdigest()
    finally:
        if patch._position_embeddings is not selected:
            raise RuntimeError("Another integration changed Gemma positions")
        del patch._position_embeddings

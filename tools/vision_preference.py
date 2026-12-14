"""Instance-local image preference optimizations for the TRL 0.29.1 screen."""
from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
from importlib import metadata
import inspect
from pathlib import Path
import textwrap
from types import MethodType

_DPO = "cf824042450a3799a78292f20003f9258fa0e5c8c0f33ee81f2e51e9b5d5d6ee"
_QWEN = "d67880b98f47d55a9d40679c901a740aa0618b97458824cab2abe9a1f7861be6"
_SMOL = "bb0a0d875f92406c768e7791ccaab904e79f027d315a589a00cd59e575e4987b"


@contextmanager
def _temporary(owner, name, replacement):
    if name in vars(owner):
        raise RuntimeError(f"Unexpected instance override for {name}")
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if getattr(owner, name) is not replacement:
            raise RuntimeError(f"Changed owner for {name}")
        delattr(owner, name)


def _suffix(original):
    """Keep prompt attention intact. Skip the output head for masked positions."""
    path = Path(inspect.getsourcefile(original))
    if sha256(path.read_bytes()).hexdigest() != _DPO:
        raise RuntimeError("Unexpected DPO source")
    source = textwrap.dedent(inspect.getsource(original))
    anchor = "outputs = model(**model_kwargs)"
    if source.count(anchor) != 1:
        raise RuntimeError("DPO forward changed")
    replacement = """first = int(completion_mask[:, 1:].long().argmax(dim=1).min().item())
    outputs = model(**model_kwargs, logits_to_keep=input_ids.shape[1] - first)
    input_ids = input_ids[:, first:]
    completion_mask = completion_mask[:, first:]"""
    namespace = {}
    exec(compile(source.replace(anchor, replacement), "<trl-0.29.1-answer-suffix>", "exec"),
         original.__globals__, namespace)
    return namespace["_compute_loss"]


def _eligible(trainer, inputs, return_outputs):
    return (not return_outputs and trainer.model.training
            and trainer.precompute_ref_logps and not trainer.use_weighting
            and trainer.ld_alpha is None
            and tuple(trainer.loss_types) in (("sigmoid",), ("sigmoid", "bco_pair", "sft"))
            and {"ref_chosen_logps", "ref_rejected_logps", "pixel_values",
                 "input_ids", "completion_mask"} <= inputs.keys()
            and inputs["input_ids"].shape[0] == 2
            and inputs["input_ids"].shape[1] > 1)


def _qwen(core):
    # In this exact forward, get_image_features splits only for the next
    # line to concatenate the entire list again. Preserve the complete table.
    def whole(pixel_values, image_grid_thw, return_dict=True, **kwargs):
        if not return_dict or image_grid_thw.shape[0] != 2:
            raise RuntimeError("Expected two image grids")
        features = core.visual(pixel_values.type(core.visual.dtype),
                               grid_thw=image_grid_thw, return_dict=True, **kwargs)
        features.pooler_output = (features.pooler_output,)
        return features
    return _temporary(core, "get_image_features", whole)


def _smol(torch, tower):
    original = tower.forward
    emb = tower.embeddings
    if any(p.requires_grad for p in tower.parameters()):
        raise RuntimeError("Expected a frozen vision tower")
    if any(getattr(m, "p", 0) for m in tower.modules() if "Dropout" in type(m).__name__):
        raise RuntimeError("Expected deterministic image encoding")

    @wraps(original)
    def shared(pixel_values, patch_attention_mask, **kw):
        if (pixel_values.requires_grad or tuple(pixel_values.shape) != (2, 3, 384, 384)
                or pixel_values.dtype != torch.float32 or pixel_values.device.type != "cuda"
                or tuple(patch_attention_mask.shape) != (2, 27, 27)
                or not kw.get("return_dict") or not patch_attention_mask.all().item()
                or not (pixel_values[0] == pixel_values[1]).all().item()):
            return original(pixel_values, patch_attention_mask, **kw)
        with torch.no_grad():
            result = original(pixel_values[:1], patch_attention_mask[:1], **kw)
            if list(result.keys()) != ["last_hidden_state"]:
                raise RuntimeError("Unexpected vision outputs")
            result.last_hidden_state = torch.cat([result.last_hidden_state] * 2, dim=0)
        return result

    embed = emb.forward

    @wraps(embed)
    def full_grid(pixel_values, patch_attention_mask):
        if (tuple(pixel_values.shape[-2:]) != (384, 384) or emb.num_patches_per_side != 27
                or emb.patch_size != 14 or tuple(patch_attention_mask.shape[1:]) != (27, 27)
                or pixel_values.dtype != torch.float32 or pixel_values.device.type != "cuda"
                or not patch_attention_mask.all().item()):
            return embed(pixel_values, patch_attention_mask)
        patches = emb.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        return patches + emb.position_embedding.weight.reshape(1, 729, emb.embed_dim)

    @contextmanager
    def scope():
        with _temporary(emb, "forward", full_grid), _temporary(tower, "forward", shared):
            yield
    return scope()


@contextmanager
def reference_grid(model, torch):
    """Use the same frozen image grid before TRL caches reference scores."""
    core = model.model
    digest = sha256(Path(inspect.getfile(type(core))).read_bytes()).hexdigest()
    if digest == _SMOL:
        with _smol(torch, core.vision_model):
            yield
    elif digest == _QWEN:
        yield
    else:
        raise RuntimeError("Unexpected image model source")


@contextmanager
def vision_preference(trainer, torch):
    """Apply to one standalone CUDA validation run. Never patch global classes."""
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer.dpo_trainer import DPOTrainer

    if (namespace_owner(torch) is not jt or metadata.version("trl") != "0.29.1"
            or metadata.version("transformers") != "5.9.0" or type(trainer) is not DPOTrainer):
        raise RuntimeError("Expected pinned Jittor DPO screen")
    core = trainer.model.model
    digest = sha256(Path(inspect.getfile(type(core))).read_bytes()).hexdigest()
    original = DPOTrainer._compute_loss
    reduced = _suffix(original)

    @wraps(original)
    def limited(self, model, inputs, return_outputs):
        if not _eligible(self, inputs, return_outputs):
            return original(self, model, inputs, return_outputs)
        return reduced(self, model, inputs, return_outputs)

    with ExitStack() as stack:
        if digest == _QWEN:
            stack.enter_context(_qwen(core))
        elif digest == _SMOL:
            stack.enter_context(_smol(torch, core.vision_model))
        else:
            raise RuntimeError("Unexpected image model source")
        stack.enter_context(_temporary(trainer, "_compute_loss", MethodType(limited, trainer)))
        yield sha256(Path(__file__).read_bytes()).hexdigest()

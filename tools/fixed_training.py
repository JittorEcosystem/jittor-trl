"""Scoped fast paths for the standalone, single-parameter GRPO benchmark."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

_TRAINER = "b757bdd2f1bc7cb91ea3200111057e30c3731d0ed1ec64266f1f2f078d8fca92"


@contextmanager
def _temporary(entries):
    installed = []
    try:
        for owner, key, new in entries:
            if key in vars(owner) or not callable(getattr(owner, key, None)):
                raise RuntimeError(f"Unexpected method owner for {key}")
            setattr(owner, key, new)
            installed.append((owner, key, new))
        yield
    finally:
        changed = []
        for owner, key, new in reversed(installed):
            if vars(owner).get(key) is new:
                delattr(owner, key)
            else:
                changed.append(key)
        if changed:
            raise RuntimeError(f"Methods changed during benchmark: {changed}")


def _check(model, optimizer, selected):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimized = [p for group in optimizer.param_groups for p in group["params"]]
    if (len(trainable) != 1 or trainable[0] is not selected
            or len(optimized) != 1 or optimized[0] is not selected
            or any(p.grad is not None for p in model.parameters())):
        raise RuntimeError("Expected one trainable parameter and no outstanding gradients")


@contextmanager
def fixed_training(trainer, model, optimizer, selected):
    """For this fixed model only. Never skip a custom train method or a mode change."""
    import jittor as jt
    import torch
    from jittor.compat.torch.publication import namespace_owner
    from transformers import PreTrainedModel, trainer as hf

    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1" or sha256(Path(hf.__file__).read_bytes()).hexdigest() != _TRAINER
            or type(trainer)._get_grad_norm is not hf.Trainer._get_grad_norm
            or model is not trainer.model or optimizer is not trainer.optimizer
            or trainer.accelerator.num_processes != 1 or trainer.args.max_grad_norm != 0
            or trainer.args.fp16 or trainer.args.bf16 or selected.dtype != torch.float32
            or selected.device.type != "cuda" or type(optimizer) is not torch.optim.SGD):
        raise RuntimeError("Unsupported benchmark configuration")
    _check(model, optimizer, selected)
    children = tuple(model.modules())
    methods = {torch.nn.Module.train, PreTrainedModel.train}
    safe = all(getattr(m.train, "__func__", None) in methods and not getattr(m, "use_kernels", False)
               for m in children)
    standard = model.train
    norm = trainer._get_grad_norm

    def train(mode=True):
        if mode is True and safe and all(m.training for m in children):
            return model
        return standard(mode)

    def clear(set_to_none=True):
        if not set_to_none or not selected.requires_grad:
            raise RuntimeError("Gradient clearing contract changed")
        return optimizer.zero_grad(set_to_none=True)

    def selected_norm(model, grad_norm=None):
        if model is trainer.model and grad_norm is None:
            grad_norm = trainer.accelerator.clip_grad_norm_([selected], float("inf"))
        return norm(model, grad_norm)

    with _temporary([(trainer, "_get_grad_norm", selected_norm),
                     (model, "zero_grad", clear), (model, "train", train)]):
        yield
        _check(model, optimizer, selected)
        if tuple(map(id, model.modules())) != tuple(map(id, children)):
            raise RuntimeError("Model topology changed")

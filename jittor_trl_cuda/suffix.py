"""Opt-in answer-only projection for precomputed reference preference losses."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from inspect import signature, Parameter
from pathlib import Path
from . import _count


def _eligible(trainer,model,inputs,return_outputs):
    if (return_outputs or model is not trainer.model or not model.training or
            not trainer.precompute_ref_logps or trainer.use_weighting or
            trainer.ld_alpha is not None or trainer.use_liger_kernel or
            trainer.accelerator.num_processes!=1 or not trainer.loss_types or
            set(trainer.loss_types)-{"sigmoid","sft","bco_pair"}):
        return False
    if not {"input_ids","attention_mask","completion_mask",
            "ref_chosen_logps","ref_rejected_logps"} <= inputs.keys():
        return False
    shape=tuple(inputs["input_ids"].shape)
    if (len(shape)!=2 or not shape[0] or shape[0]%2 or shape[1]<3 or
            any(tuple(inputs[k].shape)!=shape for k in ("attention_mask","completion_mask"))):
        return False
    try:
        arg=signature(model.forward).parameters.get("logits_to_keep")
    except (TypeError,ValueError,AttributeError):
        return False
    return arg is not None and arg.kind in (Parameter.POSITIONAL_OR_KEYWORD,Parameter.KEYWORD_ONLY)


class _View:
    """Delegate trainer reads and writes, supplying the already truncated tensors."""
    def __init__(self,owner,parts):
        object.__setattr__(self,"_owner",owner)
        object.__setattr__(self,"_parts",parts)

    def __getattr__(self,name):
        return getattr(self._owner,name)

    def __setattr__(self,name,value):
        setattr(self._owner,name,value)

    def _truncate_inputs(self,*args):
        return self._parts


def _loss(trainer,original,stats):
    @wraps(original)
    def run(model,inputs,return_outputs=False):
        def normal():
            stats["fallback"]+=1
            return original(model,inputs,return_outputs)
        if not _eligible(trainer,model,inputs,return_outputs):
            return normal()
        ids,mask,labels=trainer._truncate_inputs(
            inputs["input_ids"],inputs["attention_mask"],inputs["completion_mask"])
        if ids.shape[1]<3:
            return normal()
        # All-zero rows select offset zero. Retain the predictor preceding the
        # earliest supervised token and every subsequent token in every row.
        start=int((labels[:,1:]!=0).long().argmax(dim=1).min().item())
        if start<=0:
            return normal()
        keep=ids.shape[1]-start
        def forward(**kwargs):
            kwargs.update(input_ids=ids,logits_to_keep=keep)
            result=model(**kwargs)
            if tuple(result.logits.shape[:2])!=(ids.shape[0],keep):
                raise RuntimeError("Model did not honor logits_to_keep")
            return result
        view=_View(trainer,(ids[:,start:],mask,labels[:,start:]))
        result=original.__func__(view,forward,inputs,return_outputs)
        stats["calls"]+=1
        stats["skipped_rows"]+=int(ids.shape[0])*start
        _count("preference_suffix")
        return result
    return run


@contextmanager
def preference_suffix(trainer):
    """Caller guarantees that integer logits_to_keep returns the exact causal suffix."""
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import dpo_trainer
    from ._cuda import _score_source
    original=trainer._compute_loss
    source=Path(dpo_trainer.__file__).resolve()
    if (namespace_owner(torch) is not jt or type(trainer) is not dpo_trainer.DPOTrainer
            or trainer.accelerator.device.type!="cuda"
            or not _score_source(dpo_trainer.__name__, sha256(source.read_bytes()).hexdigest())
            or any(k in vars(trainer) for k in ("_compute_loss","_truncate_inputs"))
            or Path(original.__code__.co_filename).resolve()!=source
            or Path(trainer._truncate_inputs.__code__.co_filename).resolve()!=source):
        raise ValueError("Expected an unmodified CUDA DPO trainer")
    stats=dict(calls=0,skipped_rows=0,fallback=0)
    fn=_loss(trainer,original,stats)
    trainer._compute_loss=fn
    try:
        yield stats
    finally:
        if vars(trainer).get("_compute_loss") is not fn:
            raise RuntimeError("Preference loss owner changed")
        delattr(trainer,"_compute_loss")

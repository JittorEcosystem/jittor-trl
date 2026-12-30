"""Single-device metric packing for unpaired preference trainers."""
from functools import wraps
from hashlib import sha256
from pathlib import Path
from . import _count


def _indices(labels):
    if not isinstance(labels,(tuple,list)) or not labels or any(type(v) is not bool for v in labels):
        return None
    def split(wanted):
        indices=[i for i,v in enumerate(labels) if v is wanted]
        if not indices:
            return slice(0,0)
        if indices[-1]-indices[0]+1==len(indices):
            return slice(indices[0],indices[-1]+1)
        return indices
    return split(True),split(False)


def _eligible(trainer,model,batch,kto,torch):
    if (trainer.model is not model or trainer.accelerator.num_processes!=1
            or getattr(trainer,"is_encoder_decoder",getattr(getattr(model,"config",None),"is_encoder_decoder",True)) or trainer.aux_loss_enabled
            or getattr(trainer.args,"use_liger_kernel",False)
            or getattr(trainer,"match_underlying_distribution",False)
            or (kto and not trainer.calculate_KL)):
        return None
    labels=batch.get("label")
    parts=_indices(labels)
    if parts is None:
        return None
    for name in (("reference_logps","reference_KL_logps") if kto else ("reference_logps",)):
        ref=batch.get(name)
        if (not isinstance(ref,torch.Tensor) or tuple(ref.shape)!=(len(labels),)
                or ref.dtype!=torch.float32 or ref.requires_grad):
            return None
    return parts


def _collect(torch,first,stat,chosen,rejected):
    values={first:stat.reshape(())}
    metrics={}
    for label,(reward,logp,logits) in zip(("chosen","rejected"),(chosen,rejected)):
        if not len(reward):
            continue
        metrics["count/"+label]=float(len(reward))
        for name,x in (("rewards",reward),("logps",logp),("logits",logits)):
            values[f"{name}/{label}_sum"]=x.detach().nansum().nansum().reshape(())
    # Avoid narrowing precision when the trainer returns mixed metric types.
    groups={}
    for key,v in values.items():
        groups.setdefault((v.dtype,str(v.device)),[]).append(key)
    for keys in groups.values():
        packed=torch.stack([values[k] for k in keys]).detach()
        if packed.dtype==torch.bfloat16:
            packed=packed.float()
        numbers=packed.cpu().numpy().reshape(-1)
        metrics.update(zip(keys,map(float,numbers),strict=True))
    return metrics


def _sliced_bco(trainer,model,data,parts):
    # Mirrors the pinned decoder-only forward. No change to the loss or scoring.
    a,b=parts
    logits=model(data["completion_input_ids"],
                 attention_mask=data["completion_attention_mask"]).logits
    logps=trainer.get_batch_logps(logits,data["completion_labels"],
                                  average_log_prob=False,is_encoder_decoder=False)
    if logps.shape[0]!=len(data["label"]):
        raise ValueError("Expected one log probability per BCO example")
    _count("bco_contiguous")
    return logps[a],logps[b],logits[a],logits[b]


def _sliced_kto(trainer,model,data,parts):
    # Keep the trainer's KL call first, including its configured grad mode.
    kl=trainer._compute_kl_logps(model,data)
    logits=model(data["completion_input_ids"],
                 attention_mask=data["completion_attention_mask"]).logits
    logps=trainer.get_batch_logps(logits,data["completion_labels"],average_log_prob=False)
    if logps.shape[0]!=len(data["label"]):
        raise ValueError("Expected one log probability per KTO example")
    a,b=parts
    _count("kto_contiguous")
    return logps[a],logps[b],logits[a],logits[b],kl


def _make(trainer,torch,kto,forward=None):
    original=trainer.get_batch_loss_metrics
    name="kto_metrics" if kto else "bco_metrics"

    def run(model,batch,train):
        parts=_eligible(trainer,model,batch,kto,torch) if train else None
        if parts is None:
            _count(name+"_fallback")
            return original(model,batch) if kto else original(model,batch,do_train=train)
        data={k:v.to(trainer.accelerator.device) if isinstance(v,torch.Tensor) else v
              for k,v in batch.items()}
        if (forward is not None and "forward" not in vars(trainer)
                and getattr(trainer.forward,"__func__",None) is forward
                and all(isinstance(part,slice) for part in parts)):
            output=(_sliced_kto if kto else _sliced_bco)(trainer,model,data,parts)
        else:
            output=trainer.forward(model,data)
        pos,neg,pos_logits,neg_logits=output[:4]
        a,b=parts
        refs=data["reference_logps"]
        if kto:
            losses,c,r,stat=trainer.kto_loss(pos,neg,output[4],refs[a],refs[b],data["reference_KL_logps"])
        else:
            losses,c,r,stat=trainer.bco_loss(pos,neg,refs[a],refs[b],None,None,do_train=True)
            stat=stat.mean()
        with torch.no_grad():
            metrics=_collect(torch,"kl" if kto else "delta",stat,(c,pos,pos_logits),(r,neg,neg_logits))
        _count(name)
        return losses.nanmean(),metrics

    if kto:
        @wraps(original)
        def packed(model,batch):
            return run(model,batch,True)
    else:
        @wraps(original)
        def packed(model,batch,do_train=True):
            return run(model,batch,do_train)
    return packed


def packed_metrics(trainer):
    """Return a bound callable. No class changes. Use before training on one CUDA device."""
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from ._cuda import TARGETS
    import sys
    cls=type(trainer)
    module=sys.modules.get(cls.__module__)
    task=cls.__module__.split(".")[2:3]
    if (namespace_owner(torch) is not jt or task not in (["bco"],["kto"])
            or cls.__module__ not in TARGETS or getattr(module,task[0].upper()+"Trainer",None) is not cls
            or sha256(Path(module.__file__).read_bytes()).hexdigest()!=TARGETS[cls.__module__]
            or "get_batch_loss_metrics" in vars(trainer)
            or trainer.accelerator.device.type!="cuda"
            or not getattr(cls.get_batch_logps,"_jittor_trl_cuda",False)):
        raise ValueError("Expected a supported Jittor CUDA preference trainer")
    forward=getattr(cls,"forward",None)
    if (not hasattr(forward,"__code__") or forward.__module__!=module.__name__
            or Path(forward.__code__.co_filename).resolve()!=Path(module.__file__).resolve()
            or forward.__qualname__!=cls.__name__+".forward"):
        forward=None
    return _make(trainer,torch,task==["kto"],forward)

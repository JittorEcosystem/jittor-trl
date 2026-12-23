"""Opt-in, one-entry cache for read-only, deterministic PPO backbone scoring."""
from contextlib import contextmanager
from functools import wraps
from . import _count


def _key(x, torch, limit):
    if x is None or type(x) in (bool,int,float,str,bytes):
        return type(x), x
    if isinstance(x,torch.Tensor):
        if x.requires_grad or x.numel() > limit:
            raise ValueError("Uncacheable tensor")
        return str(x.device),str(x.dtype),tuple(x.shape),x.detach().cpu().numpy().tobytes()
    if type(x) is dict:
        return dict,tuple((k,_key(v,torch,limit)) for k,v in sorted(x.items()))
    if type(x) is tuple:
        return tuple,tuple(_key(v,torch,limit) for v in x)
    raise ValueError("Uncacheable argument")


def _versions(out):
    hidden=out.hidden_states
    values=tuple(hidden)+(getattr(out,"last_hidden_state",None),)
    return tuple((id(t),t._version,t.requires_grad) for t in values if t is not None)


def _wrapper(core, torch, step, state_token, counts):
    original=core.forward
    # Hold original objects so replacing a parameter cannot reuse an old id.
    owners=tuple(core.modules())
    tensors=tuple(core.parameters())+tuple(core.buffers())
    previous=result=versions=None

    def state():
        modules=tuple(core.modules())
        if getattr(core.config,"use_cache",True):
            return None
        if any(getattr(m,"_forward_hooks",None) or getattr(m,"_forward_pre_hooks",None)
               or getattr(m,"_backward_hooks",None) or getattr(m,"p",0)
               or getattr(getattr(m,"config",None),"attention_dropout",0) for m in modules):
            return None
        params=tuple(core.parameters())+tuple(core.buffers())
        if (len(modules) != len(owners) or len(params) != len(tensors)
                or any(a is not b for a,b in zip(modules,owners))
                or any(a is not b for a,b in zip(params,tensors))
                or any(p.requires_grad for p in params)):
            return None
        return (tuple((id(m),getattr(m,"training",None)) for m in modules),
                tuple((id(p),p._version) for p in params),
                _key((step(),state_token()),torch,0))

    @wraps(original)
    def forward(*args,**kw):
        nonlocal previous,result,versions
        ids=kw.get("input_ids")
        if (args or ids is None or ids.ndim!=2 or kw.get("use_cache")
                or kw.get("past_key_values") is not None or not kw.get("output_hidden_states")
                or kw.get("output_attentions") or kw.get("return_dict") is False):
            previous=result=versions=None
            counts["bypass"]+=1
            return original(*args,**kw)
        try:
            stamp=state()
            effective={k:v for k,v in kw.items() if v is not None and k!="use_cache"}
            effective.setdefault("return_dict",True)
            key=stamp,_key(effective,torch,ids.numel())
            if stamp is not None and previous==key and _versions(result)==versions:
                counts["hits"]+=1
                _count("critic_reuse")
                return result
        except (ValueError,RuntimeError,TypeError,AttributeError):
            stamp=None
        previous=result=versions=None
        if stamp is None:
            counts["bypass"]+=1
            return original(*args,**kw)
        counts["misses"]+=1
        out=original(*args,**kw)
        try:
            if (getattr(out,"hidden_states",None) and getattr(out,"past_key_values",None) is None
                    and not any(t.requires_grad for t in out.hidden_states) and state()==stamp):
                versions=_versions(out)
                previous,result=key,out
        except (ValueError,RuntimeError,TypeError,AttributeError):
            counts["bypass"]+=1
        return out
    return forward


@contextmanager
def critic_cache(reference, critic, *, step, state_token):
    """Share one frozen backbone within a step. Heads always execute.

    The two arguments must be the same backbone. Only use for deterministic
    calls with read-only hidden states. state_token() must describe all external
    state (including randomness and precision) that can influence the result.
    """
    import torch
    if reference is not critic or "forward" in vars(reference):
        raise ValueError("Requires one shared backbone with an unmodified forward")
    if not callable(step) or not callable(state_token):
        raise TypeError("Expected step and external state readers")
    counts=dict(hits=0,misses=0,bypass=0)
    run=_wrapper(reference,torch,step,state_token,counts)
    reference.forward=run
    try:
        yield counts
    finally:
        if vars(reference).get("forward") is not run:
            raise RuntimeError("Backbone ownership changed")
        delattr(reference,"forward")

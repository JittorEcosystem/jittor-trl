"""Opt-in, one-entry cache for read-only, deterministic PPO backbone scoring."""
from contextlib import contextmanager
from functools import wraps
from . import _count
from ._state import unchanged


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


def _inactive_recorders(module, hooks, snapshot):
    """Only Transformers internal child recorders outside an enclosing capture."""
    import sys
    from types import FunctionType, CodeType
    owner=sys.modules.get("transformers.utils.output_capturing")
    factory=getattr(owner,"install_output_capuring_hook",None)
    collector=getattr(owner,"_active_collector",None)
    if (type(factory) is not FunctionType or factory.__globals__ is not vars(owner)
            or not callable(getattr(collector,"get",None)) or collector.get() is not None
            or not callable(getattr(hooks,"values",None))):
        return False
    codes=[x for x in factory.__code__.co_consts if type(x) is CodeType
           and x.co_name=="output_capturing_hook"]
    if len(codes)!=1:
        return False
    for fn in hooks.values():
        if (type(fn) is not FunctionType or fn.__globals__ is not vars(owner)
                or fn.__code__ is not codes[0]):
            return False
        values=tuple(c.cell_contents for c in fn.__closure__ or ())
        if not all(type(x) in (bool,int,str) for x in values):
            return False
        snapshot.append((id(module),fn,values))
    return True


_SCORE_FIELDS = frozenset(("input_ids", "attention_mask", "position_ids", "return_dict",
                           "output_hidden_states", "use_cache"))
_EMPTY_FIELDS = frozenset(("past_key_values", "inputs_embeds", "pixel_values",
                           "pixel_attention_mask", "image_hidden_states"))


def _wrapper(core, torch, step, state_token, counts, *, cache_free=False):
    original=core.forward
    # Hold original objects so replacing a parameter cannot reuse an old id.
    owners=tuple(core.modules())
    params,buffers=tuple(core.parameters()),tuple(core.buffers())
    tensors=params+buffers
    observations=[]
    def allowed(module,hooks):
        return module is not core and _inactive_recorders(module,hooks,observations)
    check=unchanged(core,owners,params,buffers,forward_observers=allowed)
    previous=result=versions=None

    def state():
        observations.clear()
        if not check():
            return None
        _count("critic_single_pass" if check.single_pass else "critic_public_views")
        return (tuple(observations),tuple((id(m),getattr(m,"training",None)) for m in owners),
                tuple((id(p),p._version) for p in tensors),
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
        if cache_free:
            # The outer policy can disable caching while a nested decoder
            # still defaults to enabling it when the argument is omitted.
            if (getattr(getattr(core, "config", None), "use_cache", None) is not False
                    or any(k not in _SCORE_FIELDS and (v is not None or k not in _EMPTY_FIELDS)
                           for k, v in kw.items())
                    or ("use_cache" in kw and kw["use_cache"] is not False
                        and kw["use_cache"] is not None)):
                previous=result=versions=None
                counts["bypass"]+=1
                return original(*args,**kw)
            if kw.get("use_cache") is None:
                kw["use_cache"] = False
                counts["explicit_no_cache"] += 1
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
def critic_cache(reference, critic, *, step, state_token, cache_free=False):
    """Share one frozen backbone within a step. Heads always execute.

    The two arguments must be the same backbone. Only use for deterministic
    calls with read-only hidden states. state_token() must describe all external
    state (including randomness and precision) that can influence the result.
    cache_free is for full-sequence text scoring only. The caller must not
    consume KV outputs. The shared backbone must declare use_cache=False.
    Explicit cache requests and unsupported inputs keep the original path.
    """
    import torch
    if reference is not critic or "forward" in vars(reference):
        raise ValueError("Requires one shared backbone with an unmodified forward")
    if not callable(step) or not callable(state_token):
        raise TypeError("Expected step and external state readers")
    counts=dict(hits=0,misses=0,bypass=0)
    if type(cache_free) is not bool:
        raise ValueError("Expected a boolean cache_free option")
    if cache_free:
        from inspect import Parameter, signature
        param = signature(reference.forward).parameters.get("use_cache")
        if (param is None or param.kind not in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
                or getattr(getattr(reference, "config", None), "use_cache", None) is not False):
            raise ValueError("Expected a cache-disabled scoring backbone with use_cache support")
        counts["explicit_no_cache"] = 0
    run=_wrapper(reference,torch,step,state_token,counts,cache_free=cache_free)
    reference.forward=run
    try:
        yield counts
    finally:
        if vars(reference).get("forward") is not run:
            raise RuntimeError("Backbone ownership changed")
        delattr(reference,"forward")

"""Step-local sharing of deterministic hidden states, never output scores."""
from contextlib import contextmanager
from functools import wraps

from . import _count
from .critic import _key


def _same_objects(a,b):
    return len(a)==len(b) and all(x is y for x,y in zip(a,b))


@contextmanager
def shared_prefix(policy, reference, policy_norm, reference_norm, *, step, state_token):
    """Opt in for copies of one deterministic text backbone sharing frozen state.

    Only the final norm may differ. Supply the actual modules and a callback
    state_token(core) covering precision, randomness and any external state.
    The prefix must be mode-independent, with no external trainable captures.
    Each caller still computes its own final normalization. No KV reuse.
    """
    import torch
    if type(policy) is not type(reference) or not callable(step) or not callable(state_token):
        raise ValueError("Expected equivalent backbones and state readers")
    if policy is reference and policy_norm is not reference_norm:
        raise ValueError("One model cannot have two final norms")
    pairs=[(policy,policy_norm)]
    if reference is not policy:
        pairs.append((reference,reference_norm))
    owners=[]
    for core,norm in pairs:
        modules=tuple(core.modules())
        if "forward" in vars(core) or not any(norm is m for m in modules):
            raise ValueError("Unexpected backbone or norm owner")
        params=tuple(p for p in core.parameters() if p is not norm.weight)
        buffers=tuple(core.buffers())
        if any(t.requires_grad for t in params+buffers):
            raise ValueError("Only the final norm scale may be trainable")
        if owners and (not _same_objects(owners[0][1],params) or not _same_objects(owners[0][2],buffers)
                       or tuple(map(type,modules))!=tuple(map(type,owners[0][0]))):
            raise ValueError("Different prefix state")
        owners.append((modules,params,buffers))
    stats=dict(hits=0,misses=0,bypass=0)
    cache={}

    def entry(core,norm,owner):
        original=core.forward
        modules,params,buffers=owner

        def stamp():
            if (not _same_objects(tuple(core.modules()),modules)
                    or not _same_objects(tuple(p for p in core.parameters() if p is not norm.weight),params)
                    or not _same_objects(tuple(core.buffers()),buffers)
                    or any(t.requires_grad for t in params+buffers)):
                return None
            for m in modules:
                if (getattr(m,"_forward_hooks",None) or getattr(m,"_forward_pre_hooks",None)
                        or getattr(m,"_backward_hooks",None) or getattr(m,"p",0)
                        or getattr(getattr(m,"config",None),"attention_dropout",0)):
                    return None
            return (_key((step(),state_token(core)),torch,0),tuple(t._version for t in params+buffers))

        @wraps(original)
        def run(*args,**kw):
            def bypass():
                stats["bypass"]+=1
                cache.clear()
                return original(*args,**kw)
            ids=kw.get("input_ids",args[0] if args else None)
            if (ids is None or ids.ndim!=2 or kw.get("use_cache") or kw.get("past_key_values") is not None
                    or kw.get("output_attentions") or kw.get("output_hidden_states")
                    or kw.get("return_dict") is False or kw.get("inputs_embeds") is not None
                    or kw.get("pixel_values") is not None):
                return bypass()
            try:
                before=stamp()
                key=before,_key((args,kw),torch,ids.numel())
                valid=before is not None and key in cache
                if valid:
                    hidden,version,cls=cache[key]
                    valid=hidden._version==version and not hidden.requires_grad
            except (ValueError,AttributeError,TypeError,RuntimeError):
                return bypass()
            if before is None:
                return bypass()
            if valid:
                stats["hits"]+=1
                _count("shared_prefix")
                return cls(last_hidden_state=norm(hidden))
            cache.clear()
            stats["misses"]+=1
            seen=[]
            hook=norm.register_forward_hook(lambda m,x,y:seen.append((x,y)))
            try:
                result=original(*args,**kw)
            finally:
                hook.remove()
            try:
                if (len(seen)==1 and len(seen[0][0])==1 and not seen[0][0][0].requires_grad
                        and set(result.keys())=={"last_hidden_state"}
                        and result.last_hidden_state is seen[0][1] and stamp()==before):
                    hidden=seen[0][0][0].detach()
                    cache[key]=(hidden,hidden._version,type(result))
            except (ValueError,AttributeError,TypeError,RuntimeError):
                cache.clear()
            return result
        return run

    installed=[]
    try:
        for (core,norm),owner in zip(pairs,owners):
            fn=entry(core,norm,owner)
            core.forward=fn
            installed.append((core,fn))
        yield stats
    finally:
        cache.clear()
        changed=False
        for core,fn in reversed(installed):
            if vars(core).get("forward") is fn:
                delattr(core,"forward")
            else:
                changed=True
        if changed:
            raise RuntimeError("Backbone ownership changed")

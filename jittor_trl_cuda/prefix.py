"""Step-local sharing of deterministic hidden states, never output scores."""
from contextlib import contextmanager
from collections import OrderedDict
from functools import wraps

from . import _count
from .critic import _key
from ._state import unchanged


def _same_objects(a,b):
    return len(a)==len(b) and all(x is y for x,y in zip(a,b))


def _metadata(result, core, torch, limit):
    """Read-only integer outputs already owned by this same backbone."""
    info = {}
    for name, value in result.items():
        if name == "last_hidden_state":
            continue
        if (not isinstance(name, str) or not name.isidentifier() or name.startswith("_")
                or vars(core).get(name) is not value or not isinstance(value, torch.Tensor)
                or value.dtype not in (torch.int32, torch.int64) or value.requires_grad
                or value.numel() > limit):
            raise ValueError("Unsupported output metadata")
        info[name] = (value, value._version, _key(value, torch, limit))
    return info


def _valid_metadata(info, core, torch, limit):
    return all(vars(core).get(name) is value and value._version == version
               and not value.requires_grad and _key(value, torch, limit) == fingerprint
               for name, (value, version, fingerprint) in info.items())


@contextmanager
def _shared(policy, reference, policy_norm, reference_norm, *, step, state_token, history, capacity, verify_pair=False, owner_metadata=False, enabled=None):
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
    cache=OrderedDict()
    verified = None
    if verify_pair:
        stats.update(pair_checks=0, pair_rejected=0)

    def entry(core,norm,owner):
        original=core.forward
        modules,params,buffers=owner

        check=unchanged(core,modules,params,buffers,norm)

        def stamp():
            if not check():
                return None
            _count("prefix_single_pass" if check.single_pass else "prefix_public_views")
            return (_key(step(),torch,0), _key(state_token(core),torch,0),
                    tuple(t._version for t in params+buffers))

        @wraps(original)
        def run(*args,**kw):
            nonlocal verified
            if verify_pair and stats["pair_rejected"]:
                stats["bypass"] += 1
                return original(*args, **kw)
            if history and (torch.is_grad_enabled() or core.training):
                stats["bypass"]+=1
                return original(*args,**kw)
            def bypass():
                stats["bypass"]+=1
                cache.clear()
                return original(*args,**kw)
            if enabled is not None and enabled() is not True:
                return bypass()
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
                    hidden,version,cls,origin,metadata=cache[key]
                    valid=hidden._version==version and not hidden.requires_grad
                    if metadata:
                        valid = valid and origin is core and _valid_metadata(metadata, core, torch, ids.numel())
            except (ValueError,AttributeError,TypeError,RuntimeError):
                return bypass()
            if before is None:
                return bypass()
            # Cross-owner reuse requires an independent forward under the same
            # state. The input is part of the cache key, not the attestation.
            candidate = None
            if verify_pair:
                token = before[1:]
                if valid and verified != token:
                    if origin is not core:
                        candidate = (hidden, version, cls)
                    valid = False
            if valid:
                stats["hits"]+=1
                cache.move_to_end(key)
                _count("rollout_history" if history else "shared_prefix")
                if metadata:
                    _count("prefix_metadata_hit")
                return cls(last_hidden_state=norm(hidden), **{k: v[0] for k,v in metadata.items()})
            if cache and next(iter(cache))[0]!=before:
                cache.clear()
            cache.pop(key,None)
            stats["misses"]+=1
            seen=[]
            hook=norm.register_forward_hook(lambda m,x,y:seen.append((x,y)))
            try:
                result=original(*args,**kw)
            finally:
                hook.remove()
            try:
                if (len(seen)==1 and len(seen[0][0])==1 and not seen[0][0][0].requires_grad
                        and (owner_metadata or set(result.keys())=={"last_hidden_state"})
                        and result.last_hidden_state is seen[0][1] and stamp()==before):
                    metadata = _metadata(result, core, torch, ids.numel()) if owner_metadata else {}
                    hidden=seen[0][0][0].detach()
                    if candidate is not None:
                        previous, old_version, old_cls = candidate
                        stats["pair_checks"] += 1
                        if (type(result) is not old_cls or previous._version != old_version
                                or hidden.dtype != previous.dtype or hidden.shape != previous.shape
                                or hidden.device != previous.device
                                or hidden.cpu().numpy().tobytes() != previous.cpu().numpy().tobytes()):
                            stats["pair_rejected"] += 1
                            cache.clear()
                            return result
                        verified = token
                    if len(cache)>=capacity:
                        cache.popitem(last=False)
                    cache[key]=(hidden,hidden._version,type(result),core,metadata)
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


def shared_prefix(policy,reference,policy_norm,reference_norm,*,step,state_token,capacity=1,verify_pair=False,owner_metadata=False, enabled=None):
    """Share frozen deterministic computation within one step, up to the final norm.

    Both owners must have equivalent mode-independent prefixes. Caller supplies
    tokens for external state including precision, randomness and execution options.
    verify_pair checks the first matching pair of frozen activations byte for
    byte on the host. It does not establish equivalence for arbitrary inputs.
    If enabled() does not return True, clear entries and run the original model.
    """
    if type(capacity) is not int or capacity<=0:
        raise ValueError("capacity must be a positive number of entries")
    if enabled is not None and not callable(enabled):
        raise TypeError("enabled must be a predicate")
    if type(owner_metadata) is not bool or (owner_metadata and policy is not reference):
        raise ValueError("Read-only metadata requires a single backbone")
    if type(verify_pair) is not bool or (verify_pair and policy is reference):
        raise ValueError("Pair verification requires distinct owners and a boolean flag")
    return _shared(policy,reference,policy_norm,reference_norm,step=step,
                   state_token=state_token,history=False,capacity=capacity,verify_pair=verify_pair,
                   owner_metadata=owner_metadata, enabled=enabled)


def rollout_history(backbone,final_norm,*,state_token,capacity=16):
    """Bounded inference cache for a deterministic text backbone with a live final norm.

    Only frozen prefix activations are reused. The caller must declare external
    state such as tokenizer, precision and randomness in state_token(backbone).
    The backbone must have a single last_hidden_state output equal to the final norm.
    Use with one owner, no other forward modifications during the scope.
    """
    if type(capacity) is not int or capacity<=0:
        raise ValueError("capacity must be a positive number of entries")
    return _shared(backbone,backbone,final_norm,final_norm,step=lambda:0,
                   state_token=state_token,history=True,capacity=capacity)


def frozen_features(backbone, final_norm, *, state_token, deterministic=False,
                    capacity=1, owner_metadata=False):
    """Bounded cross-step reuse for a single frozen text feature extractor.

    Explicit opt-in after adapter installation. The caller guarantees a pure
    prefix, no untracked mutation, no randomness and no use of the live scale
    elsewhere in this prefix. state_token must cover any external changes,
    including autocast, precision, adapters and configuration. Only the
    detached input to the last norm is reused. Its scale stays differentiable.
    Evaluation and no-grad calls flush entries and run the original forward.
    """
    import torch
    if deterministic is not True or not callable(state_token):
        raise ValueError("Declare a deterministic prefix and its external state")
    if not any(p is final_norm.weight for p in backbone.parameters()):
        raise ValueError("Expected an owned final normalization weight")
    def active():
        return bool(backbone.training and torch.is_grad_enabled())
    def state(core):
        return (bool(core.training), bool(torch.is_grad_enabled()), state_token(core))
    return shared_prefix(backbone, backbone, final_norm, final_norm, step=lambda: 0,
                         state_token=state, capacity=capacity, owner_metadata=owner_metadata,
                         enabled=active)

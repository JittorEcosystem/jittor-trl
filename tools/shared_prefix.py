"""Step-local reuse for the offline, deterministic policy/reference benchmark."""
from functools import wraps


def identity(value, torch, limit):
    if value is None or type(value) in (int, bool, float, str):
        return (type(value), value)
    if isinstance(value, torch.Tensor):
        if value.requires_grad or value.numel() > limit:
            raise ValueError
        return (str(value.device), str(value.dtype), tuple(value.shape),
                value.detach().cpu().numpy().tobytes())
    if isinstance(value, dict):
        return (dict, tuple((k, identity(v, torch, limit)) for k, v in sorted(value.items())))
    if isinstance(value, tuple):
        return (tuple, tuple(identity(v, torch, limit) for v in value))
    raise ValueError


def _owner_check(core, parameters, buffers, stats=None):
    """Check both registrations in a single walk on the Jittor frontend.

    Keep the original tensor references alive, including tied slots. Fall back
    to public iterators unless we can account for every parameter and buffer.
    """
    def slow():
        return (tuple(map(id, core.parameters())) == parameter_ids
                and tuple(map(id, core.buffers())) == buffer_ids)

    parameter_ids = tuple(map(id, parameters))
    buffer_ids = tuple(map(id, buffers))
    if not callable(getattr(type(core), "_var_attrs", None)):
        return slow

    modules = tuple(core.modules())
    if not all(callable(getattr(type(m), "_var_attrs", None)) for m in modules):
        return slow
    slots = tuple(tuple(m._var_attrs()) for m in modules)
    all_ids = {id(v) for items in slots for _, v in items}
    if not all_ids.issuperset(parameter_ids + buffer_ids):
        return slow

    def same():
        current = core.modules()
        if len(current) != len(modules):
            return False
        extra = []
        for m, owner, saved in zip(current, modules, slots):
            if m is not owner:
                return False
            items = m._var_attrs()
            if len(items) > len(saved):
                # Generation may publish temporary outputs on the module.
                # Require the original slots and independently check the
                # complete public parameter/buffer inventory before reuse.
                active = dict(items)
                if any(active.get(k) is not v for k, v in saved):
                    return False
                extra.extend((type(m).__name__, k) for k in active if k not in dict(saved))
                continue
            if len(items) != len(saved):
                return False
            for (name, value), (old_name, old_value) in zip(items, saved):
                if old_name != name or old_value is not value:
                    return False
        if extra:
            if not callable(getattr(core, "parameters", None)) or not callable(getattr(core, "buffers", None)):
                return False
            if not slow():
                return False
            if stats is not None:
                stats["unregistered_slots"] = sorted(set(extra))
        return True

    return same


def shared_prefix(policy, reference, body, torch, steps, stats, *, capacity=1, enabled=None):
    """For a single frozen-backbone policy or its verified copy with a distinct scale."""
    single_policy = policy is reference
    left, right = getattr(policy, body), getattr(reference, body)
    for a, b in zip(policy.parameters(), reference.parameters(), strict=True):
        if a is left.norm.weight and b is right.norm.weight and (single_policy or not b.requires_grad):
            continue
        if a is not b or a.requires_grad:
            raise ValueError("Expected a shared frozen backbone")
    if any(a is not b for a,b in zip(policy.buffers(), reference.buffers(), strict=True)):
        raise ValueError("Expected shared buffers")
    for text in (left, right):
        if getattr(text.config, "attention_dropout", None) != 0 or any(
                getattr(m, "p", 0) for m in text.modules() if "Dropout" in type(m).__name__):
            raise ValueError("Stochastic decoder")
    if type(capacity) is not int or not 1 <= capacity <= 8:
        raise ValueError("Expected one to eight entries per step")
    from collections import OrderedDict
    last = OrderedDict()

    def entry(core, text):
        original = core.forward
        norm = text.norm
        params = tuple(core.parameters())
        buffers = tuple(core.buffers())
        frozen = tuple(p for p in params if p is not norm.weight)
        owners_match = _owner_check(core, params, buffers, stats)
        drops = tuple(m for m in text.modules() if "Dropout" in type(m).__name__)

        def state():
            # Verify the owner on each side. Object replacement invalidates sharing.
            if (getattr(core, body) is not text or text.norm is not norm
                    or text.config.attention_dropout != 0 or any(m.p for m in drops)
                    or any(p.requires_grad for p in frozen)
                    or not owners_match()):
                return None
            try:
                return tuple(p._version for p in frozen + buffers)
            except (AttributeError, RuntimeError):
                return None

        @wraps(original)
        def forward(*args, **kw):
            if enabled is not None and not enabled():
                return original(*args, **kw)
            ids = kw.get("input_ids", args[0] if args else None)
            if (ids is None or ids.ndim != 2 or kw.get("use_cache") or
                    kw.get("past_key_values") is not None or kw.get("output_attentions")
                    or kw.get("output_hidden_states") or kw.get("return_dict") is False
                    or kw.get("inputs_embeds") is not None or kw.get("pixel_values") is not None):
                return original(*args, **kw)
            try:
                stamp = state()
                if stamp is None:
                    last.clear()
                    return original(*args, **kw)
                key = (steps[0], stamp, identity((args,kw), torch, ids.numel()))
            except ValueError:
                return original(*args, **kw)
            if last and next(iter(last))[0] != steps[0]:
                last.clear()
            if key in last:
                hidden, cls, extras = last[key]
                last.move_to_end(key)
                stats["hits"] += 1
                return cls(last_hidden_state=norm(hidden), **extras)
            stats["misses"] += 1
            seen = []
            hook = norm.register_forward_hook(lambda m, xs, y: seen.append((xs, y)))
            try:
                result = original(*args, **kw)
            finally:
                hook.remove()
            if (stamp == state() and len(seen)==1 and len(seen[0][0])==1 and not seen[0][0][0].requires_grad
                    and getattr(result,"last_hidden_state",None) is seen[0][1]
                    and set(result.keys()) <= {"last_hidden_state", "rope_deltas"}):
                extras = {k:v for k,v in result.items() if k != "last_hidden_state"}
                if len(last) >= capacity:
                    last.popitem(last=False)
                last[key] = (seen[0][0][0].detach(), type(result), extras)
            else:
                reason = ("observations" if len(seen)!=1 or len(seen[0][0])!=1 else
                          "gradient" if seen[0][0][0].requires_grad else
                          "postprocess" if getattr(result,"last_hidden_state",None) is not seen[0][1] else
                          "extra:" + ",".join(result.keys()))
                stats[reason] = stats.get(reason, 0)+1
            return result
        return core, "forward", forward
    return [entry(policy,left)] if single_policy else [entry(policy,left),entry(reference,right)]

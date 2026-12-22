"""One-step reuse for a frozen PPO reference shared with the critic.

The pinned benchmark consumes the backbone output read-only. The policy and
both score heads remain outside this wrapper. No weights or logits are cached.
"""
from functools import wraps
from shared_prefix import identity, _owner_check


def critic_entry(core, torch, step, stats):
    params = tuple(core.parameters())
    buffers = tuple(core.buffers())
    if any(p.requires_grad for p in params) or "forward" in vars(core):
        raise ValueError("Expected the original frozen critic backbone")
    owns = _owner_check(core, params, buffers)
    drops = tuple(m for m in core.modules() if "Dropout" in type(m).__name__)
    original = core.forward
    previous = result = None

    def state():
        if (any(m.p for m in drops) or any(p.requires_grad for p in params)
                or getattr(core.config, "use_cache", True) or not owns()):
            return None
        try:
            return tuple(p._version for p in params + buffers)
        except (AttributeError, RuntimeError):
            return None

    @wraps(original)
    def forward(*args, **kw):
        nonlocal previous, result
        ids = kw.get("input_ids")
        if (args or ids is None or ids.ndim != 2 or kw.get("past_key_values") is not None
                or kw.get("use_cache") or not kw.get("output_hidden_states")
                or kw.get("return_dict") is False):
            previous = result = None
            return original(*args, **kw)
        effective = {k: v for k, v in kw.items() if v is not None and k != "use_cache"}
        effective.setdefault("return_dict", True)
        try:
            stamp = state()
            key = (step(), stamp, identity(effective, torch, ids.numel()))
        except (TypeError, ValueError, AttributeError):
            stamp = None
        if stamp is None:
            previous = result = None
            return original(*args, **kw)
        # The pinned reference and critic scoring calls never consume a
        # generation cache. Some nested text configs otherwise default to
        # returning one even when the outer config disables caching.
        kw["use_cache"] = False
        if key == previous:
            stats["hits"] += 1
            return result
        previous = result = None
        stats["misses"] += 1
        out = original(*args, **kw)
        states = getattr(out, "hidden_states", None)
        if (states and not any(t.requires_grad for t in states)
                and getattr(out, "past_key_values", None) is None
                and state() == stamp):
            previous, result = key, out
        return out
    return core, "forward", forward

"""Single-owner TRL training scopes for explicitly stable module trees."""
from contextlib import contextmanager
from functools import wraps

from . import _count


@contextmanager
def stable_gradient_clear(model, *, fixed_topology=False, topology_version=None):
    """Cache a deduplicated parameter roster, never gradients or trainability.

    Enter after wrapping and adapter installation. Only for plain single-device
    training. Either declare an immutable parameter roster or supply a monotonic
    integer callback covering ALL parameter additions, removals and replacements.
    A changed version permanently switches back to the original zero_grad.
    Changing requires_grad alone needs no invalidation. Never nest on one owner.
    """
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError("Requires Jittor torch")
    if not ((fixed_topology is True and topology_version is None) or
            (fixed_topology is False and callable(topology_version))):
        raise ValueError("Declare fixed topology or supply a version reader")
    base = torch.nn.Module
    original = model.zero_grad
    if (not isinstance(model, base) or 'zero_grad' in vars(model)
            or getattr(original, '__func__', None) is not base.zero_grad
            or getattr(model.parameters, '__func__', None) is not base.parameters
            or getattr(model, '_is_replica', False)):
        raise ValueError("Expected plain model parameter and gradient methods")
    def version():
        value = 0 if fixed_topology else topology_version()
        if type(value) is not int:
            raise TypeError("Expected an integer topology version")
        return value
    initial = version()
    params = tuple(model.parameters())
    if (not params or len({id(p) for p in params}) != len(params)
            or any(p.device != params[0].device for p in params)
            or params[0].device.type != "cuda" or version() != initial):
        raise ValueError("Expected stable, unique parameters on one CUDA device")
    stats = dict(hits=0, fallback=0)
    stale = False

    @wraps(original)
    def clear(set_to_none=True):
        nonlocal stale
        if not stale and version() != initial:
            stale = True
        if stale or set_to_none is not True:
            stats["fallback"] += 1
            return original(set_to_none=set_to_none)
        for p in params:
            if p.grad is not None:
                p.grad = None
        stats["hits"] += 1
        _count("stable_gradient_clear")

    model.zero_grad = clear
    try:
        yield stats
        if not stale and version() == initial:
            current = tuple(model.parameters())
            if len(current) != len(params) or any(x is not y for x,y in zip(params,current)):
                raise RuntimeError("Parameter roster changed without invalidation")
    finally:
        if vars(model).get("zero_grad") is not clear:
            raise RuntimeError("Gradient method ownership changed")
        delattr(model, "zero_grad")

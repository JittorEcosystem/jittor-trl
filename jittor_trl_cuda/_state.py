"""Validate a frozen module tree without three recursive enumerations per lookup."""


_BACKWARD = ("_full_backward_hooks", "_backward_hooks", "_backward_pre_hooks", "_input_backward_hooks", "_output_backward_hooks")
_FORWARD = ("_forward_pre_hooks", "_forward_hooks")
_FIELDS = _BACKWARD + _FORWARD + ("p", "config")


def _plain_type(cls):
    """Only use direct fields for ordinary objects or standard Jittor tables."""
    import sys
    from types import GetSetDescriptorType
    if type(cls) is not type or cls.__getattribute__ is not object.__getattribute__:
        return False
    core = getattr(sys.modules.get("jittor._core.module"), "Module", None)
    shim = sys.modules.get("jittor.compat.torch.installers.nn.module_methods")
    missing = getattr(cls, "__getattr__", None)
    standard = core is not None and core in cls.__mro__
    if missing is not None:
        if not standard or shim is None or missing is not getattr(shim, "_getattr", None):
            return False
        if getattr(shim, "_ORIG_MODULE_GETATTR", None) is not core.__getattr__:
            return False
    for base in cls.__mro__:
        namespace = vars(base)
        if "__dict__" in namespace and type(namespace["__dict__"]) is not GetSetDescriptorType:
            return False
        if base is core:
            # The four properties call _hooks(..., create=True). Reading them
            # via getattr would allocate empty tables and mark the module.
            for name in _FORWARD + ("_backward_hooks", "_backward_pre_hooks"):
                prop = namespace.get(name)
                if (type(prop) is not property or getattr(prop.fget, "__module__", None) != core.__module__
                        or prop.fget.__name__ != name):
                    return False
            if any(k in namespace for k in ("p","config","_input_backward_hooks",
                                             "_output_backward_hooks","_full_backward_hooks")):
                return False
        elif any(name in namespace for name in _FIELDS) or "_hooks" in namespace:
            return False
    return True


def _live_fields(modules):
    """Cache only the lookup method per class per scan, never a hook value."""
    ordinary = {}
    for m in modules:
        cls = type(m)
        key = id(cls)
        plain = ordinary.get(key)
        if plain is None:
            plain = ordinary[key] = _plain_type(cls)
        fields = getattr(m, "__dict__", None) if plain else None
        if fields is not None and "_hooks" not in fields:
            yield m, fields.get
        else:
            yield m, lambda name, default=None, owner=m: getattr(owner, name, default)


def _global_hooks_active():
    """Global callbacks can observe or replace any skipped child invocation."""
    import sys
    registry = sys.modules.get("torch.nn.modules.module")
    if registry is None:
        return False
    tables = vars(registry)
    return bool(tables.get("_global_forward_hooks") or tables.get("_global_forward_pre_hooks")
                or tables.get("_global_backward_hooks") or tables.get("_global_backward_pre_hooks"))


def unsafe_hooks(modules, observers):
    if _global_hooks_active():
        return True
    for _, get in _live_fields(modules):
        if (get("_full_backward_hooks") or get("_backward_hooks") or get("_backward_pre_hooks")
                or get("_input_backward_hooks") or get("_output_backward_hooks")):
            return True
        for key in _FORWARD:
            hooks = get(key)
            if hooks and any(not any(fn is allowed for allowed in observers) for fn in hooks.values()):
                return True
    return False


def _layout(modules, norm, root=None, dynamic_fields=()):
    # This Jittor facility is optional. Match its result to the public views
    # before using it, and compare names, roles and tensor identity on each call.
    entries=[]
    params={}
    buffers={}
    for i,module in enumerate(modules):
        for name,tensor,role in module._var_roles():
            if module is norm and tensor is norm.weight and name=="weight":
                continue
            if role=="parameter":
                params[id(tensor)]=tensor
            elif role in ("buffer","non_persistent_buffer"):
                buffers[id(tensor)]=tensor
            elif role!="plain":
                raise ValueError("Unknown tensor registration")
            # Only the root's declared plain attributes are separately
            # fingerprinted at lookup and checked again after forward.
            if (role == "plain" and module is root and name in dynamic_fields
                    and vars(module).get(name) is tensor):
                continue
            entries.append((i,name,role,id(tensor)))
    return tuple(entries),tuple(params),tuple(buffers)


def _matches_layout(modules, norm, root, dynamic_fields, entries):
    """Compare live registrations directly with the pinned, ordered layout.

    The ordered records already determine both deduplicated public views.
    Never compare tensors by value or retain a mutable registry as a snapshot.
    """
    index = 0
    end = len(entries)
    for i, module in enumerate(modules):
        for name, tensor, role in module._var_roles():
            if module is norm and tensor is norm.weight and name == "weight":
                continue
            if (role == "plain" and module is root and name in dynamic_fields
                    and vars(module).get(name) is tensor):
                continue
            if index == end:
                return False
            owner, field, kind, identity = entries[index]
            if owner != i or field != name or kind != role or identity != id(tensor):
                return False
            index += 1
    return index == end


def unchanged(core, modules, params, buffers, norm=None, *, forward_observers=None, dynamic_fields=()):
    """Return a live predicate. A missing or different registry keeps public checks."""
    node_ids=tuple(map(id,modules))
    param_ids=tuple(map(id,params))
    buffer_ids=tuple(map(id,buffers))
    try:
        initial=_layout(modules,norm,core,dynamic_fields)
        if initial[1:]!=(param_ids,buffer_ids):
            initial=None
    except (AttributeError,TypeError,ValueError,RuntimeError):
        initial=None

    def check():
        if _global_hooks_active() or tuple(map(id,core.modules()))!=node_ids:
            return False
        if initial is None:
            if tuple(id(p) for p in core.parameters() if norm is None or p is not norm.weight)!=param_ids:
                return False
            if tuple(map(id,core.buffers()))!=buffer_ids:
                return False
        elif not _matches_layout(modules, norm, core, dynamic_fields, initial[0]):
            return False
        if any(t.requires_grad for t in params+buffers):
            return False
        for m, get in _live_fields(modules):
            hooks=get("_forward_hooks")
            if hooks and (forward_observers is None or not forward_observers(m,hooks)):
                return False
            if (get("_forward_pre_hooks") or get("_full_backward_hooks") or get("_backward_pre_hooks")
                    or get("_backward_hooks") or get("_input_backward_hooks")
                    or get("_output_backward_hooks") or get("p",0)
                    or getattr(get("config"),"attention_dropout",0)):
                return False
        return True
    check.single_pass=initial is not None
    return check

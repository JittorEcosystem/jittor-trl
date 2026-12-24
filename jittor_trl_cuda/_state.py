"""Validate a frozen module tree without three recursive enumerations per lookup."""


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
        if tuple(map(id,core.modules()))!=node_ids:
            return False
        if initial is None:
            if tuple(id(p) for p in core.parameters() if norm is None or p is not norm.weight)!=param_ids:
                return False
            if tuple(map(id,core.buffers()))!=buffer_ids:
                return False
        elif _layout(modules,norm,core,dynamic_fields)!=initial:
            return False
        if any(t.requires_grad for t in params+buffers):
            return False
        for m in modules:
            hooks=getattr(m,"_forward_hooks",None)
            if hooks and (forward_observers is None or not forward_observers(m,hooks)):
                return False
            if (getattr(m,"_forward_pre_hooks",None)
                    or getattr(m,"_backward_hooks",None) or getattr(m,"_input_backward_hooks",None)
                    or getattr(m,"_output_backward_hooks",None) or getattr(m,"p",0)
                    or getattr(getattr(m,"config",None),"attention_dropout",0)):
                return False
        return True
    check.single_pass=initial is not None
    return check

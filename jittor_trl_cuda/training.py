"""Single-owner TRL training scopes for explicitly stable module trees."""
from contextlib import contextmanager
from functools import wraps

from . import _count


@contextmanager
def stable_gradient_clear(model, *, fixed_topology=False, topology_version=None, fixed_trainability=False):
    """Cache a deduplicated parameter roster, never gradients or trainability.

    Enter after wrapping and adapter installation. Only for plain single-device
    training. Either declare an immutable parameter roster or supply a monotonic
    integer callback covering ALL parameter additions, removals and replacements.
    A changed version permanently switches back to the original zero_grad.
    By default changing requires_grad alone needs no invalidation. When
    fixed_trainability=True the caller guarantees constant requires_grad flags
    and no writes to frozen gradients throughout the scope. Never nest.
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

    targets = params
    if fixed_trainability is not False:
        if fixed_trainability is not True or fixed_topology is not True:
            raise ValueError("Static trainability requires fixed topology")
        flags = tuple(bool(p.requires_grad) for p in params)
        targets = tuple(p for p, live in zip(params, flags) if live)
        frozen = tuple(p for p, live in zip(params, flags) if not live)
        if not targets or any(p.grad is not None for p in frozen):
            raise ValueError("Expected trainable parameters and no frozen gradients")
        stats.update(trainable=len(targets), frozen=len(frozen))

    @wraps(original)
    def clear(set_to_none=True):
        nonlocal stale
        if not stale and version() != initial:
            stale = True
        if stale or set_to_none is not True:
            stats["fallback"] += 1
            return original(set_to_none=set_to_none)
        for p in targets:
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
            if fixed_trainability and (flags != tuple(bool(p.requires_grad) for p in params)
                                       or any(p.grad is not None for p in frozen)):
                raise RuntimeError("Static trainability or frozen gradient contract violated")
    finally:
        if vars(model).get("zero_grad") is not clear:
            raise RuntimeError("Gradient method ownership changed")
        delattr(model, "zero_grad")


@contextmanager
def _override(owner, key, implementation):
    if key in vars(owner):
        raise ValueError("Instance method already owned")
    setattr(owner, key, implementation)
    try:
        yield
    finally:
        if vars(owner).get(key) is not implementation:
            raise RuntimeError("Method ownership changed")
        delattr(owner, key)


@contextmanager
def stable_trainer(trainer, *, fixed_topology=False, fixed_trainability=False, fixed_children=False, stable_mode=False):
    """Single-owner, unsharded TRL training with fixed parameter identities and shapes.

    Call only after all adapters are attached. Gradient values, requires_grad,
    token counts and learning rates remain live by default. With fixed_trainability
    the caller must keep trainability fixed and frozen gradients absent. Use the ordinary Trainer for
    dynamic module trees, resizing or parameter replacement.
    """
    from contextlib import ExitStack
    from hashlib import sha256
    from pathlib import Path
    from transformers import trainer as hf
    from transformers.modeling_utils import ModuleUtilsMixin
    from accelerate.utils import DistributedType

    model = trainer.model
    if (fixed_topology is not True or trainer.accelerator.num_processes != 1
            or trainer.accelerator.distributed_type != DistributedType.NO
            or getattr(trainer, "is_deepspeed_enabled", False)
            or getattr(trainer, "is_fsdp_enabled", False)
            or sha256(Path(hf.__file__).read_bytes()).hexdigest() !=
               "b757bdd2f1bc7cb91ea3200111057e30c3731d0ed1ec64266f1f2f078d8fca92"):
        raise ValueError("Expected a fixed, single-process Transformers 5.9.0 trainer")

    with ExitStack() as stack:
        stats = stack.enter_context(stable_gradient_clear(model, fixed_topology=True, fixed_trainability=fixed_trainability))
        stats.update(grad_norm=0, parameter_count=0)
        if stable_mode:
            import torch
            from jittor.compat.torch.installers.nn.module_methods import _train
            stats["mode"] = stack.enter_context(_stable_mode(model, torch.nn.Module, _train))
        if fixed_children:
            stats["children"] = stack.enter_context(_fixed_children(model))
        params = tuple(model.parameters())
        shapes = tuple(tuple(p.shape) for p in params)
        live = tuple(p for p in params if p.requires_grad) if fixed_trainability else params
        norm = trainer._get_grad_norm
        if (getattr(norm, "__func__", None) is hf.Trainer._get_grad_norm
                and "_get_grad_norm" not in vars(trainer)):
            @wraps(norm)
            def get_norm(model, grad_norm=None):
                if (grad_norm is None and model is trainer.model and model is owner
                        and trainer.accelerator.distributed_type == DistributedType.NO):
                    grad_norm = trainer.accelerator.clip_grad_norm_(list(live),float("inf"))
                    stats["grad_norm"] += 1
                    _count("roster_grad_norm")
                return norm(model, grad_norm)
            owner = model
            stack.enter_context(_override(trainer, "_get_grad_norm", get_norm))
        count = getattr(model, "num_parameters", None)
        if (getattr(count, "__func__", None) is ModuleUtilsMixin.num_parameters
                and "num_parameters" not in vars(model) and not getattr(model,"is_loaded_in_4bit",False)):
            size = count(exclude_embeddings=True)
            @wraps(count)
            def num_parameters(only_trainable=False, exclude_embeddings=False):
                if only_trainable is False and exclude_embeddings is True:
                    stats["parameter_count"] += 1
                    _count("roster_parameter_count")
                    return size
                return count(only_trainable, exclude_embeddings)
            stack.enter_context(_override(model, "num_parameters", num_parameters))
        yield stats
        if shapes != tuple(tuple(p.shape) for p in params):
            raise RuntimeError("Parameter shapes changed in a fixed training scope")


@contextmanager
def stable_module_walk(model, *, fixed_topology=False, topology_version=None):
    """Reuse only the traversal order of a plain Jittor module tree.

    Single owner after model preparation. Either guarantee an immutable tree
    or supply a monotonic integer version covering additions, removals, order
    and replacement. Return a new list for each caller. Never cache tensors,
    training flags, parameters or hook state.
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
    original = getattr(model, "modules", None)
    if (not isinstance(model, base) or "modules" in vars(model)
            or getattr(original, "__func__", None) is not base.modules):
        raise ValueError("Expected the standard modules method")

    def version():
        v = 0 if fixed_topology else topology_version()
        if type(v) is not int:
            raise TypeError("Expected an integer topology version")
        return v

    start = version()
    nodes = original()
    if (type(nodes) is not list or not nodes or nodes[0] is not model
            or len(set(map(id, nodes))) != len(nodes) or version() != start):
        raise ValueError("Expected a stable deduplicated traversal")
    order = tuple(nodes)
    stats = dict(hits=0, fallback=0, count=len(order))
    stale = False

    @wraps(original)
    def walk():
        nonlocal stale
        if stale or version() != start:
            stale = True
            stats["fallback"] += 1
            return original()
        stats["hits"] += 1
        return list(order)

    with _override(model, "modules", walk):
        yield stats
    if not stale and version() == start and tuple(map(id, original())) != tuple(map(id, order)):
        raise RuntimeError("Unreported module topology change")

@contextmanager
def stable_module_walks(owners, *, fixed_topology=False, topology_version=None):
    """Reuse traversals at explicit entry points, including nested owners.

    The root traversal does not cover modules() called directly on a backbone.
    Each owner gets an independent order and counter. Shared owners are installed
    once. A supplied version must cover topology changes on every owner.
    No parameter, hook, buffer or training-state checks are cached.
    """
    from contextlib import ExitStack
    roots = tuple(owners)
    if not roots:
        raise ValueError("Expected at least one traversal owner")
    unique = {id(root): root for root in roots}
    with ExitStack() as stack:
        stats = [stack.enter_context(stable_module_walk(
            root, fixed_topology=fixed_topology, topology_version=topology_version
        )) for root in unique.values()]
        yield stats


@contextmanager
def _fixed_children(model):
    """Cache standard direct-child lists only under the immutable-tree contract.

    No mode transitions are elided. Custom train methods still execute, including
    repeated visits to modules shared by two parents. Each reader returns a copy.
    """
    from contextlib import ExitStack
    import torch
    base = torch.nn.Module
    stats = dict(nodes=0, reads=0)
    plans = []
    for m in model.modules():
        if (getattr(m.children, "__func__", None) is not base.children
                or getattr(m.dfs, "__func__", None) is not base.dfs
                or "children" in vars(m) or "dfs" in vars(m)):
            continue
        reader = m.children
        nodes = reader()
        if type(nodes) is list:
            plans.append((m,reader,tuple(nodes)))

    def wrap(reader, nodes):
        @wraps(reader)
        def children():
            stats["reads"] += 1
            return list(nodes)
        return children

    with ExitStack() as stack:
        for m,reader,nodes in plans:
            stack.enter_context(_override(m,"children",wrap(reader,nodes)))
        stats["nodes"] = len(plans)
        yield stats
    for m,reader,nodes in plans:
        if tuple(map(id,reader())) != tuple(map(id,nodes)):
            raise RuntimeError("Direct children changed in fixed topology scope")


@contextmanager
def _stable_mode(model, base, standard_train):
    """Fixed topology and methods only. Read all flags on every invocation."""
    from contextlib import ExitStack
    stats = dict(nodes=0, roots=0, unchanged=0, transitions=0, unsupported=0)
    methods = ("train", "children", "dfs", "_set_training_mode", "__setattr__", "__getattribute__")
    memo = {}
    def collect(m):
        # Only standard direct traversal can define an optimizable subtree.
        if id(m) in memo:
            return memo[id(m)]
        memo[id(m)] = None
        if any(key in vars(m) or getattr(type(m), key, None) is not getattr(base, key)
               for key in ("children","dfs","__getattribute__")):
            return None
        children = tuple(m.children())
        parts = [collect(child) for child in children]
        if (any(part is None for part in parts) or hasattr(type(m),"is_train")
                or any(key in vars(m) or getattr(type(m),key,None) is not getattr(base,key)
                       for key in methods)):
            return None
        nodes = {id(m):m}
        for part in parts:
            nodes.update(part)
        memo[id(m)] = nodes
        return nodes

    def bind(root, nodes):
        original = root.train
        @wraps(original)
        def train(mode=True):
            flag = bool(mode)
            if all(m.__dict__.get("is_train") is flag for m in nodes):
                stats["unchanged"] += 1
                return root
            stats["transitions"] += 1
            return original(flag)
        return train

    if base.train is standard_train:
        # A container can own a custom traversal while its registered
        # descendants use entirely standard training methods. Do not
        # override that container or depend on its direct child reader.
        for module in model.modules():
            collect(module)
    descendants = set()
    for key,part in memo.items():
        if part:
            descendants.update(k for k in part if k != key)
    included = set()
    with ExitStack() as stack:
        for key,part in memo.items():
            if not part or key in descendants:
                continue
            root = part[key]
            stack.enter_context(_override(root, "train", bind(root, tuple(part.values()))))
            stats["roots"] += 1
            included.update(part)
        stats["nodes"] = len(included)
        stats["unsupported"] = int(not included)
        yield stats


@contextmanager
def optimizations(model, *, trainer=None, fixed_topology=False,
                  fixed_trainability=False, fixed_children=False, stable_mode=False,
                  clear=False, blocks=False, short=False, gates=False,
                  expansions=False, nonexpanding=False, readout=False, formulas=(), train_scale=False, functional_l2=False):
    """Compose opt-in public scopes after model setup, before training.

    The caller owns the model for the duration. For training helper scopes,
    attach adapters first and explicitly declare fixed topology. With both
    gates and expansions, matched gate pairs own their two projections.
    Nonexpanding maps are opt-in and exclude the output head. No DeltaNet or sampling changes.
    """
    from contextlib import ExitStack
    flags = (fixed_topology, fixed_trainability, fixed_children, stable_mode,
             clear, blocks, short, gates, expansions, nonexpanding, readout, train_scale, functional_l2)
    if any(type(flag) is not bool for flag in flags):
        raise TypeError("Expected boolean scope flags")
    if trainer is not None and (clear or trainer.model is not model):
        raise ValueError("Expected one trainer for this model")
    if (clear or trainer is not None) and not fixed_topology:
        raise ValueError("Training helpers require fixed_topology=True")
    if trainer is None and (fixed_trainability or fixed_children or stable_mode):
        raise ValueError("Training traversal options require a trainer")
    if isinstance(formulas, str):
        raise ValueError("Pass a sequence of normalization formulas")
    formulas = tuple(formulas)
    if set(formulas) - {"offset", "scaled", "power"}:
        raise ValueError("Unknown normalization formula")
    if train_scale and not set(formulas).intersection(("power", "scaled")):
        raise ValueError("Training the scale requires power or scaled normalization")
    stats = {}
    with ExitStack() as stack:
        enter = stack.enter_context
        if blocks or short or gates or expansions or nonexpanding or readout or formulas or functional_l2:
            import jittor_transformers_cuda as ops
            if functional_l2:
                # One namespace may serve both the policy and its frozen teacher.
                import sys
                module = sys.modules.get(type(model).__module__)
                if module is None:
                    raise ValueError("Model defining module is unavailable")
                stats["functional_l2"] = enter(ops.functional_l2_norms(module))
            combined = gates and expansions and callable(getattr(ops, "packed_expansions", None))
            if combined:
                stats["gates"], stats["projections"] = enter(ops.packed_expansions(model, readout=readout))
            elif gates:
                scope = ops.frozen_gates(model, packed=True) if expansions else ops.frozen_gates(model)
                stats["gates"] = enter(scope)
            if short:
                stats["short"] = enter(ops.short_attention(model))
            if blocks:
                stats["blocks"] = enter(ops.frozen_blocks(model))
            if not combined and ((expansions and not gates) or readout):
                stats["projections"] = enter(ops.linear_projections(
                    model, expansions=expansions and not gates, readout=readout))
            if nonexpanding:
                stats["nonexpanding"] = enter(ops.linear_projections(model, nonexpanding=True))
            if formulas:
                stats["norms"] = enter(ops.frozen_norms(
                    model, formulas=formulas, train_scale=train_scale))
        if trainer is not None:
            stats["roster"] = enter(stable_trainer(
                trainer, fixed_topology=True, fixed_trainability=fixed_trainability,
                fixed_children=fixed_children, stable_mode=stable_mode))
        if clear:
            stats["clear"] = enter(stable_gradient_clear(model, fixed_topology=True))
        yield stats


@contextmanager
def frozen_replay(layers, *, state_token, deterministic=False, capacity=3, min_ms=0., record_cuda=True):
    """Opt-in for pure frozen layers. No RNG, data-dependent Python or mutable side effects.

    The caller must account for external state and non-tensor configuration
    through a state_token of simple scalar values, tuples or plain dictionaries.
    The state token is snapshotted by value, retaining type, signed zero and
    dictionary insertion order. Unsupported tokens bypass the capture.
    Require a single owner with no global
    hooks, tied storage, mutation or unregistered trainable captures. Only
    tensor inputs without gradients, tuples and simple constants are eligible.
    An input shape, layout or dtype needs its own recording. A changed module
    registry, parameter version or mode invalidates all captures for that layer.
    Use outside activation checkpointing and distributed training only.
    Set record_cuda=False to replay the executor without retaining a CUDA graph.
    With min_ms > 0, time the first two real calls of each signature.
    Both synchronized calls must reach the requested time floor. A cold
    compilation or an isolated stall on either call is not sufficient.
    """
    import torch, jittor as jt
    from jittor_trl_cuda._state import unchanged
    from contextlib import ExitStack
    from jittor.compat.torch.publication import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError("Frozen layer replay requires Jittor torch")
    layers = tuple(layers)
    if not layers or len(set(map(id,layers))) != len(layers):
        raise ValueError("Supply distinct nonempty frozen layers")
    owners = set()
    for layer in layers:
        ids = set(map(id,layer.modules()))
        if ids & owners:
            raise ValueError("Overlapping layer trees cannot be captured separately")
        owners.update(ids)
    if deterministic is not True or not callable(state_token) or type(capacity) is not int or capacity<1:
        raise ValueError("Expected deterministic layers and positive signature capacity")
    import math
    import time
    if type(record_cuda) is not bool:
        raise ValueError("Expected a boolean CUDA recording option")
    if type(min_ms) not in (float,int) or not math.isfinite(min_ms) or min_ms < 0:
        raise ValueError("Expected a nonnegative finite replay threshold")
    counters=dict(eager=0, captured=0, replayed=0, graph=0, fallback=0, invalidated=0, full=0,
                  sampled_ms=[], warmup_ms=[], skipped=0, warmup=0, rejected={})
    def rejected(reason):
        reasons = counters["rejected"]
        reasons[reason] = reasons.get(reason, 0) + 1
        counters["fallback"] += 1
    cheap = object()
    def sync():
        jt.sync_all()
        if jt.flags.use_cuda:
            torch.cuda.synchronize()
    def install(layer, stack):
        orig=layer.forward
        modules=tuple(layer.modules())
        params,buffers=tuple(layer.parameters()),tuple(layer.buffers())
        from jittor_trl_cuda.critic import _inactive_recorders, _key
        def observer(module, hooks):
            return _inactive_recorders(module, hooks, [], replay_root=layer)
        check=unchanged(layer,modules,params,buffers,forward_observers=observer)
        if not check() or not params:
            raise ValueError("Expected closed frozen layer")
        entries={}
        def clear():
            for entry in entries.values():
                if type(entry) is not float and entry is not cheap:
                    entry.invalidate()
            entries.clear()
        stack.callback(clear)
        def signature(x):
            if isinstance(x,torch.Tensor):
                if x.requires_grad:
                    raise ValueError("input_gradient")
                if not x.numel():
                    raise ValueError("empty_input")
                return (tuple(x.shape),x.dtype,x.device,tuple(x.stride()))
            if type(x) is tuple:return tuple(signature(i) for i in x)
            if x is None or type(x) in (bool,int,float,str):return _key(x,torch,0)
            raise ValueError("unsupported_argument")
        def state():
            token = state_token(layer)
            try:
                # State tokens describe configuration, never tensor contents.
                token_key = _key(token, torch, -1)
            except (ValueError, RecursionError):
                return None
            return (tuple((id(m),m.training,id(vars(m).get("forward",type(m).forward))) for m in modules),
                    tuple((v._version,v.device,v.dtype) for v in params+buffers),
                    token_key,torch.is_autocast_enabled())
        @wraps(orig)
        def forward(*args,**kw):
            nonlocal initial
            eligible = check()
            current = state() if eligible else None
            if initial is None:
                initial = current
            if current is None or current != initial:
                if current is None:
                    rejected("external_state" if eligible else "registry_or_trainability")
                else:
                    fields = ("module_or_mode", "parameter_or_buffer", "external_state", "autocast")
                    rejected(next(name for name, x, y in zip(fields, current, initial) if x != y))
                if entries:
                    counters["invalidated"]+=1
                    clear()
                return orig(*args,**kw)
            try:
                if kw.get("use_cache") or kw.get("past_key_values") is not None:raise ValueError("kv_cache")
                key=(signature(args),tuple((k,signature(v)) for k,v in kw.items()))
            except ValueError as exc:
                rejected(str(exc) if str(exc) in ("kv_cache", "input_gradient", "empty_input", "unsupported_argument") else "signature")
                return orig(*args,**kw)
            if key not in entries:
                if len(entries)>=capacity:
                    counters["full"]+=1
                    return orig(*args,**kw)
                if min_ms:
                    sync()
                    start=time.perf_counter()
                    with torch.no_grad(),jt.flag_scope(auto_graph_replay=0):
                        result=orig(*args,**kw)
                    sync()
                    elapsed=float((time.perf_counter()-start)*1000)
                    entries[key]=elapsed
                    counters["warmup_ms"].append(elapsed)
                    counters["warmup"]+=1
                    return result
                entries[key]=jt.capture_step(orig, record=record_cuda)
            entry=entries[key]
            if entry is cheap:
                counters["skipped"]+=1
                with torch.no_grad():
                    return orig(*args,**kw)
            sample = type(entry) is float
            first_ms = entry if sample else None
            if sample:
                entry=entries[key]=jt.capture_step(orig, record=record_cuda)
                sync()
                start=time.perf_counter()
            old=entry.stats.copy()
            with torch.no_grad(),jt.flag_scope(auto_graph_replay=0):
                result=entry(*args,**kw)
            if sample:
                sync()
                elapsed=(time.perf_counter()-start)*1000
                counters["sampled_ms"].append(elapsed)
                if min(first_ms, elapsed) < min_ms:
                    entry.invalidate()
                    entries[key]=cheap
            if entry.stats["replayed"] > old["replayed"]:
                _count("frozen_layer_replay")
            for name in old:
                if name in counters:counters[name]+=entry.stats[name]-old[name]
            return result
        stack.enter_context(_override(layer,"forward",forward))
        initial=None
    with ExitStack() as stack:
        for layer in layers:
            install(layer,stack)
        yield counters


class _LinearState:
    """A single lexical cache slot. No writes to caller-owned tensors."""
    def __init__(self, index, conv, recurrent):
        self.index = index
        self.layers = {index: self}
        self.conv_states = conv
        self.recurrent_states = recurrent
        self.previous = conv is not None
        self.updated = False

    def has_previous_state(self, index):
        if index != self.index:
            raise ValueError("Unexpected cache slot")
        return self.previous

    def update_conv_state(self, value, index):
        if index != self.index or self.conv_states is not None:
            raise ValueError("Expected one prefill state")
        self.conv_states = value
        return value

    def update_recurrent_state(self, value, index):
        if index != self.index or self.updated:
            raise ValueError("Expected one recurrent state")
        self.updated = True
        self.recurrent_states = value
        return value


@contextmanager
def frozen_state_replay(indexed_layers, *, state_token, deterministic=False, min_ms=0.):
    """Replay frozen deterministic blocks with an explicit two-tensor state.

    Callers must audit the forward contract. Each block owns a single
    LinearAttentionLayer. Prefill writes convolution and recurrent states.
    A decode step mutates its private convolution input and writes one new
    recurrent state. All other dependencies follow frozen_replay. The block
    must return one tensor, without hooks, stochastic or Python side effects.
    """
    from contextlib import ExitStack
    from transformers.cache_utils import DynamicCache, LinearAttentionLayer
    import torch
    items = tuple(indexed_layers)
    if (not callable(state_token) or deterministic is not True or not items
            or len({i for i,_ in items}) != len(items)
            or any(type(i) is not int or i < 0 or layer.training for i,layer in items)):
        raise ValueError("Expected distinct deterministic frozen cache slots")

    class Block(torch.nn.Module):
        def __init__(self, index, layer):
            super().__init__()
            self.layer = layer
            self.index = index
            self.original = layer.forward
            self.eval()

        def forward(self, x, conv, recurrent, names, values):
            slot = _LinearState(self.index, None if conv is None else conv.clone(),
                                None if recurrent is None else recurrent.clone())
            y = self.original(x, past_key_values=slot, **dict(zip(names,values)))
            if (not slot.updated or slot.conv_states is None
                    or not isinstance(y,torch.Tensor)):
                raise RuntimeError("Unsupported cache contract")
            return y, slot.conv_states, slot.recurrent_states

    counts = dict(prefill=0, decode=0, bypass=0)
    def install(block, stack):
        index, orig = block.index, block.original

        @wraps(orig)
        def call(*args, **kwargs):
            cache = kwargs.get("past_key_values")
            if (type(cache) is not DynamicCache or getattr(cache,"offloading",False)
                    or index >= len(cache.layers) or type(cache.layers[index]) is not LinearAttentionLayer
                    or block.layer.training or torch.is_grad_enabled() or len(args)!=1
                    or not isinstance(args[0],torch.Tensor) or args[0].ndim!=3
                    or args[0].requires_grad or kwargs.get("use_cache") is not True):
                counts["bypass"] += 1
                return orig(*args,**kwargs)
            state = cache.layers[index]
            previous = cache.has_previous_state(index)
            if (previous and args[0].shape[1]!=1) or (not previous and args[0].shape[1]<=1):
                counts["bypass"] += 1
                return orig(*args,**kwargs)
            del kwargs["past_key_values"]
            y, conv, recurrent = block(args[0],state.conv_states if previous else None,
                                        state.recurrent_states if previous else None,
                                        tuple(kwargs),tuple(kwargs.values()))
            if previous:
                state.conv_states.copy_(conv)
                counts["decode"] += 1
            else:
                cache.update_conv_state(conv,index)
                counts["prefill"] += 1
            cache.update_recurrent_state(recurrent,index)
            return y
        stack.enter_context(_override(block.layer,"forward",call))

    with ExitStack() as stack:
        blocks = [Block(i,layer) for i,layer in items]
        for block in blocks:
            install(block, stack)
        counts["capture"] = stack.enter_context(frozen_replay(
            blocks, deterministic=True, min_ms=min_ms,
            state_token=lambda b: state_token(b.layer)))
        yield counts

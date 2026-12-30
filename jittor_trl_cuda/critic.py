"""Opt-in, one-entry cache for read-only, deterministic PPO backbone scoring."""
from contextlib import contextmanager
from functools import wraps
from struct import pack
from . import _count
from ._state import unchanged


def _field_key(name):
    # Keep ordinary keyword names available to _row_order. A tensor or
    # user-defined key can depend on identity, so decline it before comparison.
    if type(name) is str:
        return name
    if name is None or type(name) in (bool, int, bytes):
        return type(name), name
    if type(name) is float:
        return float, pack("!d", name)
    if type(name) is tuple:
        return tuple, tuple(_field_key(k) for k in name)
    raise ValueError("Uncacheable mapping key")


def _key(x, torch, limit):
    if type(x) is float:
        return float, pack("!d", x)
    if x is None or type(x) in (bool,int,str,bytes):
        return type(x), x
    if isinstance(x,torch.Tensor):
        if x.requires_grad or x.numel() > limit:
            raise ValueError("Uncacheable tensor")
        # A host copy preserves values but loses the original strides.
        # Reductions can depend on the layout even for equal mask values.
        # Keep layout beside dtype so row permutation checks compare both.
        layout = (str(x.dtype), tuple(x.stride()))
        return str(x.device), layout, tuple(x.shape), x.detach().cpu().numpy().tobytes()
    if type(x) is dict:
        # Both insertion order and key type can affect a deterministic forward.
        return dict, tuple((_field_key(k), _key(v, torch, limit)) for k, v in x.items())
    if type(x) is tuple:
        return tuple,tuple(_key(v,torch,limit) for v in x)
    raise ValueError("Uncacheable argument")


def _versions(out):
    hidden=out.hidden_states
    values=tuple(hidden)+(getattr(out,"last_hidden_state",None),)
    return tuple((id(t),t._version,t.requires_grad) for t in values if t is not None)


def _inactive_recorders(module, hooks, snapshot, *, replay_root=None):
    """Validate Transformers recorders. Replay wraps forward, outside root hooks.

    Whole-backbone caching still requires no active collector. During layer
    replay the outer module call runs root hooks normally. Child hooks may
    be skipped only when the current collector does not request their key.
    """
    import sys
    from types import FunctionType, CodeType
    owner=sys.modules.get("transformers.utils.output_capturing")
    factory=getattr(owner,"install_output_capuring_hook",None)
    collector=getattr(owner,"_active_collector",None)
    if (type(factory) is not FunctionType or factory.__globals__ is not vars(owner)
            or not callable(getattr(collector,"get",None)) or (replay_root is None and collector.get() is not None)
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
        if replay_root is not None and module is not replay_root:
            active = collector.get()
            if active is not None:
                key = dict(zip(fn.__code__.co_freevars, values)).get("key")
                if type(key) is not str or type(active) is not dict or key in active:
                    return False
        snapshot.append((id(module),fn,values))
    return True


_SCORE_FIELDS = frozenset(("input_ids", "attention_mask", "position_ids", "return_dict",
                           "output_hidden_states", "use_cache"))
_EMPTY_FIELDS = frozenset(("past_key_values", "inputs_embeds", "pixel_values",
                           "pixel_attention_mask", "image_hidden_states"))


def _row_order(old, new, shape):
    """Match whole input rows, including masks and positions, without re-sorting training data."""
    from collections import defaultdict, deque
    batch, length = shape
    if batch < 2 or length <= 0 or old[0] is not dict or new[0] is not dict:
        return None
    left, right = old[1], new[1]
    if len(left) != len(right):
        return None
    fields = []
    for (name, a), (other, b) in zip(left, right):
        if name != other:
            return None
        if name not in ("input_ids", "attention_mask", "position_ids"):
            if a != b:
                return None
            continue
        if (len(a) != 4 or len(b) != 4 or a[:3] != b[:3] or a[2] != tuple(shape)
                or len(a[3]) != len(b[3]) or len(a[3]) % batch):
            return None
        fields.append((a[3], b[3], len(a[3]) // batch))
    if not fields:
        return None

    def row(side, i):
        return tuple(field[side][i*width:(i+1)*width] for field in fields for width in (field[2],))

    positions = defaultdict(deque)
    for i in range(batch):
        positions[row(0, i)].append(i)
    order = []
    for i in range(batch):
        choices = positions.get(row(1, i))
        if not choices:
            return None
        order.append(choices.popleft())
    return order


def _take_rows(out, order, torch):
    if set(out.keys()) != {"hidden_states", "last_hidden_state"} or type(out.hidden_states) is not tuple:
        return None
    last = out.last_hidden_state
    tensors = (*out.hidden_states, last)
    if any(not isinstance(t, torch.Tensor) or t.ndim != 3 or t.shape[0] != len(order)
           or t.requires_grad or t.device != last.device for t in tensors):
        return None
    index = torch.tensor(order, dtype=torch.long, device=last.device)
    rows = {id(t): t for t in tensors}
    selected = {k: torch.index_select(t, 0, index) for k,t in rows.items()}
    return type(out)(last_hidden_state=selected[id(last)],
                     hidden_states=tuple(selected[id(t)] for t in out.hidden_states))


def _wrapper(core, torch, step, state_token, counts, *, cache_free=False, independent_rows=False, empty_fields=_EMPTY_FIELDS):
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
                    or any(k not in _SCORE_FIELDS and (v is not None or k not in empty_fields)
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
            if (independent_rows and previous is not None and stamp is not None
                    and previous[0] == stamp and _versions(result) == versions):
                order = _row_order(previous[1], key[1], ids.shape)
                if order is not None:
                    reordered = _take_rows(result, order, torch)
                    if reordered is not None:
                        counts["hits"] += 1
                        counts["reordered"] += 1
                        _count("critic_reuse")
                        return reordered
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
def critic_cache(reference, critic, *, step, state_token, cache_free=False,
                 independent_rows=False, empty_text_options=False):
    """Share one frozen backbone within a step. Heads always execute.

    The two arguments must be the same backbone. Only use for deterministic
    calls with read-only hidden states. state_token() must describe all external
    state (including randomness and precision) that can influence the result.
    cache_free is for full-sequence text scoring only. The caller must not
    consume KV outputs. The shared backbone must declare use_cache=False.
    Set independent_rows only for deterministic backbones whose outputs
    permute with input rows and that have no cross-example operations.
    empty_text_options opts into text-only backbones where omitted optional
    modalities and labels are equivalent to explicitly passing None. Nonempty
    values and unknown fields always bypass the cache in this mode.
    Explicit cache requests and unsupported inputs keep the original path.
    """
    import torch
    if reference is not critic or "forward" in vars(reference):
        raise ValueError("Requires one shared backbone with an unmodified forward")
    if not callable(step) or not callable(state_token):
        raise TypeError("Expected step and external state readers")
    counts=dict(hits=0,misses=0,bypass=0)
    if type(independent_rows) is not bool or (independent_rows and not cache_free):
        raise ValueError("Independent scoring requires cache-free inputs")
    if independent_rows:
        counts["reordered"] = 0
    if type(cache_free) is not bool:
        raise ValueError("Expected a boolean cache_free option")
    if cache_free:
        from inspect import Parameter, signature
        param = signature(reference.forward).parameters.get("use_cache")
        if (param is None or param.kind not in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)
                or getattr(getattr(reference, "config", None), "use_cache", None) is not False):
            raise ValueError("Expected a cache-disabled scoring backbone with use_cache support")
        counts["explicit_no_cache"] = 0
    if type(empty_text_options) is not bool or (empty_text_options and not cache_free):
        raise ValueError("Optional text-only fields require cache-free scoring")
    fields = _EMPTY_FIELDS
    if empty_text_options:
        fields = fields.union(("pixel_values_videos", "input_features", "input_features_mask",
                               "mm_token_type_ids", "per_layer_inputs", "image_position_ids",
                               "video_position_ids", "labels"))
    run=_wrapper(reference,torch,step,state_token,counts,cache_free=cache_free,
                 independent_rows=independent_rows,empty_fields=fields)
    reference.forward=run
    try:
        yield counts
    finally:
        if vars(reference).get("forward") is not run:
            raise RuntimeError("Backbone ownership changed")
        delattr(reference,"forward")

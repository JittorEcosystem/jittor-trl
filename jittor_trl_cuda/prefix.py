"""Step-local sharing of deterministic hidden states, never output scores."""
from contextlib import contextmanager
from jittor_trl_cuda._scope import CallScope
from collections import OrderedDict
from functools import wraps

from . import _count
from .critic import _key
from ._state import unchanged


def _feature_bytes(value, torch):
    """Compare logical elements including BF16 sign bits without a float cast."""
    value = value.cpu()
    if value.dtype == getattr(torch, "bfloat16", None):
        value = value.contiguous().view(torch.int16)
    return value.numpy().tobytes()


_detached_reference = CallScope("detached_reference", default=None)


@contextmanager
def _reference_forward(network):
    """Publish one frozen feature only after the scoring view detaches its output."""
    pending = []
    token = _detached_reference.set((network, pending))
    try:
        yield
    finally:
        _detached_reference.reset(token)
    if len(pending) == 1:
        pending[0]()


class PairedPrefill:
    """Share prompts and optionally matching full decoding inputs within a pair.

    Only for deterministic, cache-free evaluation with equivalent frozen
    backbones. The first matching pair must produce byte-identical features.
    Use a separate instance per trainer and prefix scope.
    """
    def __init__(self, *, shared_decode=False, implicit_positions_only=False):
        if type(implicit_positions_only) is not bool:
            raise TypeError("implicit_positions_only must be a bool")
        self.implicit_positions_only = implicit_positions_only
        if type(shared_decode) is not bool:
            raise TypeError("shared_decode must be a bool")
        self.shared_decode = shared_decode
        self._window = CallScope("paired_prefill", default=None)

    @contextmanager
    def generation(self):
        if self._window.get() is not None:
            raise RuntimeError("Nested paired generation")
        entries = OrderedDict()
        token = self._window.set((set(), entries))
        try:
            yield
        finally:
            entries.clear()
            self._window.reset(token)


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


def _input_key(args, kw, ids, torch, axes):
    positions = kw.get("position_ids")
    limit = ids.numel()
    if not axes or not isinstance(positions, torch.Tensor) or positions.numel() <= limit:
        return _key((args, kw), torch, limit)
    if (positions.dtype not in (torch.int32, torch.int64) or positions.ndim != 3
            or tuple(positions.shape) != (axes, *ids.shape)):
        raise ValueError("Unexpected position layout")
    rest = {k: v for k, v in kw.items() if k != "position_ids"}
    return ("position_ids", _key(positions, torch, axes * limit), _key((args, rest), torch, limit))


def _paired_fields(pairs, names, torch, limit, output_only=False):
    """Snapshot both owners, retaining no output object from the other model."""
    snapshots = []
    for model, _ in pairs:
        fields = {k: vars(model).get(k) for k in names}
        if output_only:
            if any(k not in vars(model) for k in names):
                raise ValueError("Missing output field")
            fields = {k: v for k, v in fields.items() if v is not None}
        snapshots.append(_metadata(fields, model, torch, limit))
    if not output_only and any(snapshots[0][k][2] != snapshots[1][k][2] for k in names):
        raise ValueError("Metadata differs between backbones")
    return snapshots


@contextmanager
def _shared(policy, reference, policy_norm, reference_norm, *, step, state_token, history, capacity, verify_pair=False, owner_metadata=False, enabled=None, position_axes=None, shared_metadata=(), entries=None, output_only=False, prefill=None, score_epoch=None, recording=None, auxiliary_scores=False, groups=None, training_groups=None, frozen_body=False):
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
    score_cache=OrderedDict() if entries is None else entries
    prompt_verified = None
    if prefill is not None:
        stats.update(prefill_hits=0, prefill_checks=0, prefill_rejected=0, decode_skipped=0, decode_hits=0)
    verified = None
    # An offline teacher may attest a packed student group before any
    # member is consumed. Keep this separate from live teacher cache hits.
    probes = {}
    checked_modes = set()
    was_collecting = False
    if recording is not None:
        stats.update(stored=0, consumed=0, evicted=0)
    if verify_pair:
        stats.update(pair_checks=0, pair_rejected=0)

    def entry(core,norm,owner):
        original=core.forward
        modules,params,buffers=owner

        check=unchanged(core,modules,params,buffers,norm, dynamic_fields=shared_metadata)

        checked_epoch = None

        def stamp():
            nonlocal check, checked_epoch
            if score_epoch is not None and checked_epoch != score_epoch():
                # Generation may attach plain output state between windows.
                # Keep the original modules, parameters and buffers pinned.
                # No earlier activation may be reused after a fresh snapshot.
                score_cache.clear()
                check = unchanged(core, modules, params, buffers, norm)
                checked_epoch = score_epoch()
            if not check():
                return None
            _count("prefix_single_pass" if check.single_pass else "prefix_public_views")
            return (_key(step(),torch,0), _key(state_token(core),torch,0),
                    tuple(t._version for t in params+buffers))

        if training_groups is not None and verify_pair and core is reference:
            def validate_group(group, kw, expected):
                if (core.training or torch.is_grad_enabled() or stamp() != expected
                        or vars(core).get("forward") is not run
                        or any(p.requires_grad for p in core.parameters())):
                    return False
                cls, hidden = group
                version = hidden._version
                seen = []
                hook = norm.register_forward_hook(lambda m, x, y: seen.append((x, y)))
                try:
                    result = original(**kw)
                finally:
                    hook.remove()
                if (type(result) is not cls or set(result.keys()) != {"last_hidden_state"}
                        or len(seen) != 1 or len(seen[0][0]) != 1
                        or result.last_hidden_state is not seen[0][1]
                        or stamp() != expected or core.training or hidden._version != version):
                    return False
                teacher = seen[0][0][0]
                return (not teacher.requires_grad and teacher.shape == hidden.shape
                        and teacher.dtype == hidden.dtype and teacher.device == hidden.device
                        and _feature_bytes(teacher.detach(), torch) == _feature_bytes(hidden, torch))
            probes["teacher"] = validate_group

        @wraps(original)
        def run(*args,**kw):
            nonlocal verified, prompt_verified, was_collecting
            window = prefill._window.get() if prefill is not None else None
            cache = score_cache
            if window is not None:
                seen_owners, cache = window
                # A separate rollout may supply positions explicitly while
                # paired generation delegates them to the model. Never
                # equate these conventions or retain entries across them.
                if prefill.implicit_positions_only and (len(args) > 1 or kw.get("position_ids") is not None):
                    cache.clear()
                    stats["position_skips"] = stats.get("position_skips", 0) + 1
                    return original(*args, **kw)
                repeated = id(core) in seen_owners
                if repeated and not prefill.shared_decode:
                    stats["decode_skipped"] += 1
                    return original(*args, **kw)
                seen_owners.add(id(core))
                if (torch.is_grad_enabled() or stats["prefill_rejected"]
                        or kw.get("use_cache") is not False):
                    cache.clear()
                    stats["bypass"] += 1
                    return original(*args, **kw)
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
            collecting = False
            pending = None
            if recording is not None:
                collecting = recording()
                if collecting is True and not was_collecting:
                    cache.clear()
                    verified = None
                was_collecting = collecting is True
                grad_mode = torch.is_grad_enabled()
                cache_off = kw.get("use_cache") is False
                if kw.get("use_cache") is None:
                    config = getattr(core, "config", None)
                    text_config = getattr(config, "get_text_config", lambda: None)()
                    cache_off = (getattr(config, "use_cache", None) is False and
                                 getattr(text_config, "use_cache", None) is False)
                if collecting is True and grad_mode and groups is None and not auxiliary_scores:
                    call = _detached_reference.get()
                    if call is not None and getattr(call[0], "model", None) is core:
                        pending = call[1]
                if (type(collecting) is not bool or (collecting and grad_mode and pending is None)
                        or (not collecting and not grad_mode and not auxiliary_scores)
                        or not collecting and not core.training
                        or not cache_off):
                    verified = None
                    return bypass()
            if window is None and enabled is not None and enabled() is not True:
                return bypass()
            ids=kw.get("input_ids",args[0] if args else None)
            if (ids is None or ids.ndim!=2 or kw.get("use_cache") or kw.get("past_key_values") is not None
                    or kw.get("output_attentions") or kw.get("output_hidden_states")
                    or kw.get("return_dict") is False or kw.get("inputs_embeds") is not None
                    or kw.get("pixel_values") is not None):
                return bypass()
            try:
                before=stamp()
                if before is None:
                    raise ValueError("Prefix state changed")
                if shared_metadata:
                    snapshots = _paired_fields(pairs, shared_metadata, torch, ids.numel(), output_only)
                    local = snapshots[0 if core is policy else 1]
                    if output_only:
                        # Independent verification covers values, not object lifetimes.
                        # Entries still require exact identities and versions within a step.
                        signature = tuple(tuple((k, v[2]) for k, v in fields.items())
                                          for fields in snapshots)
                    before += (tuple(tuple((k, id(t), version, data)
                                           for k, (t, version, data) in snapshot.items())
                                     for snapshot in snapshots),)
                key = before, _input_key(args, kw, ids, torch, position_axes)
                valid=not collecting and before is not None and key in cache
                if valid:
                    hidden,version,cls,origin,metadata=cache[key]
                    valid=hidden._version==version and not hidden.requires_grad
                    if shared_metadata:
                        metadata = snapshots[0 if core is policy else 1]
                    elif metadata:
                        valid = valid and origin is core and _valid_metadata(metadata, core, torch, ids.numel())
            except (ValueError,AttributeError,TypeError,RuntimeError):
                return bypass()
            group = None
            if training_groups is not None and core is policy:
                if not core.training or (not frozen_body and not torch.is_grad_enabled()):
                    return bypass()
                if kw.get("use_cache") is not False:
                    config = getattr(core, "config", None)
                    text_config = getattr(config, "get_text_config", lambda: None)()
                    if (kw.get("use_cache") is not None or getattr(config,"use_cache",None) is not False
                            or getattr(text_config,"use_cache",None) is not False):
                        return bypass()
                with torch.no_grad():
                    group = training_groups._get(core, original, norm, args, kw, stamp, before, torch,
                                                 frozen_body=frozen_body,
                                                 offline_pair=verify_pair and reference is not policy)
                if group is not None:
                    _count("training_features")
                    if reference is policy:
                        cls, hidden = group
                        stats["hits"] += 1
                        return cls(last_hidden_state=norm(hidden))
                    if verify_pair and verified != before[1:]:
                        # Check the original teacher in addition to the
                        # independent single-student check in ReferenceGroups.
                        # Neither verification is a feature hit. A disagreement
                        # invalidates the group before the live student norm.
                        stats["pair_checks"] += 1
                        stats["group_probes"] = stats.get("group_probes", 0) + 1
                        with torch.no_grad():
                            accepted = probes["teacher"](group, kw, before)
                        if not accepted or stamp() != before:
                            training_groups._active = None
                            stats["pair_rejected"] += 1
                            verified = None
                            return bypass()
                        verified = before[1:]
                elif reference is policy:
                    return bypass()
                else:
                    # A rejected group or short final batch still permits the
                    # ordinary student forward. Only its actual pre-norm output
                    # may enter the separately verified teacher cache.
                    _count("ungrouped_student")
                valid = False
            # Cross-owner reuse requires an independent forward under the same
            # state. The input is part of the cache key, not the attestation.
            candidate = None
            if window is not None or verify_pair:
                credential = prompt_verified if window is not None else verified
                token = before[1:-1] + (signature,) if output_only else before[1:]
                if recording is not None and credential != token:
                    checked_modes.clear()
                if valid and (credential != token or
                              (recording is not None and grad_mode not in checked_modes)):
                    if recording is not None or origin is not core:
                        candidate = (hidden, version, cls)
                    valid = False
            if valid:
                if window is not None:
                    stats["decode_hits" if repeated else "prefill_hits"] += 1
                stats["hits"]+=1
                if recording is not None:
                    del cache[key]
                    stats["consumed"] += 1
                    _count("reference_features")
                else:
                    cache.move_to_end(key)
                _count("rollout_history" if history else "shared_prefix")
                if metadata:
                    _count("prefix_metadata_hit")
                return cls(last_hidden_state=norm(hidden), **{k: v[0] for k,v in metadata.items()})
            if cache and next(iter(cache))[0]!=before:
                cache.clear()
            cache.pop(key,None)
            stats["misses"]+=1
            if recording is not None and not collecting and candidate is None:
                return original(*args, **kw)
            grouped = group
            if collecting and groups is not None:
                grouped = groups._get(core, original, norm, args, kw, stamp, before, torch)
            seen=[]
            hook=norm.register_forward_hook(lambda m,x,y:seen.append((x,y)))
            try:
                if grouped is None:
                    result=original(*args,**kw)
                else:
                    result=grouped[0](last_hidden_state=norm(grouped[1]))
            finally:
                hook.remove()
            try:
                if output_only:
                    if (set(result.keys()) != {"last_hidden_state", *local}
                            or any(vars(model).get(k, False) is not fields.get(k, (None,))[0]
                                   for fields, (model, _) in zip(snapshots, pairs)
                                   for k in shared_metadata)):
                        cache.clear()
                        verified = None
                        stats["pair_rejected"] += 1
                        return result
                if (len(seen)==1 and len(seen[0][0])==1 and not seen[0][0][0].requires_grad
                        and (owner_metadata or output_only or set(result.keys()) == {"last_hidden_state", *shared_metadata})
                        and result.last_hidden_state is seen[0][1]
                        and stamp() == (before[:-1] if shared_metadata else before)):
                    if shared_metadata:
                        if (not all(_valid_metadata(snapshot, model, torch, ids.numel())
                                    for snapshot, (model, _) in zip(snapshots, pairs))
                                or any(result[name] is not vars(core)[name] for name in local)):
                            cache.clear()
                            verified = None
                            stats["pair_rejected"] += 1
                            return result
                    metadata = _metadata(result, core, torch, ids.numel()) if owner_metadata else {}
                    hidden=seen[0][0][0].detach()
                    # Some backends expose no_grad as inference mode. Check
                    # the actual tensor and require a live version counter.
                    if recording is not None and getattr(torch, "is_inference", lambda _: False)(hidden):
                        cache.clear()
                        return result
                    if (window is not None and prefill.shared_decode
                            and getattr(torch, "is_inference", lambda _: False)(hidden)):
                        # Keep a private versioned copy for inference-only callers.
                        with torch.inference_mode(False):
                            hidden = hidden.clone()
                    if candidate is not None:
                        previous, old_version, old_cls = candidate
                        stats["prefill_checks" if window is not None else "pair_checks"] += 1
                        if (type(result) is not old_cls or previous._version != old_version
                                or hidden.dtype != previous.dtype or hidden.shape != previous.shape
                                or hidden.device != previous.device
                                or _feature_bytes(hidden, torch) != _feature_bytes(previous, torch)):
                            stats["prefill_rejected" if window is not None else "pair_rejected"] += 1
                            cache.clear()
                            return result
                        if window is not None:
                            prompt_verified = token
                        else:
                            verified = token
                            if recording is not None:
                                checked_modes.add(grad_mode)
                    if recording is not None:
                        if not collecting:
                            return result
                        if pending is not None:
                            version = hidden._version
                            cls = type(result)
                            def publish():
                                if version != hidden._version or before != stamp():
                                    cache.clear()
                                    return
                                if len(cache) >= capacity:
                                    cache.popitem(last=False)
                                    stats["evicted"] += 1
                                cache[key] = (hidden, version, cls, core, metadata)
                                stats["stored"] += 1
                            pending.append(publish)
                            return result
                        stats["stored"] += 1
                        if len(cache) >= capacity:
                            stats["evicted"] += 1
                    if len(cache)>=capacity:
                        cache.popitem(last=False)
                    cache[key]=(hidden,hidden._version,type(result),core,metadata)
            except (ValueError,AttributeError,TypeError,RuntimeError):
                cache.clear()
            return result
        if frozen_body:
            import inspect
            first = next(iter(inspect.signature(original).parameters), None)
            @wraps(original)
            def frozen(*args, **kw):
                if (any(p.requires_grad for p in core.parameters())
                        or any(isinstance(x, torch.Tensor) and x.requires_grad
                               for x in (*args, *kw.values()))):
                    stats["bypass"] += 1
                    return original(*args, **kw)
                with torch.no_grad():
                    if len(args) == 1 and first == "input_ids" and "input_ids" not in kw:
                        return run(input_ids=args[0], **kw)
                    return run(*args, **kw)
            return frozen
        return run

    installed=[]
    try:
        for (core,norm),owner in zip(pairs,owners):
            fn=entry(core,norm,owner)
            core.forward=fn
            installed.append((core,fn))
        yield stats
    finally:
        score_cache.clear()
        changed=False
        for core,fn in reversed(installed):
            if vars(core).get("forward") is fn:
                delattr(core,"forward")
            else:
                changed=True
        if changed:
            raise RuntimeError("Backbone ownership changed")


@contextmanager
def score_pair_windows(backbone, norm, *, step, state_token):
    """Prepare a single frozen backbone once for repeated old/current scores.

    Pair with rollout_score_mode(prefix=window). The same model must own the
    final norm throughout. Generation always takes the original path. A new
    window starts empty, even for two pairs in one optimizer step. No cached
    activation survives window exit. Live state checks remain per forward.
    """
    cache = OrderedDict()
    active = False
    installed = False
    epoch = 0

    @contextmanager
    def window():
        nonlocal active, epoch
        if active or not installed:
            raise RuntimeError("Expected one active scoring window")
        epoch += 1
        active = True
        try:
            yield
        finally:
            active = False
            cache.clear()

    with _shared(backbone, backbone, norm, norm, step=step, state_token=state_token,
                 history=False, capacity=1, owner_metadata=True, entries=cache,
                 enabled=lambda: active and installed, score_epoch=lambda: epoch) as stats:
        installed = True
        try:
            yield window, stats
        finally:
            installed = False
            cache.clear()


def shared_prefix(policy,reference,policy_norm,reference_norm,*,step,state_token,capacity=1,verify_pair=False,owner_metadata=False, enabled=None, position_axes=None, shared_metadata=(), output_only=False, prefill=None, stateful_calls=False):
    """Share frozen deterministic computation within one step, up to the final norm.

    Set stateful_calls=True when an automatic replay of the outer no-grad
    model could repeat or skip a Python cache callback. Enter this context
    before invoking either model. Jittor replay is suspended for this scope
    only, including when an exception is raised. Native Torch is unaffected.

    Both owners must have equivalent mode-independent prefixes. Caller supplies
    tokens for external state including precision, randomness and execution options.
    verify_pair checks the first matching pair of frozen activations byte for
    byte on the host. It does not establish equivalence for arbitrary inputs.
    If enabled() does not return True, clear entries and run the original model.
    position_axes opts into integer [axes, batch, length] position_ids.
    shared_metadata declares read-only integer outputs already owned by each
    backbone. Only use in a side-effect-free scope, outside generation updates.
    Both owners must return their own named fields unchanged on every call.
    Pair verification is mandatory for this mode.
    prefill optionally checks the first no-grad call of each owner in a
    PairedPrefill window. Both must explicitly request use_cache=False.
    Subsequent calls bypass reuse unless shared_decode explicitly enables
    the same full-input checks for deterministic paired decoding.
    output_only permits owner-specific integer values or explicit None (omitted
    from the returned mapping). Only use for fields proven irrelevant to the
    hidden state in a gated scoring scope. Changes in values require rechecking.
    """
    if prefill is not None and (type(prefill) is not PairedPrefill or policy is reference
                                or shared_metadata or owner_metadata or not callable(enabled)):
        raise ValueError("Paired prefill requires separate owners, scoring gate and plain outputs")
    if type(output_only) is not bool or (output_only and (not shared_metadata or not callable(enabled))):
        raise ValueError("Output-only metadata requires named fields and a scoring gate")
    if position_axes is not None and (type(position_axes) is not int or position_axes <= 0):
        raise ValueError("Expected a positive position axis count")
    if (type(shared_metadata) is not tuple
            or any(type(k) is not str or not k.isidentifier() or k.startswith("_")
                   or k == "last_hidden_state" for k in shared_metadata)
            or len(set(shared_metadata)) != len(shared_metadata)
            or (shared_metadata and (not verify_pair or owner_metadata))):
        raise ValueError("Expected distinct read-only fields and verified model pair")
    if type(capacity) is not int or capacity<=0:
        raise ValueError("capacity must be a positive number of entries")
    if enabled is not None and not callable(enabled):
        raise TypeError("enabled must be a predicate")
    if type(owner_metadata) is not bool or (owner_metadata and policy is not reference):
        raise ValueError("Read-only metadata requires a single backbone")
    if type(verify_pair) is not bool or (verify_pair and policy is reference):
        raise ValueError("Pair verification requires distinct owners and a boolean flag")
    if type(stateful_calls) is not bool:
        raise TypeError("stateful_calls must be a boolean")
    scope = _shared(policy,reference,policy_norm,reference_norm,step=step,
                   state_token=state_token,history=False,capacity=capacity,verify_pair=verify_pair,
                   owner_metadata=owner_metadata, enabled=enabled,
                   position_axes=position_axes, shared_metadata=shared_metadata, output_only=output_only, prefill=prefill)
    if not stateful_calls:
        return scope

    @contextmanager
    def managed():
        with _stateful_forward_scope(), scope as stats:
            yield stats
    return managed()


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


def reference_features(backbone, final_norm, *, recording, state_token,
                       capacity, deterministic=False, auxiliary_scores=False, groups=None):
    """Reuse a reference batch once when training a live final normalization.

    Only for a single owner with a pure, mode-independent text prefix, no
    untracked mutation, randomness, or parameter sharing with the live head.
    recording() must be True only during no-grad reference scoring or the
    single-backbone unpaired scoring view that detaches its logits. The
    latter excludes grouped recording and auxiliary scores. The pre-norm
    hidden state must have no gradient in both cases.
    Training uses the exact input, layout and prefix version. The first match
    is recomputed and checked byte for byte before allowing later matches.
    state_token(core) covers external precision, configuration and adapters.
    auxiliary_scores permits no-grad scoring during training. The first
    matching batch is checked independently in each gradient mode. Omitted
    use_cache requires both model and text configuration to disable caching.
    Limit capacity in batches according to the available activation memory.
    Within the scope, automatic Jittor graph replay is suspended to preserve
    the one-use cache and its callbacks. The previous setting is restored on exit.
    """
    if (type(auxiliary_scores) is not bool or deterministic is not True or not callable(recording) or not callable(state_token)
            or type(capacity) is not int or capacity < 1):
        raise ValueError("Declare a deterministic prefix, phase reader and positive capacity")
    if not any(p is final_norm.weight for p in backbone.parameters()):
        raise ValueError("Expected an owned final normalization weight")
    @contextmanager
    def managed():
        # Both recording and consumption mutate a Python cache. An automatic
        # replay can run the same callback twice or bypass a live invalidation.
        with _stateful_forward_scope(), _shared(
                backbone, backbone, final_norm, final_norm, step=lambda: 0,
                state_token=state_token, capacity=capacity, verify_pair=True,
                history=False, recording=recording, auxiliary_scores=auxiliary_scores,
                groups=groups) as stats:
            yield stats

    return managed()


def _stateful_forward_scope():
    # Recording is stateful. A replay can skip the Python callback or
    # repeat it while specializing a shape. Keep the scope local.
    from contextlib import nullcontext
    import sys
    context = nullcontext()
    jt = sys.modules.get("jittor")
    publication = sys.modules.get("jittor.compat.torch.publication")
    if jt is not None and publication is not None:
        import torch
        if publication.namespace_owner(torch) is jt:
            context = jt.flag_scope(auto_graph_replay=0)
    return context


class ReferenceGroups:
    """Coalesce adjacent independent text prefixes, leaving scoring per batch.

    Use a fresh instance per owner. Inputs must be independent across rows
    and invariant to grouping. A byte check is a guard, not proof of purity.
    """
    def __init__(self, size, *, independent=False, single_update=False):
        if type(single_update) is not bool or (single_update and size != 1):
            raise ValueError("Single-update extraction expects size 1")
        self._single_update = single_update
        if independent is not True or type(size) is not int or size < (1 if single_update else 2):
            raise ValueError("Declare independent batches and a group size >= 2")
        self.size = size
        self.stats = dict(groups=0, checked=0, rejected=0, served=0, split=0, bypass=0)
        self._active = None
        self._verified = []

    @contextmanager
    def window(self, inputs):
        if self._active is not None or not 0 < len(inputs) <= self.size:
            raise ValueError("Expected one bounded nonempty reference group")
        with _stateful_forward_scope():
            self._active = [tuple(inputs), 0, None]
            try:
                yield
            finally:
                self._active = None

    def _get(self, core, original, norm, args, kw, stamp, before, torch, *, frozen_body=False, offline_pair=False):
        if self._active is None or self.stats["rejected"]:
            return None
        batches, index, saved = self._active
        if callable(batches):
            batches = self._active[0] = batches()
        self._active[1] += 1
        original_kw = kw
        # A token classifier can relay Trainer's scalar loss denominator even
        # when the frozen backbone declares that it consumes no loss kwargs.
        # Keep it on the original single-batch probe and all fallback calls.
        count = kw.get("num_items_in_batch")
        if (frozen_body and getattr(core, "accepts_loss_kwargs", None) is False
                and (type(count) is int or (isinstance(count, torch.Tensor) and count.ndim == 0
                     and count.dtype in (torch.int32, torch.int64) and not count.requires_grad))):
            kw = dict(kw)
            del kw["num_items_in_batch"]
        ids, mask = kw.get("input_ids"), kw.get("attention_mask")
        if (args or index >= len(batches) or torch.is_grad_enabled()
                or (len(batches) == 1 and not (self._single_update and offline_pair))
                or kw.get("use_cache") is True or ids is None or mask is None
                or any(v is not None for k,v in kw.items()
                       if k not in ("input_ids", "attention_mask", "use_cache")
                       and not (k == "return_dict" and v is True))):
            self.stats["bypass"] += 1
            return None
        unit = ids.shape[0]
        if (not unit or not ids.numel() or tuple(mask.shape) != tuple(ids.shape)
                or not ids.is_contiguous() or not mask.is_contiguous()):
            return None
        key = _key(kw, torch, ids.numel())
        if index == 0:
            planned = []
            separate = False
            for pair in batches:
                if any(t.shape != ref.shape or t.device != ref.device or t.dtype != ref.dtype
                       or t.requires_grad or not t.is_contiguous()
                       for t,ref in zip(pair,(ids,mask),strict=True)):
                    return None
                # A padded singleton may take a different masking branch
                # once batched. Check *all* prospective rows, even after a
                # previous unpadded group of the same shape was verified.
                if not self._single_update and unit == 1 and not bool((pair[1].detach().cpu().numpy() == 1).all()):
                    if not separate:
                        self.stats["singleton_padding"] = self.stats.get("singleton_padding", 0) + 1
                    if not offline_pair:
                        return None
                    separate = True
                planned.append(_key(dict(kw, input_ids=pair[0], attention_mask=pair[1]), torch, ids.numel()))
            if planned[0] != key:
                return None
            from jittor_transformers_cuda import projection_microbatches
            def capture(inputs):
                seen = []
                handle = norm.register_forward_hook(lambda m,x,y: seen.append((x,y)))
                try:
                    result = original(**inputs)
                finally:
                    handle.remove()
                if (len(seen)!=1 or len(seen[0][0])!=1 or set(result.keys())!={"last_hidden_state"}
                        or result.last_hidden_state is not seen[0][1] or seen[0][0][0].requires_grad):
                    return None
                return type(result), seen[0][0][0].detach()
            if self._single_update:
                # Keep the original batch, mask and projection signatures.
                # Snapshot before the independent verification can reuse storage.
                packed = capture(original_kw)
                if packed is not None:
                    packed = packed[0], packed[1].clone()
                    self.stats["single_updates"] = self.stats.get("single_updates", 0) + 1
            elif separate:
                # A batch of padded rows can change the model's attention
                # formula. Preserve every original singleton call, including
                # its mask. Only stack already computed frozen features.
                parts = []
                for tokens, padding in batches:
                    part = capture(dict(kw, input_ids=tokens, attention_mask=padding))
                    if (part is None or tuple(part[1].shape[:2]) != tuple(tokens.shape)
                            or (parts and (part[0] is not parts[0][0]
                                or part[1].shape != parts[0][1].shape
                                or part[1].dtype != parts[0][1].dtype
                                or part[1].device != parts[0][1].device))):
                        self.stats["rejected"] += 1
                        return None
                    parts.append((part[0], part[1].clone()))
                packed = parts[0][0], torch.cat([part[1] for part in parts], dim=0)
                self.stats["singleton_forwards"] = self.stats.get("singleton_forwards", 0) + len(parts)
            else:
                joined = dict(kw, input_ids=torch.cat([p[0] for p in batches], dim=0),
                              attention_mask=torch.cat([p[1] for p in batches], dim=0))
                with projection_microbatches(core, unit, independent=True) as counts:
                    packed = capture(joined)
                self.stats["split"] += counts["split"]
            if (packed is None or tuple(packed[1].shape[:2]) != (len(batches)*unit, ids.shape[1])
                    or not packed[1].is_contiguous() or stamp()!=before):
                self.stats["rejected"] += 1
                return None
            cls, hidden = packed
            shape = (id(core), before, tuple(ids.shape), len(batches), ids.dtype, mask.dtype, ids.device)
            # Keep explicit structured outputs in their own verification class.
            # The original flag stays in both the joined and single forward.
            shape += (original_kw is not kw, kw.get("return_dict") is True, separate)
            if shape not in self._verified:
                single = capture(original_kw)
                self.stats["checked"] += 1
                if (single is None or single[0] is not cls or stamp()!=before
                        or single[1].shape != hidden[:unit].shape or single[1].dtype != hidden.dtype
                        or single[1].device != hidden.device
                        or _feature_bytes(single[1], torch)!=_feature_bytes(hidden[:unit], torch)):
                    self.stats["rejected"] += 1
                    return None
                self._verified.append(shape)
                if len(self._verified) > 4:
                    self._verified.pop(0)
            self.stats["groups"] += 1
            saved = self._active[2] = (before, planned, cls, hidden, hidden._version, unit)
        if (saved is None or before != saved[0] or key != saved[1][index]
                or saved[3]._version != saved[4] or saved[5] != unit):
            self.stats["bypass"] += 1
            return None
        self.stats["served"] += 1
        _count("reference_group")
        return saved[2], saved[3][index*unit:(index+1)*unit].clone()


def _training_inputs(trainer, batch, layout):
    if layout == "text":
        return batch["input_ids"], batch["attention_mask"]
    # Reuse the trainer's padding and chosen/rejected ordering. Only the
    # frozen forward consumes these tensors. Labels stay with the trainer.
    padding = trainer.pad_token_id if layout == "cpo" else trainer.padding_value
    joined = trainer.concatenated_inputs(batch, is_encoder_decoder=False,
                                         padding_value=padding, device=trainer.accelerator.device)
    return joined["concatenated_input_ids"], joined["concatenated_attention_mask"]


def _group_extent(step, stop, size, boundaries):
    """Balance a bounded window without crossing a recording boundary."""
    remaining = next((end for end in boundaries if step < end < stop), stop) - step
    if remaining <= 0:
        return 0
    if not boundaries:
        return min(size, remaining)
    groups = (remaining + size - 1) // size
    return (remaining + groups - 1) // groups


@contextmanager
def training_features(trainer, backbone, final_norm, *, size, state_token,
                      deterministic_order=False, independent=False, layout="text", frozen_body=False,
                      teacher=None, teacher_norm=None, boundaries=()):
    """Group only frozen feature extraction in a sequential single-device epoch.

    The loader must be deterministic, independent of training and free of
    side effects. Each step runs the live norm, loss, backward and update.
    The first forward in each group pays for feature extraction. Report
    total elapsed time over complete groups alongside raw step timings.
    A grouped offline teacher is checked against the pre-norm features
    before their first use. Include its independent forward in total costs.
    With a frozen offline teacher, size=1 preserves the input batch and
    avoids lookahead or projection overrides during frozen layer replay.
    Optional strictly increasing absolute update boundaries balance adjacent
    group sizes and keep feature work inside each measurement interval.
    """
    from collections import deque, OrderedDict
    from .training import _override
    args = trainer.args
    if (deterministic_order is not True or independent is not True
            or trainer.accelerator.num_processes != 1 or args.dataloader_num_workers
            or args.gradient_accumulation_steps != 1 or args.gradient_checkpointing
            or getattr(trainer,"is_deepspeed_enabled",False) or getattr(trainer,"is_fsdp_enabled",False)
            or not any(p is final_norm.weight for p in backbone.parameters())):
        raise ValueError("Expected deterministic unsharded frozen training")
    if type(frozen_body) is not bool or (frozen_body and any(p.requires_grad for p in backbone.parameters())):
        raise ValueError("Expected a fully frozen backbone for head-only updates")
    if layout not in ("text", "cpo", "orpo") or (layout != "text" and (
            trainer.is_encoder_decoder or trainer.aux_loss_enabled)):
        raise ValueError("Expected decoder-only text or paired inputs")
    if (teacher is None) != (teacher_norm is None):
        raise ValueError("Supply both the teacher and its final normalization")
    if teacher is not None and (teacher is backbone or layout != "text" or frozen_body
            or teacher.training or any(p.requires_grad for p in teacher.parameters())
            or args.lmbda != 0 or args.seq_kd):
        raise ValueError("Expected a frozen offline teacher with student-owned inputs")
    boundaries = tuple(boundaries)
    if (any(type(x) is not int or x <= 0 for x in boundaries)
            or any(a >= b for a,b in zip(boundaries, boundaries[1:]))):
        raise ValueError("Expected increasing positive update boundaries")
    entries = OrderedDict()
    groups = ReferenceGroups(size, independent=independent,
                             single_update=teacher is not None and size == 1)
    original = trainer.get_batch_samples
    pending = deque()
    owner = None

    @wraps(original)
    def samples(epoch_iterator, num_batches, device):
        nonlocal owner
        if num_batches != 1:
            raise ValueError("Expected one microbatch per update")
        if owner is not epoch_iterator:
            if pending:
                raise RuntimeError("Epoch changed during frozen feature prefetch")
            owner = epoch_iterator
        if not pending:
            groups._active = None
            extent = _group_extent(trainer.state.global_step, trainer.state.max_steps, size, boundaries)
            for _ in range(extent):
                result = original(epoch_iterator, num_batches, device)
                if not result[0]:
                    break
                pending.append(result)
            if not pending:
                return [], None
            batches = tuple(entry[0][0] for entry in pending)
            # Materialize at the first measured forward, not during prefetch.
            def plan():
                return tuple(_training_inputs(trainer, batch, layout) for batch in batches)
            groups._active = [plan, 0, None]
        # The offline teacher may only reuse features within the same update.
        entries.clear()
        return pending.popleft()

    try:
        from contextlib import nullcontext
        scope = _stateful_forward_scope() if teacher is not None else nullcontext()
        with scope, _override(trainer, "get_batch_samples", samples), _shared(
                backbone, backbone if teacher is None else teacher, final_norm,
                final_norm if teacher is None else teacher_norm, step=lambda:0,
                verify_pair=teacher is not None, entries=entries,
                state_token=state_token, history=False, capacity=1, training_groups=groups,
                frozen_body=frozen_body) as stats:
            yield dict(prefix=stats, batching=groups.stats)
    finally:
        groups._active = None
        pending.clear()

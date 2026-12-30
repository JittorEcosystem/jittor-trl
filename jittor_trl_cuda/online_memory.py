"""Bound temporary storage for source-pinned TRL online scoring."""
from contextlib import contextmanager
from jittor_trl_cuda._scope import CallScope
from inspect import signature, Parameter
from functools import wraps
from hashlib import sha256
from pathlib import Path
from types import FunctionType

from .training import _override


def _verify(owner, module, expected, name, digest):
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    method = getattr(owner, name)
    file = Path(module.__file__).resolve()
    if (type(owner) is not expected or name in vars(owner) or namespace_owner(torch) is not jt
            or owner.accelerator.device.type != "cuda" or method.__self__ is not owner
            or method.__func__ is not vars(expected)[name]
            or method.__func__.__globals__ is not vars(module)
            or Path(method.__code__.co_filename).resolve() != file
            or sha256(file.read_bytes()).hexdigest() != digest):
        raise ValueError("Unexpected online trainer or method")
    return method


def _ppo_policy_scores(policy, torch, counts):
    """Disable unused KV outputs only on the pinned PPO full-sequence call."""
    original = policy.forward
    parameter = signature(original).parameters.get("use_cache")
    if parameter is None or parameter.kind not in (Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD):
        raise ValueError("Policy must expose use_cache")
    fields = {"input_ids", "attention_mask", "position_ids", "return_dict", "output_hidden_states"}

    @wraps(original)
    def forward(*args, **kw):
        if (not args and kw.keys() == fields and kw["return_dict"] is True
                and kw["output_hidden_states"] is True and torch.is_grad_enabled()
                and getattr(policy.config, "use_cache", None) is False):
            counts["disabled"] += 1
            kw["use_cache"] = False
        else:
            counts["unchanged"] += 1
        return original(*args, **kw)
    return forward


@contextmanager
def _score_decoders(model, reference, counts):
    """Suppress implicit decoder caching only inside independent full scores."""
    from contextlib import ExitStack
    active = CallScope("ppo_score", default=False)
    fields = {"input_ids", "attention_mask", "position_ids", "return_dict", "output_hidden_states"}
    policies = (model.policy, reference)
    decoders = tuple(net.get_decoder() for net in policies)
    if (decoders[0] is decoders[1] or any(d is n for d in decoders for n in (*policies, model))
            or model.critic_backbone.get_decoder() is not decoders[1]
            or any(getattr(net.config, "use_cache", None) is not False for net in policies)):
        raise ValueError("Expected independent policy and shared reference/value decoders")

    def enter(owner):
        original = owner.forward
        @wraps(original)
        def forward(*args, **kw):
            score = (not args and kw.keys() == fields and kw["return_dict"] is True
                     and kw["output_hidden_states"] is True
                     and all(getattr(net.config, "use_cache", None) is False for net in policies))
            token = active.set(score)
            try:
                return original(*args, **kw)
            finally:
                active.reset(token)
        return forward

    def inner(decoder):
        original = decoder.forward
        params = signature(original).parameters
        if any(k not in params or params[k].kind not in (Parameter.KEYWORD_ONLY,
                Parameter.POSITIONAL_OR_KEYWORD) for k in ("past_key_values", "use_cache")):
            raise ValueError("Expected explicit past_key_values and use_cache")
        @wraps(original)
        def forward(*args, **kw):
            if (active.get() and not args and kw.get("past_key_values") is None
                    and kw.get("use_cache") is None and kw.get("cache_position") is None):
                kw["use_cache"] = False
                counts["disabled"] += 1
            else:
                counts["unchanged"] += 1
            return original(*args, **kw)
        return forward

    with ExitStack() as stack:
        for owner in (model, reference):
            stack.enter_context(_override(owner, "forward", enter(owner)))
        for decoder in decoders:
            stack.enter_context(_override(decoder, "forward", inner(decoder)))
        yield counts


@contextmanager
def ppo_independent_forwards(trainer, *, no_policy_cache=False, no_score_cache=False):
    """Keep original PPO math without retaining automatic inference graphs."""
    import jittor as jt
    from trl.experimental.ppo import ppo_trainer as module
    _verify(trainer, module, module.PPOTrainer, "train",
            "6564892eb4422586ece3a000d83177f5ae39309e950d6258a70386174f269738")
    if type(no_score_cache) is not bool or (no_score_cache and no_policy_cache):
        raise ValueError("Choose at most one explicit cache policy")
    if type(no_policy_cache) is not bool:
        raise ValueError("Expected a boolean policy cache option")
    with jt.flag_scope(auto_graph_replay=0):
        if no_score_cache:
            model = trainer.model
            if (type(model) is not module.PolicyAndValueWrapper or model.policy is not trainer.policy_model
                    or trainer.ref_model is None):
                raise ValueError("Expected unsharded PPO with an independent reference")
            with _score_decoders(model, trainer.ref_model, dict(disabled=0, unchanged=0)) as stats:
                yield stats
            return
        if not no_policy_cache:
            yield
            return
        import torch
        policy = trainer.policy_model
        if type(trainer.model) is not module.PolicyAndValueWrapper or trainer.model.policy is not policy:
            raise ValueError("Expected the original unsharded PPO policy")
        counts = dict(disabled=0, unchanged=0)
        with _override(policy, "forward", _ppo_policy_scores(policy, torch, counts)):
            yield counts


@contextmanager
def independent_reference(trainer, *, scoring_gate=False):
    """Avoid retaining replay buffers for Online DPO reference forwards only."""
    import jittor as jt
    import torch
    from trl.experimental.online_dpo import online_dpo_trainer as module
    from ._cuda import TARGETS
    _verify(trainer, module, module.OnlineDPOTrainer, "training_step", TARGETS[module.__name__])
    original = trainer._forward
    ref = trainer.ref_model
    if ref is None or ref is trainer.model:
        raise ValueError("Expected a separate reference")
    counts = {"no_replay": 0}

    def run(model, *a, **kw):
        if model is ref and trainer.ref_model is ref and not torch.is_grad_enabled():
            counts["no_replay"] += 1
            with jt.flag_scope(auto_graph_replay=0):
                return original(model, *a, **kw)
        return original(model, *a, **kw)

    @wraps(original)
    def forward(model, *a, **kw):
        if not scoring_gate:
            return run(model, *a, **kw)
        # Online DPO generates only on the policy. Do not share generation
        # state with the reference. Restrict the scope to text scoring.
        vision = a[4] if len(a)>4 else kw.get("vision_inputs")
        owner = trainer if vision is None and (model is trainer.model or model is ref) else None
        with _scoring_scope(owner):
            return run(model, *a, **kw)

    with _override(trainer, "_forward", forward):
        yield counts


def _compact_score(score, torch, counts):
    @wraps(score)
    def call(logits, index):
        if (logits.ndim != 3 or logits.device.type != "cuda" or logits.dtype != torch.float32
                or index.shape != logits.shape[:-1] or not logits.numel()):
            counts["fallback"] += 1
            return score(logits, index)
        result = score(logits.clone(), index)
        result.sync()
        counts["compact"] += 1
        return result
    return call


_scoring = CallScope("jittor_trl_completion_scoring", default=None)


def scoring_active(trainer):
    """Whether this trainer is currently evaluating its completion pairs."""
    return trainer is not None and _scoring.get() is trainer


@contextmanager
def _scoring_scope(trainer):
    token = _scoring.set(trainer)
    try:
        yield
    finally:
        _scoring.reset(token)


class _CompletionRows:
    """Translate only the pinned scoring slice. Never expose a fake full tensor."""
    def __init__(self, logits, start):
        self._values = logits
        self.start = start

    @property
    def logits(self):
        return self

    def __getitem__(self, key):
        if key != (slice(None), slice(self.start, -1)):
            raise RuntimeError("Unexpected completion scoring slice")
        return self._values[:, :-1]


def _completion_call(pair, owner, policy, reference, context, counts, torch, data):
    """Use the original XPO/Nash-MD loss inputs, masking and return order."""
    from types import SimpleNamespace
    from . import _count

    def supports(net):
        try:
            param = signature(net.forward).parameters.get("logits_to_keep")
        except (TypeError, ValueError, AttributeError):
            return False
        return param is not None and param.kind in (
            Parameter.KEYWORD_ONLY, Parameter.POSITIONAL_OR_KEYWORD)

    def valid(batch):
        ids, mask = batch["input_ids"], batch["attention_mask"]
        return (ids is not None and mask is not None and ids.ndim == 2
                and ids.dtype == torch.int64 and ids.device.type == "cuda"
                and mask.shape == ids.shape and mask.device == ids.device
                and ids.shape[0] > 0 and context < ids.shape[1])

    if (type(context) is not int or context <= 1 or policy is not owner.model
            or reference is None or reference is policy or owner.ref_model is not reference
            or not all(map(supports, (policy, reference))) or not all(map(valid, data))):
        counts["fallback"] += 1
        return pair(owner, policy, *data, context)

    start = context - 1

    def wrap(net):
        def forward(ids, *, attention_mask):
            keep = ids.shape[1] - start
            result = net(ids, attention_mask=attention_mask, logits_to_keep=keep)
            if (result.logits.ndim != 3 or tuple(result.logits.shape[:2]) != (ids.shape[0], keep)):
                raise RuntimeError("Model did not honor logits_to_keep")
            counts["calls"] += 1
            counts["skipped_rows"] += ids.shape[0] * start
            _count("completion_suffix")
            return _CompletionRows(result.logits, start)
        return forward

    return pair(SimpleNamespace(ref_model=wrap(reference)), wrap(policy), *data, context)


def _last_row_mixture(wrapper, counts):
    """Specialize only Transformers' single-token sampler on a private wrapper."""
    import torch

    class LastRowMixture(wrapper):
        @torch.inference_mode()
        def _next_row(self, *args, **kwargs):
            output = self.model(*args, **kwargs)
            policy = output.logits
            reference = self.ref_model(*args, **kwargs).logits
            # Call both networks normally, including their full output hooks.
            # Only the downstream row-wise mixture has a single-row consumer.
            if (policy.ndim == 3 and policy.shape == reference.shape
                    and policy.shape[1] > 1 and policy.dtype == reference.dtype
                    and policy.device == reference.device
                    and type(self.mixture_coef) in (int, float)):
                counts["mixture_rows_saved"] += policy.shape[0] * (policy.shape[1] - 1)
                policy = policy[:, -1:, :]
                reference = reference[:, -1:, :]
                counts["mixture_last"] += 1
            else:
                counts["mixture_full"] += 1
            output.logits = torch.nn.functional.log_softmax(
                self.mixture_coef * reference + (1 - self.mixture_coef) * policy, dim=-1)
            return output

        def _sample(self, *args, **kwargs):
            with _override(self, "forward", self._next_row):
                return super()._sample(*args, **kwargs)

    return LastRowMixture


def _last_row_generation(generate, module, counts):
    from transformers import __version__, GenerationMixin
    wrapper = module.GeometricMixtureWrapper
    if (__version__ != "5.9.0" or wrapper.__module__ != module.__name__
            or wrapper._sample is not GenerationMixin._sample):
        raise ValueError("Expected the standard TRL mixture and Transformers 5.9.0 sampler")
    counts.update(mixture_last=0, mixture_full=0, mixture_rows_saved=0)
    fn = generate.__func__
    env = dict(fn.__globals__, GeometricMixtureWrapper=_last_row_mixture(wrapper, counts))
    private = FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__)
    private.__kwdefaults__ = fn.__kwdefaults__
    return private.__get__(generate.__self__)


def _paired_generation(generate, prefill, jt, counts):
    """Keep dynamic prefix cache hits and misses out of automatic graph replay."""
    counts["paired_generation"] = 0

    @wraps(generate)
    def pair_generate(*args, **kwargs):
        # Each generation starts with an empty window. Replay cannot assume
        # that subsequent calls see the same cache entries or module hooks.
        with prefill.generation(), jt.flag_scope(auto_graph_replay=0):
            counts["paired_generation"] += 1
            return generate(*args, **kwargs)

    return pair_generate


@contextmanager
def compact_completion_scores(trainer, *, causal_suffix=False, prefill=None, mixture_last=False):
    """Materialize XPO or Nash-MD scores before the next forward.

    Opt in only when both causal models honor integer logits_to_keep exactly,
    with no hooks or other consumers requiring full prompt logits. The pinned
    scoring method sees the same completion slice. An explicit paired prefill
    window also suspends automatic graph replay during generation.
    mixture_last requires Nash-MD with the unmodified single-token sampler.
    It reduces only the internal mixture after both full model forwards.
    """
    if type(mixture_last) is not bool or (mixture_last and (
            prefill is None or type(trainer).__module__ != "trl.experimental.nash_md.nash_md_trainer")):
        raise ValueError("Last-row mixtures require Nash-MD with paired generation")
    if type(causal_suffix) is not bool:
        raise ValueError("Expected a boolean causal_suffix")
    import torch
    import jittor as jt
    from ._cuda import TARGETS
    if type(trainer).__module__ == "trl.experimental.xpo.xpo_trainer":
        from trl.experimental.xpo import xpo_trainer as module
        cls = module.XPOTrainer
    else:
        from trl.experimental.nash_md import nash_md_trainer as module
        cls = module.NashMDTrainer
    original = _verify(trainer, module, cls, "_compute_logprobs", TARGETS[module.__name__])
    fn = original.__func__
    score = module.selective_log_softmax
    if not (getattr(score, "_jittor_trl_vector", False) or getattr(score, "_jittor_trl_cuda", False)):
        raise ValueError("Expected registered online scoring")
    counts = dict(compact=0, fallback=0)
    if causal_suffix:
        policy, reference = trainer.model, trainer.ref_model
        binding = signature(original)
        counts["suffix"] = dict(calls=0, skipped_rows=0, fallback=0)

    @wraps(original)
    def run(*a, **kw):
        if module.selective_log_softmax is not score:
            raise RuntimeError("Online scoring changed during scope")
        scope = dict(fn.__globals__, selective_log_softmax=_compact_score(score, torch, counts))
        pair = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
        pair.__kwdefaults__ = fn.__kwdefaults__
        with jt.flag_scope(auto_graph_replay=0), _scoring_scope(trainer):
            if causal_suffix:
                bound = binding.bind(*a, **kw)
                model, *data, context = bound.args
                if model is not policy:
                    counts["suffix"]["fallback"] += 1
                else:
                    return _completion_call(pair, trainer, model, reference, context,
                                            counts["suffix"], torch, data)
            return pair(trainer, *a, **kw)

    with _override(trainer, "_compute_logprobs", run):
        if prefill is None:
            yield counts
            return
        from .prefix import PairedPrefill
        if type(prefill) is not PairedPrefill or trainer.ref_model is None:
            raise ValueError("Expected a paired prefill scope and separate reference")
        generate = _verify(trainer, module, cls, "_generate_completions", TARGETS[module.__name__])

        if mixture_last:
            generate = _last_row_generation(generate, module, counts)
        pair_generate = _paired_generation(generate, prefill, jt, counts)
        with _override(trainer, "_generate_completions", pair_generate):
            yield counts



_tail_scope = CallScope("online_tail_scope", default=None)


def _tail_request(owner, model, length, completion, vision):
    scope = _tail_scope.get()
    if scope is None or scope[0] is not owner:
        return None
    _, policy, reference, counts = scope
    if ((model is policy and owner.model is policy) or
            (model is reference and owner.ref_model is reference)):
        if vision is None and length > 1 and completion > 0:
            try:
                param = signature(model.forward).parameters.get("logits_to_keep")
            except (TypeError, ValueError, AttributeError):
                param = None
            if param and param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY):
                return completion + 1, counts
    counts["fallback"] += 1
    return None


@contextmanager
def online_suffix(trainer, *, causal_suffix=False):
    """Only for text models whose integer logits_to_keep selects the exact causal tail."""
    from trl.experimental.online_dpo import online_dpo_trainer as module
    from ._cuda import TARGETS
    _verify(trainer, module, module.OnlineDPOTrainer, "training_step", TARGETS[module.__name__])
    if (causal_suffix is not True or _tail_scope.get() is not None or
            trainer.ref_model is None or trainer.model is trainer.ref_model or
            not getattr(type(trainer)._forward, "_jittor_trl_cuda", False)):
        raise ValueError("Expected isolated Online DPO scoring and separate causal models")
    counts = dict(calls=0, skipped_rows=0, fallback=0)
    token = _tail_scope.set((trainer, trainer.model, trainer.ref_model, counts))
    try:
        yield counts
    finally:
        _tail_scope.reset(token)


def independent_rollout(generate):
    '''Wrap a synchronous Jittor CUDA rollout with varying prompts.

    The caller owns the callable. Only the generation call skips automatic
    graph capture and replay. No trainer or model methods are reassigned.
    Run in one thread with exclusive use of Jittor runtime flags.
    '''
    if not callable(generate):
        raise TypeError("Expected a synchronous generation callable")
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    if namespace_owner(torch) is not jt or not jt.flags.use_cuda:
        raise RuntimeError("Expected Jittor torch on CUDA")
    counts = dict(calls=0, disabled=0)

    @wraps(generate)
    def rollout(*args, **kwargs):
        previous = jt.flags.auto_graph_replay
        if previous:
            with jt.flag_scope(auto_graph_replay=0):
                result = generate(*args, **kwargs)
            counts["disabled"] += 1
        else:
            result = generate(*args, **kwargs)
        counts["calls"] += 1
        return result

    return rollout, counts

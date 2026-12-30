"""Response-only input gradients for the frozen PPO vocabulary projection."""
from functools import wraps
from contextlib import contextmanager
from types import FunctionType, SimpleNamespace
from .training import _override


def _response(x, weight, values, torch):
    class Rows(torch.autograd.Function):
        @staticmethod
        def forward(ctx, examples, matrix, scores):
            ctx.save_for_backward(matrix)
            return scores.clone()

        @staticmethod
        def backward(ctx, gradient):
            matrix, = ctx.saved_tensors
            b, length, vocab = gradient.shape
            result = torch.mm(gradient.reshape(-1, vocab), matrix)
            return result.reshape(b, length, -1), None, None

    return Rows.apply(x, weight, values.detach())


class _PolicyRows:
    """Single consumer inside the source-pinned training loop only."""
    def __init__(self, x, weight, scores, torch, counts):
        self.parts = (x, weight, scores, torch)
        self.counts = counts

    def __getitem__(self, key):
        if self.parts is None:
            raise RuntimeError("PPO response already consumed")
        x, weight, scores, torch = self.parts
        if (not isinstance(key, tuple) or len(key) != 2 or key[0] != slice(None)
                or not isinstance(key[1], slice) or type(key[1].start) is not int
                or key[1].stop != -1 or key[1].step is not None
                or not 0 <= key[1].start < x.shape[1]-1):
            raise RuntimeError("Unexpected PPO response slice")
        self.parts = None
        self.counts["rows"] += x.shape[0] * (x.shape[1]-1-key[1].start)
        self.counts["total"] += x.shape[0] * x.shape[1]
        return _response(x[key], weight, scores[key], torch)


def _eligible(head, torch):
    from ._state import _BACKWARD, _FORWARD
    return (type(head) is torch.nn.Linear and "forward" not in vars(head)
            and head.bias is None and not head.weight.requires_grad
            and head.weight.ndim == 2 and head.weight.dtype == torch.float32
            and head.weight.device.type == "cuda" and head.weight.is_contiguous()
            and not any(getattr(head, name, None) for name in _BACKWARD + _FORWARD))


def _intercept(original, trainer, torch, counts):
    @wraps(original)
    def call(model, *args, **kw):
        if model is not trainer.model or not torch.is_grad_enabled():
            return original(model, *args, **kw)
        policy = trainer.policy_model
        head = policy.get_output_embeddings()
        if (model.policy is not policy or not _eligible(head, torch)
                or torch.is_autocast_enabled()):
            counts["fallback"] += 1
            return original(model, *args, **kw)
        captured = []
        project, weight = head.forward, head.weight

        @wraps(project)
        def observe(*a, **k):
            y = project(*a, **k)
            x = a[0] if len(a) == 1 and not k else None
            captured.append((x, y, getattr(x, "_version", None),
                             getattr(y, "_version", None), weight._version))
            return y

        with _override(head, "forward", observe):
            result = original(model, *args, **kw)
        if len(captured) == 1 and type(result) is tuple and len(result) == 2:
            x, y, vx, vy, vw = captured[0]
            if (getattr(result[0], "logits", None) is y and x is not None
                    and x.ndim == y.ndim == 3 and x.requires_grad and y.requires_grad
                    and tuple(y.shape) == (*x.shape[:2], weight.shape[0])
                    and x.dtype == y.dtype == weight.dtype and x.device == y.device == weight.device
                    and head.weight is weight and _eligible(head, torch)
                    and (vx, vy, vw) == (x._version, y._version, weight._version)):
                counts["calls"] += 1
                return SimpleNamespace(logits=_PolicyRows(x, weight, y, torch, counts)), result[1]
        counts["fallback"] += 1
        return result
    return call


@contextmanager
def ppo_response_backward(trainer, *, frozen_output=False):
    """First-order, unsharded PPO with no grad observers or extra logit consumers.

    Observe full scores normally. Only the original trainer's response slice
    is specialized. The weight must remain frozen and immutable throughout.
    """
    from trl.experimental.ppo import ppo_trainer as module
    import torch
    from .online_memory import _verify
    train = _verify(trainer, module, module.PPOTrainer, "train",
                    "6564892eb4422586ece3a000d83177f5ae39309e950d6258a70386174f269738")
    from trl.trainer import utils
    from ._cuda import _fp32_logp, _eligible as eligible_score
    from hashlib import sha256
    from pathlib import Path
    original = module.forward
    score = module.selective_log_softmax
    source = Path(utils.__file__).resolve()
    if (score is not utils.selective_log_softmax or type(score) is not FunctionType
            or score.__globals__ is not vars(utils) or Path(score.__code__.co_filename).resolve() != source
            or sha256(source.read_bytes()).hexdigest() !=
                "e1a6acd42c169f731056bb02b14f0096008c6def977822f325c1a7bf1f645d1f"):
        raise ValueError("Expected pinned TRL scoring function")
    if (frozen_output is not True or type(trainer.model) is not module.PolicyAndValueWrapper
            or trainer.model.policy is not trainer.policy_model
            or type(original) is not FunctionType or original.__globals__ is not vars(module)
            or original.__code__.co_filename != train.__func__.__code__.co_filename):
        raise ValueError("Expected original PPO training and explicit frozen projection")
    counts = dict(rows=0, total=0, calls=0, fallback=0)

    counts["scored"] = 0

    @wraps(score)
    def selected(logits, index):
        # Only an outstanding compact projection may consume this reduction.
        if (counts["calls"] == counts["scored"] + 1 and torch.is_grad_enabled()
                and logits.requires_grad and logits.dtype == torch.float32
                and eligible_score(logits, index, torch)):
            counts["scored"] += 1
            return _fp32_logp(logits, index, torch)
        return score(logits, index)

    @wraps(train)
    def run():
        if module.forward is not original or module.selective_log_softmax is not score:
            raise RuntimeError("PPO scoring function changed")
        fn = train.__func__
        scope = dict(fn.__globals__, selective_log_softmax=selected, forward=_intercept(original, trainer, torch, counts))
        return FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)(trainer)

    with _override(trainer, "train", run):
        yield counts

class _IndependentSlice:
    """One consumer of the pinned trainer's in-place temperature scaling."""

    def __init__(self, scores, counts):
        self.scores = scores
        self.counts = counts

    def __getitem__(self, key):
        scores = self.scores
        if (scores is None or not isinstance(key, tuple) or len(key) != 2
                or key[0] != slice(None) or not isinstance(key[1], slice)
                or type(key[1].start) is not int or key[1].stop != -1
                or key[1].step is not None or scores.ndim != 3
                or not 0 <= key[1].start < scores.shape[1] - 1):
            raise RuntimeError("Unexpected or repeated PPO response slice")
        self.scores = None
        self.counts["slices"] += 1
        return scores[key].clone()


@contextmanager
def independent_response_slices(trainer, *, paired_norms=None, deterministic=False):
    """Isolate the PPO slice before in-place scaling, preserving autograd.

    For the original unsharded TRL 0.29.1 training loop only. Do not combine
    with response-only backward or forward hooks on the wrapper. Unlike
    projection-specific backward, this also supports transformed logits.

    Supply paired_norms=(policy_norm, critic_norm) only for two deterministic
    text backbones with identical, immutable computation before these norms.
    The caller guarantees no side effects, no stochasticity, no differences
    between train and eval, and fixed precision/topology throughout.
    The first pair must agree before sharing on later microbatches.
    """
    from trl.experimental.ppo import ppo_trainer as module
    import torch
    from .online_memory import _verify
    from ._state import _BACKWARD, _FORWARD

    _verify(trainer, module, module.PPOTrainer, "train",
            "6564892eb4422586ece3a000d83177f5ae39309e950d6258a70386174f269738")
    model = trainer.model
    if (type(model) is not module.PolicyAndValueWrapper or "forward" in vars(model)
            or model.policy is not trainer.policy_model
            or any(getattr(model, name, None) for name in _BACKWARD + _FORWARD)):
        raise ValueError("Expected unmodified PPO wrapper with a single logit consumer")
    counts = {"slices": 0}
    original = model.forward
    if paired_norms is not None:
        if deterministic is not True:
            raise ValueError("Paired scoring requires deterministic identical prefixes")
        original = _paired_policy_value(model, original, paired_norms, torch, counts)

    @wraps(original)
    def isolated(*args, **kw):
        result = original(*args, **kw)
        if not torch.is_grad_enabled():
            return result
        output, value = result
        return SimpleNamespace(logits=_IndependentSlice(output.logits, counts)), value

    with _override(model, "forward", isolated):
        yield counts

def _entropy_loop(train, compute):
    """Bind a local reporting primitive, checking both expected statements."""
    from inspect import getsource
    from textwrap import dedent

    fn = train.__func__
    source = dedent(getsource(fn))
    if fn.__closure__ or not source.startswith("def train(self):") or "_report_entropy" in source:
        raise ValueError("Expected original PPO loop without closures or decorators")
    before = "prob_dist = torch.nn.functional.softmax(logits, dim=-1)"
    after = "entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)"
    if source.count(before) != 1 or source.count(after) != 1:
        raise ValueError("Unknown PPO entropy metric")
    # TRL explicitly deletes prob_dist at the end of each minibatch.
    source = source.replace(before, "prob_dist = None").replace(after, "entropy = _report_entropy(logits)")
    namespace = dict(fn.__globals__, _report_entropy=compute)
    exec(compile(source, "<TRL PPO with stable entropy>", "exec"), namespace)
    return namespace["train"]


@contextmanager
def stable_ppo_entropy(trainer):
    """Use -sum(p * log p) for the detached policy entropy only.

    The objective, sampling, log probabilities, optimizer and upstream module
    stay untouched. Applies only to the unmodified TRL 0.29.1 CUDA trainer.
    """
    import torch
    import jittor as jt
    from trl.experimental.ppo import ppo_trainer as module
    from .online_memory import _verify
    from ._cuda_ops import entropy

    original = _verify(trainer, module, module.PPOTrainer, "train",
                       "6564892eb4422586ece3a000d83177f5ae39309e950d6258a70386174f269738")
    counts = {"calls": 0, "fallback": 0}

    def baseline(logits, chunk_size):
        counts["fallback"] += 1
        p = torch.nn.functional.softmax(logits, dim=-1)
        return torch.logsumexp(logits, dim=-1) - torch.sum(p * logits, dim=-1)

    kernel = entropy(torch, jt, baseline)

    def report(logits):
        if torch.is_grad_enabled() or logits.dtype != torch.float32:
            return baseline(logits, 128)
        value = kernel(logits)
        counts["calls"] += 1
        return value

    loop = _entropy_loop(original, report)

    @wraps(original)
    def run():
        return loop(trainer)

    with _override(trainer, "train", run):
        yield counts

def _paired_policy_value(model, original, norms, torch, counts):
    """One invocation, identical microbatch, immutable deterministic prefix.

    The caller promises equivalent, mode-independent text-only computations
    up to the two final norms. No rollout or cache entry crosses this call.
    """
    from ._state import unchanged
    from .prefix import _same_objects
    from .critic import _inactive_recorders

    policy, critic = model.policy, model.critic_backbone
    body = policy.model
    pn, cn = norms
    if (body is critic or type(body) is not type(critic) or pn is cn
            or cn.weight.requires_grad or body.config.use_cache is not False
            or critic.config.use_cache is not False):
        raise ValueError("Expected separate cache-disabled backbones and frozen critic norm")
    checks = []
    for core, norm in ((body, pn), (critic, cn)):
        nodes = tuple(core.modules())
        if not any(node is norm for node in nodes):
            raise ValueError("Unknown terminal normalization")
        params = tuple(p for p in core.parameters() if p is not norm.weight)
        buffers = tuple(core.buffers())
        if not checks:
            shared = params + buffers
            classes = tuple(map(type, nodes))
        elif not _same_objects(shared, params + buffers) or classes != tuple(map(type, nodes)):
            raise ValueError("Expected identical frozen prefix objects")
        # Transformers installs persistent output-capturing hooks lazily.
        # External hooks and active collectors must still veto reuse.
        def observer(module, hooks, owner=core):
            return module is not owner and _inactive_recorders(module, hooks, [])
        checks.append(unchanged(core, nodes, params, buffers, norm, forward_observers=observer))

    counts.update(verified=0, shared=0, rejected=0)
    expected = {"input_ids", "attention_mask", "position_ids", "return_dict", "output_hidden_states"}

    def observe(net, norm, kw):
        seen = []
        handle = norm.register_forward_hook(lambda m, x, y: seen.append((x, y)))
        try:
            out = net(**kw)
        finally:
            handle.remove()
        if (len(seen) != 1 or len(seen[0][0]) != 1 or seen[0][0][0].requires_grad
                or out.hidden_states[-1] is not seen[0][1]):
            raise ValueError("Final norm must directly supply the recorded hidden state")
        return out, seen[0][0][0]

    def call(*args, **kw):
        if (not torch.is_grad_enabled() or args or kw.keys() != expected
                or kw["output_hidden_states"] is not True or kw["return_dict"] is not True
                or torch.is_autocast_enabled() or counts["rejected"]
                or model.policy is not policy or policy.model is not body
                or model.critic_backbone is not critic):
            counts["rejected"] += 1
            return original(*args, **kw)
        for name, check in zip(("policy", "critic"), checks):
            if not check():
                counts["changed_" + name] = True
                counts["rejected"] += 1
                return original(*args, **kw)
        if body.config.use_cache is not False or critic.config.use_cache is not False:
            counts["rejected"] += 1
            return original(*args, **kw)
        if not counts["verified"]:
            value, source = observe(critic, cn, dict(kw, use_cache=False))
            scores = model.value_model.score(value.hidden_states[-1])
            output, hidden = observe(policy, pn, kw)
            if (source.shape != hidden.shape or source.device != hidden.device
                    or source.dtype != hidden.dtype or source.stride() != hidden.stride()
                    or not torch.equal(source, hidden)):
                counts["different_prefix"] = True
                counts["rejected"] += 1
            else:
                counts["verified"] += 1
            return output, scores
        output, hidden = observe(policy, pn, kw)
        scores = model.value_model.score(cn(hidden))
        counts["shared"] += 1
        return output, scores

    return call

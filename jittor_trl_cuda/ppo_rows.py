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

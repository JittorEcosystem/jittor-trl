"""Bound temporary storage for source-pinned TRL online scoring."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from pathlib import Path
from types import FunctionType, SimpleNamespace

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


class _TemperatureSlice:
    """Only used by the two slice-then-divide expressions in pinned PPO."""
    def __init__(self, piece, counts):
        self.piece = piece
        self.counts = counts

    def __itruediv__(self, temperature):
        self.counts["scaled"] += 1
        return self.piece / temperature


class _Response:
    def __init__(self, logits, counts):
        self.logits = logits
        self.counts = counts

    def __getitem__(self, index):
        piece = self.logits[index]
        return _TemperatureSlice(piece, self.counts)


def _compact_forward(forward, counts):
    def view(out):
        return SimpleNamespace(logits=_Response(out.logits, counts))

    @wraps(forward)
    def call(*args, **kw):
        out = forward(*args, **kw)
        if isinstance(out, tuple):
            policy, values = out
            return view(policy), values
        return view(out)
    return call


@contextmanager
def ppo_response_views(trainer):
    """Evaluate PPO temperature scaling out of place on the answer slice."""
    from trl.experimental.ppo import ppo_trainer as module
    train = _verify(trainer, module, module.PPOTrainer, "train",
                    "6564892eb4422586ece3a000d83177f5ae39309e950d6258a70386174f269738")
    fn = train.__func__
    forward = module.forward
    if (forward.__globals__ is not vars(module)
            or Path(forward.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
        raise ValueError("Unexpected PPO forward")
    counts = {"scaled": 0}

    @wraps(train)
    def call():
        if module.forward is not forward:
            raise RuntimeError("PPO forward changed during scope")
        scope = dict(fn.__globals__, forward=_compact_forward(forward, counts))
        run = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
        return run(trainer)

    with _override(trainer, "train", call):
        yield counts


@contextmanager
def independent_reference(trainer):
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

    @wraps(original)
    def forward(model, *a, **kw):
        if model is ref and trainer.ref_model is ref and not torch.is_grad_enabled():
            counts["no_replay"] += 1
            with jt.flag_scope(auto_graph_replay=0):
                return original(model, *a, **kw)
        return original(model, *a, **kw)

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


@contextmanager
def compact_completion_scores(trainer):
    """Materialize completion scores before the next full forward in XPO or Nash-MD."""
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

    @wraps(original)
    def run(*a, **kw):
        if module.selective_log_softmax is not score:
            raise RuntimeError("Online scoring changed during scope")
        scope = dict(fn.__globals__, selective_log_softmax=_compact_score(score, torch, counts))
        pair = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
        pair.__kwdefaults__ = fn.__kwdefaults__
        with jt.flag_scope(auto_graph_replay=0):
            return pair(trainer, *a, **kw)

    with _override(trainer, "_compute_logprobs", run):
        yield counts

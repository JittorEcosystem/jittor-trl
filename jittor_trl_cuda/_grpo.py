"""Avoid a model traversal in the empty no-grad block of TRL 0.29.1."""
from contextlib import nullcontext
from jittor_trl_cuda._scope import CallScope
from functools import wraps
from hashlib import sha256
from pathlib import Path

_UTILS = "70d9a694ba337469ebe3c434614f1799712c53d5cf99335777d9391fe412b742"


def unused(trainer):
    # Mirror both forward branches of _generate_and_score_completions.
    args = trainer.args
    if (trainer.use_vllm or trainer.beta != 0.0 or args.gradient_checkpointing
            or trainer.accelerator.num_processes != 1):
        return False
    steps = args.steps_per_generation * trainer.num_iterations
    return steps > 0 and args.gradient_accumulation_steps % steps == 0


def wrappers(cls, score, disable):
    active = CallScope("trl_grpo_score", default=None)

    @wraps(score)
    def run(self, *args, **kwargs):
        token = active.set(self if type(self) is cls else None)
        try:
            return score(self, *args, **kwargs)
        finally:
            active.reset(token)

    @wraps(disable)
    def scoped(model, gradient_checkpointing_kwargs=None):
        trainer = active.get()
        if trainer is not None and trainer.model is model and unused(trainer):
            return nullcontext()
        return disable(model, gradient_checkpointing_kwargs)

    run._jittor_trl_cuda = scoped._jittor_trl_cuda = True
    return run, scoped


def plan(module):
    from trl.models import utils
    cls = module.GRPOTrainer
    score = cls._generate_and_score_completions
    disable = module.disable_gradient_checkpointing
    if getattr(score, "_jittor_trl_cuda", False) and getattr(disable, "_jittor_trl_cuda", False):
        return []
    if (sha256(Path(utils.__file__).read_bytes()).hexdigest() != _UTILS
            or disable is not utils.disable_gradient_checkpointing
            or score.__module__ != module.__name__
            or Path(score.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
        raise RuntimeError("Unexpected GRPO checkpoint context owner")
    run, scoped = wrappers(cls, score, disable)
    return [(cls, "_generate_and_score_completions", score, run),
            (module, "disable_gradient_checkpointing", disable, scoped)]

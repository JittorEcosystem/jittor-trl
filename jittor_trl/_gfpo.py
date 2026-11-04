"""Bounded compatibility for a TRL 0.29.1 GFPO generation contract regression."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from importlib import metadata
from pathlib import Path

_TARGET = "trl.experimental.gfpo.gfpo_trainer"
_GFPO_SHA = "b14f84ca97f47a856caf6317888f9765c4f6dc548c5feaca3296482017d958d7"
_GRPO_SHA = "4dfc47d910cdc4c9319d040d0eeb37d68b92899bf3559c4301ea34dd982c0ee5"
_scoring = ContextVar("jittor_trl_gfpo_scoring", default=None)


def _verify_source(module):
    if module.__name__ != _TARGET or metadata.version("trl") != "0.29.1":
        raise RuntimeError("GFPO adapter requires TRL 0.29.1")
    gfpo = Path(module.__file__).resolve()
    grpo = gfpo.parents[2] / "trainer" / "grpo_trainer.py"
    if sha256(gfpo.read_bytes()).hexdigest() != _GFPO_SHA or sha256(grpo.read_bytes()).hexdigest() != _GRPO_SHA:
        raise RuntimeError("GFPO/GRPO source does not match the pinned adapter")
    return gfpo, grpo


def _verify_methods(cls, gfpo, grpo):
    for name, expected_module, expected_file in (
        ("_generate_and_score_completions", _TARGET, gfpo),
        ("_generate", "trl.trainer.grpo_trainer", grpo),
    ):
        method = getattr(cls, name, None)
        code = getattr(method, "__code__", None)
        if (not callable(method) or getattr(method, "__module__", None) != expected_module
                or code is None or Path(code.co_filename).resolve() != expected_file):
            raise RuntimeError("GFPO method changed by another owner: " + name)


def _adapt_generate(original):
    @wraps(original)
    def generate(self, *args, **kwargs):
        values = original(self, *args, **kwargs)
        if _scoring.get() is not self:
            return values
        if not isinstance(values, tuple) or len(values) != 7:
            raise RuntimeError("unexpected TRL 0.29.1 GRPO generation result")
        prompts, completions, tool_mask, _decoded, count, logprobs, extra = values
        if tool_mask is not None:
            raise NotImplementedError("TRL 0.29.1 GFPO tool/environment masks are not supported by this adapter")
        return prompts, completions, count, logprobs, extra
    return generate


def _adapt_score(original):
    @wraps(original)
    def score(self, *args, **kwargs):
        token = _scoring.set(self)
        try:
            return original(self, *args, **kwargs)
        finally:
            _scoring.reset(token)
    score._jittor_trl_gfpo_adapter = True
    return score


def patch(module, *, _replace=None):
    """Register reversible class hooks after checking both upstream files."""
    files = _verify_source(module)
    cls = module.GFPOTrainer
    original_score = cls._generate_and_score_completions
    if getattr(original_score, "_jittor_trl_gfpo_adapter", False):
        return False
    _verify_methods(cls, *files)
    original_generate = cls._generate
    if _replace is None:
        from jittor.compat.module_patcher import patch_method as _replace
    _replace(cls, "_generate", _adapt_generate(original_generate), expected=original_generate)
    _replace(cls, "_generate_and_score_completions", _adapt_score(original_score), expected=original_score)
    return True


patch._jittor_required_patch = True

"""Scoped Online DPO split workaround for the pinned CUDA validation runner."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import inspect
from pathlib import Path
import textwrap
from types import MethodType

_SOURCE = "f47b6e32d6ccf644922d7f54333221c8fc179aac746993ef1310d716817444d3"


def _slices(fn):
    path = Path(inspect.getsourcefile(fn))
    if sha256(path.read_bytes()).hexdigest() != _SOURCE:
        raise RuntimeError("Unexpected Online DPO source")
    source = textwrap.dedent(inspect.getsource(fn))
    expr = "torch.split(cr_logprobs_sum, batch_size)"
    if source.count(expr) != 1:
        raise RuntimeError("Unexpected policy split")
    # The upstream cat constructs exactly B chosen followed by B rejected.
    fixed = source.replace(expr, "(cr_logprobs_sum[:batch_size], cr_logprobs_sum[batch_size:])")
    ns = {}
    exec(compile(fixed, "<trl-0.29.1-online-dpo-slices>", "exec"), fn.__globals__, ns)
    return ns["training_step"]


@contextmanager
def online_pair(trainer):
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.experimental.online_dpo import online_dpo_trainer as upstream

    if (type(trainer) is not upstream.OnlineDPOTrainer or version("trl") != "0.29.1"
            or namespace_owner(upstream.torch) is not jt or "training_step" in vars(trainer)):
        raise RuntimeError("Expected a clean Jittor Online DPO trainer")
    replacement = MethodType(_slices(type(trainer).training_step), trainer)
    trainer.training_step = replacement
    try:
        yield sha256(Path(__file__).read_bytes()).hexdigest()
    finally:
        if trainer.training_step is not replacement:
            raise RuntimeError("Online DPO training_step changed during validation")
        del trainer.training_step

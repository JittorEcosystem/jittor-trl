"""Scoped single-process SGD dispatch for a pinned Accelerate wrapper."""
from contextlib import contextmanager, ExitStack
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from fixed_training import _temporary

_SOURCE = "a79a9f08e322f03023bf1e9e102ca9a387a3de9be643f53f6e09ab10029ce216"


def _entry(wrapper, optimizer, single, stats):
    original = wrapper.step

    @wraps(original)
    def step(closure=None):
        # Match AcceleratedOptimizer.step without repeated package discovery.
        if (wrapper.optimizer is not optimizer or wrapper.scaler is not None
                or wrapper.accelerator_state.distributed_type != single or closure is not None):
            return original(closure)
        if wrapper.gradient_state.sync_gradients:
            optimizer.step(None)
            stats["updates"] += 1
        else:
            stats["skips"] += 1

    return wrapper, "step", step


@contextmanager
def scoped_sgd(trainer, optimizer, torch):
    import accelerate.optimizer as ao
    from accelerate.utils import DistributedType
    from transformers import TrainerCallback

    stats = dict(updates=0, skips=0)
    if (type(optimizer) is not torch.optim.SGD or trainer.optimizer is not optimizer
            or trainer.accelerator.num_processes != 1 or version("accelerate") != "1.10.1"
            or sha256(Path(ao.__file__).read_bytes()).hexdigest() != _SOURCE
            or ao.is_lomo_available()):
        yield stats
        return

    with ExitStack() as stack:
        class Attach(TrainerCallback):
            def on_train_begin(self, args, state, control, **kw):
                wrapper = kw.get("optimizer")
                if (type(wrapper) is ao.AcceleratedOptimizer and wrapper.optimizer is optimizer
                        and "step" not in vars(wrapper) and not hasattr(wrapper.step, "__wrapped__")
                        and getattr(wrapper.step, "__module__", None) == ao.__name__
                        and Path(wrapper.step.__code__.co_filename).resolve() == Path(ao.__file__).resolve()):
                    stack.enter_context(_temporary([_entry(wrapper, optimizer, DistributedType.NO, stats)]))

        attach = Attach()
        trainer.add_callback(attach)
        stack.callback(trainer.remove_callback, attach)
        yield stats

"""Opt-in FP32 CUDA rollout optimizations for a frozen backbone."""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version

from fixed_training import _temporary
from frozen_projection import tiled_readout


class FrozenHistory:
    """Per-run cache of pre-norm, detached features. Never cache policy scores.

    Only for deterministic Catch observations, with the same tokenizer, model,
    attention and position rules throughout. Discard on any backbone change.
    """
    def __init__(self, backbone, torch, capacity=64):
        if type(capacity) is not int or not 1 <= capacity <= 64:
            raise ValueError("Expected a capacity between 1 and 64")
        if backbone.training or any(p.requires_grad for p in backbone.parameters()):
            raise ValueError("Requires a frozen evaluation backbone before the final norm")
        self.backbone = backbone
        self.torch = torch
        self.capacity = capacity
        self.entries = OrderedDict()
        self.stats = {"hits": 0, "misses": 0}
        self._stamp = None
        self._bind()

    def _bind(self):
        from shared_prefix import _owner_check
        self._params = tuple(self.backbone.parameters())
        buffers = getattr(type(self.backbone), "buffers", None)
        saved = tuple(self.backbone.buffers()) if buffers is not None else ()
        self._tensors = self._params + saved
        self._owners = (_owner_check(self.backbone, self._params, saved)
                        if buffers is not None else
                        lambda: tuple(map(id, self.backbone.parameters())) == tuple(map(id, self._params)))

    def _state(self):
        if not self._owners():
            self.entries.clear()
            self._bind()
        parameters = self._params
        if any(p.requires_grad for p in parameters):
            self.entries.clear()
            raise RuntimeError("Frozen history cannot serve trainable parameters")
        try:
            return tuple((id(x), x._version, x.device, x.dtype) for x in self._tensors)
        except (RuntimeError, AttributeError):
            return None

    def get(self, history, legal_actions, **inputs):
        if self.torch.is_grad_enabled() or self.backbone.training:
            raise RuntimeError("Feature reuse is only valid during inference")
        from shared_prefix import identity
        stamp = self._state()
        if stamp is None or stamp != self._stamp:
            self.entries.clear()
            self._stamp = stamp
        try:
            key = (tuple(history), tuple(legal_actions), identity(inputs, self.torch, 65536) if inputs else ())
            hash(key)
        except (ValueError, TypeError, AttributeError):
            key = None
        if stamp is not None and key in self.entries:
            self.stats["hits"] += 1
            self.entries.move_to_end(key)
            return self.entries[key]
        self.stats["misses"] += 1
        h = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        if h.requires_grad or h.device.type != "cuda":
            raise RuntimeError("Expected frozen CUDA features")
        h = h.detach()
        h.sync()
        if key is None or stamp is None or stamp != self._state():
            return h
        if len(self.entries) >= self.capacity:
            self.entries.popitem(last=False)
        self.entries[key] = h
        return h


def _eligible(head, weight, x, torch):
    if (head.weight is not weight or head.bias is not None or weight.requires_grad
            or x.ndim != 3 or len(weight.shape) != 2 or x.device.type != "cuda"
            or weight.device != x.device or x.dtype != torch.float32
            or weight.dtype != x.dtype or not weight.is_contiguous()):
        return False
    batch, tokens, hidden = x.shape
    vocab, width = weight.shape
    # Bound scratch space for expanded tiles and signed GEMM index arithmetic.
    return (min(batch, tokens, hidden, vocab) > 0 and hidden == width
            and tokens <= 64 and batch * tokens <= 256
            and batch * min(vocab, 8192) * hidden <= 2**27
            and max(vocab * width, batch * tokens * max(vocab, width)) < 2**31)


@contextmanager
def rollout_readout(model, torch, jt, *, task=None, experimental=False):
    """Leave Linear intact unless explicitly reproducing a projection experiment.

    On short inputs the tiled implementation can cost more time and memory
    than Linear. The task argument is retained for existing benchmark callers.
    """
    if not experimental:
        yield False
        return
    from jittor.compat.torch.publication import namespace_owner
    from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import _strided_batched_gemm_cuda as gemm
    head = model.lm_head
    if (namespace_owner(torch) is not jt
            or version("transformers") != "5.9.0" or version("trl") != "0.29.1"
            or type(head) is not torch.nn.Linear
            or torch.cuda.device_count() != 1):
        raise ValueError("Unsupported model, device or runtime")
    original = head.forward
    weight = head.weight

    class Project(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(w)
            batch, m, d = x.shape
            v = w.shape[0]
            if m >= 16:
                with torch.no_grad():
                    return original(x)
            # Do not split the embedding reduction dimension. Bound the
            # live expanded weight to one block of vocabulary rows.
            return tiled_readout(x, w, torch, jt)

        @staticmethod
        def backward(ctx, grad):
            w, = ctx.saved_tensors
            batch, m, v = grad.shape
            d = w.shape[1]
            return gemm(grad.contiguous(), w.contiguous(), batch, m, d, v,
                        False, False, m*v, 0, m*d, (batch, m, d)), None

    @wraps(original)
    def project(x):
        if not _eligible(head, weight, x, torch):
            return original(x)
        return Project.apply(x, weight)

    with _temporary([(head, "forward", project)]):
        yield True

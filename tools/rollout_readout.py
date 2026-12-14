"""Opt-in SmolVLM2 and Gemma 4 rollout optimizations for a frozen backbone."""
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
from importlib.metadata import version

from fixed_training import _temporary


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

    def get(self, history, legal_actions, **inputs):
        if self.torch.is_grad_enabled() or self.backbone.training:
            raise RuntimeError("Feature reuse is only valid during inference")
        key = tuple(history), tuple(legal_actions)
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        h = self.backbone(**inputs, use_cache=False, return_dict=True).last_hidden_state
        if h.requires_grad or h.device.type != "cuda":
            raise RuntimeError("Expected frozen CUDA features")
        h = h.detach()
        h.sync()
        if len(self.entries) >= self.capacity:
            self.entries.popitem(last=False)
        self.entries[key] = h
        return h


def _eligible(head, weight, x, torch, lengths, shape=(49280, 2048)):
    return (head.weight is weight and head.bias is None and not weight.requires_grad
            and tuple(weight.shape) == shape and x.ndim == 3
            and x.shape[0] == 2 and x.shape[1] in lengths and x.shape[2] == shape[1]
            and x.device.type == "cuda" and weight.device == x.device
            and x.dtype == weight.dtype == torch.float32)


@contextmanager
def rollout_readout(model, torch, jt, *, task):
    """Use zero weight stride across a pair, preserving the original long forward."""
    from jittor.compat.torch.publication import namespace_owner
    from jittor.backends.cuda.kernels.nn.batched_matmul_cuda import _strided_batched_gemm_cuda as gemm
    profiles = {
        ("smolvlm", "nemo_gym"): ((12, 15, 31), (49280, 2048)),
        ("smolvlm", "openenv"): ((28,), (49280, 2048)),
        ("gemma4", "nemo_gym"): ((12, 16, 32), (262144, 1536)),
    }
    if (model.config.model_type, task) not in profiles:
        raise ValueError("No validated rollout profile")
    lengths, shape = profiles[model.config.model_type, task]
    head = model.lm_head
    if (namespace_owner(torch) is not jt
            or version("transformers") != "5.9.0" or version("trl") != "0.29.1"
            or type(head) is not torch.nn.Linear
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise ValueError("Unsupported model, device or runtime")
    original = head.forward
    weight = head.weight

    class Project(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w):
            ctx.save_for_backward(w)
            _, m, d = x.shape
            v = w.shape[0]
            if m >= 16:
                with torch.no_grad():
                    return original(x)
            # Do not split the embedding reduction dimension. Bound the
            # live expanded weight to one block of vocabulary rows.
            parts = []
            with torch.no_grad():
                for start in range(0, v, 8192):
                    block = w[start:start + 8192]
                    scores = jt.nn.bmm_transpose(x, block.unsqueeze(0).expand(2, -1, -1))
                    scores.sync()
                    parts.append(scores)
            return torch.cat(parts, dim=-1)

        @staticmethod
        def backward(ctx, grad):
            w, = ctx.saved_tensors
            _, m, v = grad.shape
            d = w.shape[1]
            return gemm(grad.contiguous(), w.contiguous(), 2, m, d, v,
                        False, False, m*v, 0, m*d, (2, m, d)), None

    @wraps(original)
    def project(x):
        if not _eligible(head, weight, x, torch, lengths, shape):
            return original(x)
        return Project.apply(x, weight)

    with _temporary([(head, "forward", project)]):
        yield

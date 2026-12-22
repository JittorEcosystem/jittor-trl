"""Single-process benchmark adapter for grouped, one-token FP32 decoding."""
import hashlib
import math
import sys
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path

# Audited eager functions use repeat_kv, additive masks and FP32 softmax.
_SOURCES = {
    "dec6d7f852f814e882e0977bf98c79217589f24b3ff5f7790bb2a3c91cda80e2",
    "46d313ec0f1116bcc1bb7f2379467ab249c140415c64fb758e2d5915cd8b89a5",
    "fbdcfeeb1b54135ca67ba7df924da92f4b264e1252b517eea2de989289ebaeab",
    "d67880b98f47d55a9d40679c901a740aa0618b97458824cab2abe9a1f7861be6",
}


def eligible(q, k, v, mask, scale, groups, torch):
    if (type(groups) is not int or groups < 2 or type(scale) not in (int, float)
            or not math.isfinite(scale) or q.ndim != 4 or k.ndim != 4
            or q.device.type != "cuda" or any(t.requires_grad or t.dtype != torch.float32
                                               or t.device != q.device for t in (q, k, v))):
        return False
    b, h, n, d = q.shape
    length = k.shape[2]
    if (n != 1 or min(b, h, d, length) <= 0 or h % groups
            or tuple(k.shape) != (b, h // groups, length, d) or tuple(k.shape) != tuple(v.shape)
            or b * h * max(length, d) >= 2**31 or k.numel() >= 2**31):
        return False
    return mask is None or (mask.device == q.device and mask.dtype == q.dtype
                            and not mask.requires_grad and mask.ndim <= 4
                            and all(i in (1, j) for i, j in zip(reversed(mask.shape), (length, 1, h, b))))


def grouped(q, k, v, mask, scale, torch, *, jt=None):
    b, h, _, d = q.shape
    count, length = k.shape[1:3]
    # Pack adjacent query heads into rows, without expanding K/V along the head axis.
    rows = q.reshape(b * count, h // count, d)
    keys = k.reshape(b * count, length, d)
    scores = (jt.nn.bmm_transpose(rows, keys) if jt is not None
              else torch.bmm(rows, keys.transpose(1, 2)))
    scores = scores.reshape(b, h, 1, length) * scale
    if mask is not None:
        scores = scores + mask
    probs = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
    multiply = jt.nn.bmm if jt is not None else torch.bmm
    out = multiply(probs.reshape(b * count, h // count, length), v.reshape(b * count, length, d))
    return out.reshape(b, 1, h, d).contiguous(), probs


def _wrap(original, owners, torch, hits, jt=None):
    @wraps(original)
    def apply(module, query, key, value, attention_mask, *args, **kwargs):
        scale = kwargs.get("scaling")
        if (id(module) in owners and not module.training and not args and not kwargs.get("dropout")
                and kwargs.get("softcap") is None
                and eligible(query, key, value, attention_mask, scale,
                             getattr(module, "num_key_value_groups", None), torch)):
            hits[0] += 1
            return grouped(query, key, value, attention_mask, scale, torch, jt=jt)
        return original(module, query, key, value, attention_mask, *args, **kwargs)
    return apply


@contextmanager
def _install(namespace, original, new):
    if namespace.eager_attention_forward is not original:
        raise RuntimeError("Attention ownership changed")
    namespace.eager_attention_forward = new
    try:
        yield
    finally:
        if namespace.eager_attention_forward is not new:
            raise RuntimeError("Attention replaced during decoding")
        namespace.eager_attention_forward = original


@contextmanager
def grouped_decode(model, torch):
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    if namespace_owner(torch) is not jt:
        raise RuntimeError("Expected Jittor torch frontend")
    hits = [0]
    modules = tuple(model.modules())
    owners = {id(m) for m in modules}
    with ExitStack() as stack:
        for name in {type(m).__module__ for m in modules}:
            namespace = sys.modules.get(name)
            original = getattr(namespace, "eager_attention_forward", None)
            if not name.startswith("transformers.models.") or original is None:
                continue
            path = Path(namespace.__file__).resolve()
            if (hashlib.sha256(path.read_bytes()).hexdigest() not in _SOURCES
                    or not hasattr(original, "__code__") or Path(original.__code__.co_filename).resolve() != path
                    or original.__name__ != "eager_attention_forward"):
                continue
            stack.enter_context(_install(namespace, original, _wrap(original, owners, torch, hits, jt)))
        yield hits

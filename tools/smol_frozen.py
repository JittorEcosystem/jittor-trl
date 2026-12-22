"""Private single-process benchmark scope for frozen SmolVLM2 decoder blocks."""
import functools
import hashlib
from frozen_ops import frozen_rms
from frozen_attention import eligible, short_attention
from contextlib import contextmanager
from pathlib import Path

from fixed_training import _temporary


@contextmanager
def _replace(owner, name, expected, replacement):
    if getattr(owner, name) is not expected:
        raise RuntimeError("Unexpected attention owner")
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if getattr(owner, name) is not replacement:
            raise RuntimeError("Attention changed during benchmark")
        setattr(owner, name, expected)


def _norm_entries(text,torch,jt, *, include_final=False):
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    def patch(module):
        assert type(module) is LlamaRMSNorm and not module.weight.requires_grad
        forward=module.forward
        @functools.wraps(forward)
        def ordered(x):
            if (module.weight.requires_grad or x.requires_grad or x.device.type!='cuda' or x.dtype!=torch.float32
                    or not 0 < x.shape[-1] <= 16384 or x.numel()<16*x.shape[-1]
                    or x.numel()>=2**31 or tuple(module.weight.shape)!=(x.shape[-1],)):
                return forward(x)
            assert module.weight.dtype==torch.float32 and module.weight.numel()==x.shape[-1] and module.weight.device==x.device
            return frozen_rms(x, module.weight, module.variance_epsilon, torch, jt)
        return module, "forward", ordered
    for block in text.layers:
        yield patch(block.input_layernorm)
        yield patch(block.post_attention_layernorm)
    if include_final:
        yield patch(text.norm)


@contextmanager
def _attention(text,torch,jt):
    from transformers.models.llama import modeling_llama as llama
    assert hashlib.sha256(Path(llama.__file__).read_bytes()).hexdigest()=='46d313ec0f1116bcc1bb7f2379467ab249c140415c64fb758e2d5915cd8b89a5'
    old=llama.eager_attention_forward
    if (getattr(old,"__module__",None)!=llama.__name__ or
            getattr(old,"__name__",None)!="eager_attention_forward" or hasattr(old,"__wrapped__")):
        raise RuntimeError("Unexpected attention owner")
    owners={id(layer.self_attn) for layer in text.layers}
    assert all(not p.requires_grad for layer in text.layers for p in layer.self_attn.parameters())
    calls=[0]
    @functools.wraps(old)
    def direct(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        groups = getattr(module, "num_key_value_groups", None)
        if (id(module) not in owners or dropout
                or not eligible(query, key, value, groups, scaling, attention_mask, torch)):
            return old(module,query,key,value,attention_mask,scaling,dropout=dropout,**kwargs)
        calls[0] += 1
        return short_attention(query, key, value, groups, scaling, attention_mask, torch, jt)
    with _replace(llama, "eager_attention_forward", old, direct):
        yield calls


def _frozen(block, torch):
    original = block.forward

    def check(value):
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                raise RuntimeError("Frozen path received a trainable input")
        elif isinstance(value, (tuple, list)):
            for item in value:
                check(item)
        elif isinstance(value, dict):
            for item in value.values():
                check(item)

    @functools.wraps(original)
    def frozen(*args, **kwargs):
        check(args)
        check(kwargs)
        with torch.no_grad():
            return original(*args, **kwargs)
    return frozen


@contextmanager
def frozen_smol(text, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from importlib.metadata import version
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or not len(text.layers) or any(p.requires_grad for p in text.layers.parameters())):
        raise RuntimeError("Expected frozen decoder layers")
    entries = list(_norm_entries(text, torch, jt))
    entries.extend((block, "forward", _frozen(block, torch)) for block in text.layers)
    with _temporary(entries), _attention(text, torch, jt) as calls:
        yield calls
    if not calls[0]:
        raise RuntimeError("Expected short attention was not executed")

"""Frozen Gemma 4 E2B text layers for the single-process GRPO and GSPO benchmark."""
import functools
import hashlib
from frozen_ops import frozen_rms
from frozen_attention import eligible, short_attention
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from fixed_training import _temporary
from smol_frozen import _frozen, _replace

_SOURCE = 'dec6d7f852f814e882e0977bf98c79217589f24b3ff5f7790bb2a3c91cda80e2'


def _check(text, source):
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != _SOURCE:
        raise RuntimeError("Unexpected Gemma source")
    if len(text.layers) != 35 or any(
        p.requires_grad for tree in (text.layers, text.per_layer_projection_norm) for p in tree.parameters()
    ):
        raise RuntimeError("Expected frozen Gemma 4 E2B text blocks")


def norm_entry(module, torch, jt):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    if type(module) is not Gemma4RMSNorm or any(p.requires_grad for p in module.parameters()):
        raise RuntimeError("Expected a frozen RMSNorm")
    forward=module.forward
    @functools.wraps(forward)
    def ordered(x):
        d=x.shape[-1]
        if ((module.with_scale and module.weight.requires_grad) or x.requires_grad or x.device.type!='cuda' or x.dtype!=torch.float32
                or d not in (256,512,1536) or x.numel()<4*d or x.numel()>2**31-1):
            return forward(x)
        if module.with_scale:
            assert module.weight.dtype==torch.float32 and module.weight.numel()==d and module.weight.device==x.device
        w=module.weight if module.with_scale else torch.ones((d,),device='cuda',dtype=torch.float32)
        return frozen_rms(x, w, module.eps, torch, jt)
    return module, "forward", ordered


def _norm_entries(text, torch, jt):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    yield norm_entry(text.per_layer_projection_norm, torch, jt)
    for m in text.layers.modules():
        if type(m) is Gemma4RMSNorm:
            yield norm_entry(m, torch, jt)


@contextmanager
def _attention(text, torch, jt):
    from transformers.models.gemma4 import modeling_gemma4 as llama
    old = llama.eager_attention_forward
    if (getattr(old, "__module__", None) != llama.__name__ or
            getattr(old, "__name__", None) != "eager_attention_forward" or hasattr(old, "__wrapped__")):
        raise RuntimeError("Unexpected attention owner")
    owners={id(layer.self_attn) for layer in text.layers}
    assert all(not p.requires_grad for layer in text.layers for p in layer.self_attn.parameters())
    calls=[0]
    @functools.wraps(old)
    def direct(module,query,key,value,attention_mask,dropout=0.,scaling=None,softcap=None,**kwargs):
        groups = getattr(module, "num_key_value_groups", None)
        if (id(module) not in owners or dropout or softcap is not None
                or not eligible(query, key, value, groups, scaling, attention_mask, torch)):
            return old(module,query,key,value,attention_mask,scaling=scaling,softcap=softcap,dropout=dropout,**kwargs)
        calls[0] += 1
        return short_attention(query, key, value, groups, scaling, attention_mask, torch, jt)
    with _replace(llama, "eager_attention_forward", old, direct):
        yield calls


@contextmanager
def frozen_gemma(text, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    if namespace_owner(torch) is not jt or version("transformers") != "5.9.0":
        raise RuntimeError("Expected pinned Jittor environment")
    _check(text, gemma.__file__)
    entries = list(_norm_entries(text, torch, jt))
    entries.extend((block, "forward", _frozen(block, torch)) for block in text.layers)
    with _temporary(entries), _attention(text, torch, jt) as calls:
        yield calls
    if not calls[0]:
        raise RuntimeError("Expected short Gemma attention was not executed")

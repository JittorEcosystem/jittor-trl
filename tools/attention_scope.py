"""Choose only audited eager-attention contracts, independently of checkpoint size."""


def attention_scope(text):
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRMSNorm
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextAttention, Gemma4RMSNorm
    from smol_frozen import frozen_smol
    from gemma_frozen import frozen_gemma

    layers = tuple(getattr(text, "layers", ()))
    if not layers or any(p.requires_grad for layer in layers for p in layer.parameters()):
        return None
    kinds = {type(getattr(layer, "self_attn", None)) for layer in layers}
    if kinds == {LlamaAttention} and all(
            type(getattr(layer, attr, None)) is LlamaRMSNorm
            for layer in layers for attr in ("input_layernorm", "post_attention_layernorm")):
        return frozen_smol
    if (kinds == {Gemma4TextAttention}
            and type(getattr(text, "per_layer_projection_norm", None)) is Gemma4RMSNorm
            and not any(p.requires_grad for p in text.per_layer_projection_norm.parameters())):
        return frozen_gemma
    return None

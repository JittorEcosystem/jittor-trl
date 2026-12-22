"""Experimental fixed-shape SmolVLM2 ORPO benchmark on one RTX 4090.

Requires frozen text blocks and readout, with only the final text norm
trainable. Supports first-order gradients for causal, unweighted scores.
"""
from contextlib import contextmanager
import functools
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

from fixed_training import _temporary
from preference_scores import _HASHES, _entry, _operation


def _eligible(x, labels, torch, average, encoder):
    return (average is True and encoder is False and torch.is_grad_enabled()
            and tuple(x.shape) == (4, 256, 49280) and tuple(labels.shape) == (4, 256)
            and x.device.type == "cuda" and x.device == labels.device
            and x.dtype == torch.float32 and labels.dtype == torch.int64
            and x.requires_grad and not labels.requires_grad)


@contextmanager
def smol_orpo_scores(trainer, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    task = 'orpo'
    module = sys.modules.get('trl.experimental.orpo.orpo_trainer')
    model = trainer.model
    if (module is None or namespace_owner(torch) is not jt
            or version("trl") != "0.29.1" or version("transformers") != "5.9.0"
            or type(trainer) is not getattr(module, "ORPOTrainer", None)
            or Path(trainer.get_batch_logps.__code__.co_filename).resolve() != Path(module.__file__).resolve()
            or model.config.model_type != "smolvlm" or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"
            or sha256(Path(module.__file__).read_bytes()).hexdigest() != _HASHES[task]):
        raise RuntimeError("Unexpected ORPO stack")
    text = model.model.text_model
    trainable = [p for p in model.parameters() if p.requires_grad]
    if (len(trainable) != 1 or trainable[0] is not text.norm.weight
            or model.lm_head.bias is not None or tuple(model.lm_head.weight.shape) != (49280, 2048)
            or any(p.dtype != torch.float32 or p.device.type != 'cuda' for p in model.parameters())):
        raise RuntimeError("Expected CUDA FP32 final-norm training")
    # Keep the historical validation envelope, share the causal scoring and
    # first-order derivative with other trainers. Linear handles the readout.
    entry = _entry(trainer, torch, task, _operation(torch, jt))
    original = trainer.get_batch_logps
    @functools.wraps(original)
    def streamed(logits, labels, average_log_prob=False, is_encoder_decoder=False):
        if not _eligible(logits, labels, torch, average_log_prob, is_encoder_decoder):
            return original(logits, labels, average_log_prob=average_log_prob,
                            is_encoder_decoder=is_encoder_decoder)
        return entry[2](logits, labels, average_log_prob, is_encoder_decoder)

    with _temporary([(trainer, "get_batch_logps", streamed)]):
        yield

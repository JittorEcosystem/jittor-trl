"""Optional BCO metric collection for the two-row SmolVLM2 CUDA benchmark."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from fixed_training import _temporary

_SOURCE = "a3a07adf53ae52cadb34b60dd0b17d65ced4d8b0388c3baaa396819d86447d59"


def _slices(labels):
    # For two rows each subset is contiguous, including the empty subset.
    if not isinstance(labels, (list, tuple)) or len(labels) != 2 or any(type(v) is not bool for v in labels):
        return None
    def span(sign):
        indices = [i for i, value in enumerate(labels) if value is sign]
        return slice(indices[0], indices[-1] + 1) if indices else slice(0, 0)
    return span(True), span(False)


def _entry(trainer, torch):
    original = trainer.get_batch_loss_metrics

    @wraps(original)
    def packed(model, batch, do_train=True):
        spans = _slices(batch.get("label"))
        if (not do_train or model is not trainer.model or spans is None
                or trainer.accelerator.num_processes != 1 or trainer.aux_loss_enabled
                or trainer.match_underlying_distribution or trainer.is_encoder_decoder
                or "reference_logps" not in batch or tuple(batch["reference_logps"].shape) != (2,)
                or any(tuple(batch[k].shape) != (2, 256) for k in
                       ("completion_input_ids", "completion_attention_mask", "completion_labels"))):
            return original(model, batch, do_train=do_train)
        batch = {k: v.to(trainer.accelerator.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        logits = model(batch["completion_input_ids"], attention_mask=batch["completion_attention_mask"]).logits
        if logits.dtype != torch.float32 or logits.device.type != "cuda" or tuple(logits.shape) != (2, 256, 49280):
            raise RuntimeError("Expected FP32 SmolVLM2 CUDA logits")
        scores = trainer.get_batch_logps(logits, batch["completion_labels"],
                                         average_log_prob=False, is_encoder_decoder=False)
        c, r = spans
        ref = batch["reference_logps"]
        losses, chosen, rejected, delta = trainer.bco_loss(
            scores[c], scores[r], ref[c], ref[r], None, None, do_train=True)
        metrics = {}
        with torch.no_grad():
            values = {"delta": delta.mean().reshape(())}
            for tag, span, rewards in (("chosen", c, chosen), ("rejected", r, rejected)):
                if not len(rewards):
                    continue
                metrics["count/" + tag] = float(len(rewards))
                for key, tensor in (("rewards", rewards), ("logps", scores[span]), ("logits", logits[span])):
                    values[f"{key}/{tag}_sum"] = tensor.detach().nansum().nansum().reshape(())
            host = torch.stack(list(values.values())).detach().cpu().numpy().reshape(-1)
            metrics.update(zip(values, map(float, host), strict=True))
        return losses.nanmean(), metrics
    return trainer, "get_batch_loss_metrics", packed


@contextmanager
def bco_metrics(trainer, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from trl.experimental.bco import bco_trainer as module
    source = Path(module.__file__).resolve()
    if (type(trainer) is not module.BCOTrainer or namespace_owner(torch) is not jt
            or version("trl") != "0.29.1" or version("transformers") != "5.9.0"
            or sha256(source.read_bytes()).hexdigest() != _SOURCE
            or trainer.model.config.model_type != "smolvlm" or trainer.args.bf16 or trainer.args.fp16
            or torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"
            or any(Path(getattr(trainer, k).__code__.co_filename).resolve() != source
                   for k in ("get_batch_loss_metrics", "forward", "bco_loss"))):
        raise RuntimeError("Unexpected BCO benchmark configuration")
    with _temporary([_entry(trainer, torch)]):
        yield

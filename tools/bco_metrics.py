"""Optional BCO metric collection for single-device FP32 decoder benchmarks."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

from fixed_training import _temporary

_SOURCE = "a3a07adf53ae52cadb34b60dd0b17d65ced4d8b0388c3baaa396819d86447d59"


def _slices(labels):
    # Preserve upstream list indexing for interleaved labels.
    if not isinstance(labels, (list, tuple)) or not labels or any(type(v) is not bool for v in labels):
        return None
    def span(sign):
        indices = [i for i, value in enumerate(labels) if value is sign]
        if not indices:
            return slice(0, 0)
        if indices[-1] - indices[0] + 1 == len(indices):
            return slice(indices[0], indices[-1] + 1)
        return indices
    return span(True), span(False)


def _entry(trainer, torch):
    original = trainer.get_batch_loss_metrics

    @wraps(original)
    def packed(model, batch, do_train=True):
        spans = _slices(batch.get("label"))
        shape = tuple(getattr(batch.get("completion_input_ids"), "shape", ()))
        if (not do_train or model is not trainer.model or spans is None
                or trainer.accelerator.num_processes != 1 or trainer.aux_loss_enabled
                or trainer.match_underlying_distribution or trainer.is_encoder_decoder
                or len(shape) != 2 or shape[0] != len(batch["label"]) or shape[1] < 2
                or tuple(getattr(batch.get("reference_logps"), "shape", ())) != (shape[0],)
                or any(tuple(getattr(batch.get(k), "shape", ())) != shape for k in
                       ("completion_input_ids", "completion_attention_mask", "completion_labels"))):
            return original(model, batch, do_train=do_train)
        batch = {k: v.to(trainer.accelerator.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        logits = model(batch["completion_input_ids"], attention_mask=batch["completion_attention_mask"]).logits
        if logits.dtype != torch.float32 or logits.device.type != "cuda" or logits.ndim != 3 or tuple(logits.shape[:-1]) != shape:
            raise RuntimeError("Expected matching FP32 CUDA logits")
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


def checked_entry(trainer, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from trl.experimental.bco import bco_trainer as module
    source = Path(module.__file__).resolve()
    if (type(trainer) is not module.BCOTrainer or namespace_owner(torch) is not jt
            or version("trl") != "0.29.1" or version("transformers") != "5.9.0"
            or sha256(source.read_bytes()).hexdigest() != _SOURCE
            or trainer.args.bf16 or trainer.args.fp16
            or torch.cuda.device_count() != 1
            or any(Path(getattr(trainer, k).__code__.co_filename).resolve() != source
                   for k in ("get_batch_loss_metrics", "forward", "bco_loss"))):
        raise RuntimeError("Unexpected BCO benchmark configuration")
    return _entry(trainer, torch)


@contextmanager
def bco_metrics(trainer, torch, jt):
    with _temporary([checked_entry(trainer, torch, jt)]):
        yield

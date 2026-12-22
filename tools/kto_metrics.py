"""KTO benchmark metric batching, preserving trainer-owned KL and loss."""
from functools import wraps
from hashlib import sha256
from pathlib import Path

from bco_metrics import _slices


def checked_entry(trainer, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from trl.experimental.kto import kto_trainer as module
    from jittor_trl_cuda._cuda import TARGETS

    source = Path(module.__file__).resolve()
    if (namespace_owner(torch) is not jt or type(trainer) is not module.KTOTrainer
            or sha256(source.read_bytes()).hexdigest() != TARGETS.get(module.__name__)
            or trainer.args.bf16 or trainer.args.fp16 or torch.cuda.device_count() != 1
            or any(Path(getattr(trainer, k).__code__.co_filename).resolve() != source
                   for k in ("get_batch_loss_metrics", "forward", "_compute_kl_logps", "kto_loss"))):
        raise RuntimeError("Unexpected KTO benchmark configuration")
    original = trainer.get_batch_loss_metrics

    @wraps(original)
    def packed(model, batch):
        spans = _slices(batch.get("label"))
        if (spans is None or model is not trainer.model or trainer.accelerator.num_processes != 1
                or trainer.aux_loss_enabled or trainer.args.use_liger_kernel or not trainer.calculate_KL
                or any(tuple(getattr(batch.get(k), "shape", ())) != (len(batch["label"]),)
                       for k in ("reference_logps", "reference_KL_logps"))):
            return original(model, batch)
        batch = {k: v.to(trainer.accelerator.device) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}
        policy_kl = trainer._compute_kl_logps(model, batch)
        logits = model(batch["completion_input_ids"], attention_mask=batch["completion_attention_mask"]).logits
        scores = trainer.get_batch_logps(logits, batch["completion_labels"], average_log_prob=False)
        c, r = spans
        reference = batch["reference_logps"]
        losses, chosen, rejected, kl = trainer.kto_loss(
            scores[c], scores[r], policy_kl, reference[c], reference[r], batch["reference_KL_logps"])
        metrics = {}
        with torch.no_grad():
            values = {"kl": kl.reshape(())}
            for tag, index, reward in (("chosen", c, chosen), ("rejected", r, rejected)):
                if not len(reward):
                    continue
                metrics["count/" + tag] = float(len(reward))
                for key, tensor in (("rewards", reward), ("logps", scores[index]), ("logits", logits[index])):
                    values[f"{key}/{tag}_sum"] = tensor.detach().nansum().nansum().reshape(())
            host = torch.stack(list(values.values())).detach().cpu().numpy().reshape(-1)
            metrics.update(zip(values, map(float, host), strict=True))
        return losses.nanmean(), metrics
    return trainer, "get_batch_loss_metrics", packed

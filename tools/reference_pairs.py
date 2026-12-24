"""Paired decoder-only text benchmarks with frozen reference scores."""
from contextlib import nullcontext
import time


def pair_batch(rows, pad, length, torch):
    if not rows or length < 2:
        raise ValueError("Empty preference batch or invalid sequence length")
    tensors = {k: [] for k in ("input_ids", "attention_mask", "completion_mask")}
    for key in ("chosen_ids", "rejected_ids"):
        for row in rows:
            prompt, answer = row["prompt_ids"], row[key]
            n = len(prompt) + len(answer)
            if not prompt or not answer or n > length:
                raise ValueError("Empty prompt/completion or sequence exceeds fixed length")
            tensors["input_ids"].append(prompt + answer + [pad] * (length-n))
            tensors["attention_mask"].append([1] * n + [0] * (length-n))
            tensors["completion_mask"].append([0] * len(prompt) + [1] * len(answer) + [0] * (length-n))
    result = {k: torch.tensor(v, dtype=torch.long) for k, v in tensors.items()}
    keys = ("ref_chosen_logps", "ref_rejected_logps")
    if any(k in row for row in rows for k in keys):
        if not all(k in row for row in rows for k in keys):
            raise ValueError("Incomplete reference scores")
        for k in keys:
            result[k] = torch.tensor([r[k] for r in rows], dtype=torch.float32)
    return result


def precompute(trainer, collate, fingerprint, out, jt, groups=None):
    """Compare reference outputs independently. Exclude setup from step timing."""
    import numpy as np
    start = time.monotonic()
    refs, masks = [], []
    if groups is None:
        for row in trainer.train_dataset:
            batch = collate([row])
            masks.append(fingerprint({k: v.numpy() for k, v in batch.items()}))
            with jt.flag_scope(auto_graph_replay=0) if jt else nullcontext():
                a, b = trainer.compute_ref_log_probs({k: v.to("cuda") for k, v in batch.items()})
            refs.append([a.item(), b.item()])
    else:
        from itertools import islice
        rows = iter(trainer.train_dataset)
        size = groups.size
        while items := list(islice(rows, size)):
            batches = []
            for row in items:
                batch = collate([row])
                masks.append(fingerprint({k: v.numpy() for k, v in batch.items()}))
                batches.append({k: v.to("cuda") for k, v in batch.items()})
            with groups.window([(b["input_ids"], b["attention_mask"]) for b in batches]):
                for batch in batches:
                    with jt.flag_scope(auto_graph_replay=0) if jt else nullcontext():
                        a, b = trainer.compute_ref_log_probs(batch)
                    refs.append([a.item(), b.item()])
    seconds = time.monotonic() - start
    if len(refs) != 30 or not np.isfinite(refs).all():
        raise ValueError("Expected 30 finite reference pairs")
    np.save(out / "refs.npy", np.array(refs, dtype=np.float32))
    for i, key in enumerate(("ref_chosen_logps", "ref_rejected_logps")):
        trainer.train_dataset = trainer.train_dataset.add_column(key, [r[i] for r in refs])
    trainer.precompute_ref_logps = True
    print("REFERENCE_SECONDS", seconds, flush=True)
    return masks, seconds

"""Bound host memory during native/Jittor FP32 benchmark comparisons."""
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np


def record_logits(values, scratch, output, step, backend):
    if values.ndim != 3 or values.dtype != np.float32 or not values.size:
        raise ValueError("Expected a nonempty FP32 logits tensor")
    values = np.ascontiguousarray(values)
    if os.environ.get("TRL_BENCH_DEFER_LOGITS") == "1":
        arm = output.name
        if (arm not in ("native", "base", "jittor") or backend !=
                ("native" if arm == "native" else "jittor")):
            raise ValueError("Unexpected deferred comparison arm")
        filename = f"{step}_logits.npy"
        if Path(filename).name != filename:
            raise ValueError("Invalid logit observation key")
        dest = scratch / arm
        dest.mkdir(exist_ok=True)
        with (dest / filename).open("xb") as f:
            np.save(f, values, allow_pickle=False)
        return
    _summarize(values, scratch, output, step, backend)


def _summarize(values, scratch, output, step, backend, *, saved=False):
    path = scratch / f"{step}_logits.npy"
    summary = dict(shape=list(values.shape), sha256=sha256(memoryview(values)).hexdigest())
    if backend == "native":
        if not saved:
            with path.open("xb") as f:
                np.save(f, values, allow_pickle=False)
    elif backend == "jittor":
        ref = np.load(path, allow_pickle=False, mmap_mode="r")
        if ref.shape != values.shape or ref.dtype != values.dtype or not ref.flags.c_contiguous:
            raise ValueError(f"Incompatible reference logits at {step}: {ref.shape}/{ref.dtype} vs {values.shape}/{values.dtype}")
        high, bad = 0., 0
        for index in range(0, values.size, 1048576):
            part = slice(index, index+1048576)
            x = ref.reshape(-1)[part]
            y = values.reshape(-1)[part]
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Non-finite logits")
            diff = np.abs(y-x)
            high = max(high, float(diff.max()))
            bad += int((diff > 1e-5 + 1e-4*np.abs(x)).sum())
        summary.update(reference=sha256(memoryview(ref)).hexdigest(), max_abs=high,
                       outside=bad, atol=1e-5, rtol=1e-4)
    else:
        raise ValueError("Unknown backend")
    with (output / f"{step}_logits.json").open("x") as f:
        json.dump(summary, f)


def finalize_logits(scratch, output):
    """Compare three independent process dumps, always using PyTorch as reference."""
    arms = ("native", "base", "jittor")
    inventories = [{p.name for p in (scratch / arm).glob("*_logits.npy")} for arm in arms]
    if not inventories[0] or any(keys != inventories[0] for keys in inventories[1:]):
        raise ValueError("Missing or mismatched logit observations")
    for filename in sorted(inventories[0]):
        step = filename.removesuffix("_logits.npy")
        for arm in arms:
            values = np.load(scratch / arm / filename, allow_pickle=False, mmap_mode="r")
            if (values.ndim != 3 or values.dtype != np.float32 or not values.size
                    or not values.flags.c_contiguous):
                raise ValueError("Invalid deferred logits")
            _summarize(values, scratch / "native", output / arm, step,
                       "native" if arm == "native" else "jittor", saved=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=finalize_logits.__doc__)
    parser.add_argument("scratch", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    finalize_logits(args.scratch, args.output)

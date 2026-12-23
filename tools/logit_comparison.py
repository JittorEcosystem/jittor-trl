"""Bound host memory during native/Jittor FP32 benchmark comparisons."""
from hashlib import sha256
import json

import numpy as np


def record_logits(values, scratch, output, step, backend):
    if values.ndim != 3 or values.dtype != np.float32 or not values.size:
        raise ValueError("Expected a nonempty FP32 logits tensor")
    values = np.ascontiguousarray(values)
    path = scratch / f"{step}_logits.npy"
    summary = dict(shape=list(values.shape), sha256=sha256(memoryview(values)).hexdigest())
    if backend == "native":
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

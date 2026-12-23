"""Read one isolated A/B/C run. Report diagnostics separately from acceptance."""
from pathlib import Path
import json
from statistics import median


def require(value, message):
    if not value:
        raise ValueError(message)


def compare(folder):
    import numpy as np
    dirs = [Path(folder) / d for d in ("native", "base", "jittor")]
    rows = [json.loads((d / "result.json").read_text()) for d in dirs]
    native = rows[0]
    times = []
    diffs = {}
    for idx, (d, row) in enumerate(zip(dirs, rows)):
        require(row["nonfla"] and row["cuda_extension"] == (idx == 2), "invalid arm")
        require(row["backend"] == ("jittor" if idx else "native"), "backend")
        for key in ("task", "checkpoint", "inputs", "dtype", "hardware", "lr"):
            require(row[key] == native[key], key)
        require(row["delta"]["used"] == 0, "forbidden path")
        if "qwen" in row["checkpoint"].lower():
            require(row["delta"]["original"] > 0, "no original call")
        if idx:
            require(row["fallback_before"] == row["fallback_after"] == 0, "fallback")
        t = row["step_seconds"]
        require(len(t) == 10 and row["warmup"] == 5 and all(np.isfinite(t)) and min(t) > 0, "times")
        times.append(median(t))
        require(row["peak_allocated_bytes"] > 0, "peak")
        if not idx:
            continue
        files = {p.name for p in dirs[0].glob("*.npy")}
        require({"initial.npy", "final.npy"} <= files, "missing checkpoints")
        require(files == {p.name for p in d.glob("*.npy")}, "array inventory")
        failures = {}
        for name in sorted(files | {"training_loss"}):
            a, b = ([np.asarray(r[name]) for r in (native,row)] if name == "training_loss"
                    else [np.load(p/name, allow_pickle=False, mmap_mode="r") for p in (dirs[0],d)])
            require(a.shape == b.shape and a.dtype == b.dtype, name)
            failures[name] = int(np.count_nonzero(~np.isclose(b,a,atol=1e-5,rtol=1e-4) | ~np.isfinite(a)))
        summaries = sorted(dirs[0].glob("*_logits.json"))
        if row["task"] in ("reward","prm"):
            require(all(f"{i}_logits.npy" in files for i in range(3)), "missing scores")
        elif row["task"] not in ("grpo","gspo"):
            require(len(summaries) >= 3, "missing logits")
        for path in summaries:
            ref = json.loads(path.read_text())
            result = json.loads((d/path.name).read_text())
            require(result["reference"] == ref["sha256"] and result["shape"] == ref["shape"], "reference")
            failures[path.name] = result["outside"]
        diffs[d.name] = {k:v for k,v in failures.items() if v}
    return dict(task=native["task"], median_ms=[v*1000 for v in times], A_over_C=times[0]/times[2],
                B_over_C=times[1]/times[2], peak_C_over_A=rows[2]["peak_allocated_bytes"]/native["peak_allocated_bytes"],
                outside=diffs, screen_only=True)


if __name__ == "__main__":
    import sys
    print(json.dumps(compare(sys.argv[1]), indent=2))

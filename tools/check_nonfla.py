"""Read one isolated A/B/C run. Report diagnostics separately from acceptance."""
from pathlib import Path
import json
import math
from statistics import median


def require(value, message):
    if not value:
        raise ValueError(message)


def check_inventory(native,files,logs):
    task=native["task"]
    keys={"pre","gradient","updated","lr","loss"}
    if task not in ("prm","reward"):
        keys.add("momentum")
    accumulation=2 if task in ("dpo","mpo","ppo") or (
        task in ("sft","cpo","orpo") and native.get("pair_batch")==1) else 1
    for key in keys:
        n=15*accumulation if key=="loss" else 15
        require({f"{i}_{key}.npy" for i in range(n)} <= files, "incomplete "+key)
    if task in ("prm","reward"):
        require({f"{i}_logits.npy" for i in range(15)} <= files,"incomplete scores")
        return
    n={"rloo":60,"gkd":30,"kto":60,"bco":30}.get(task,15*accumulation)
    if task in ("ppo","online_dpo","xpo","nash_md"):
        batches=native["inputs"]["batches"]
        require({entry[0] for entry in batches}==set(range(15)),"missing online step")
        for step in range(15):
            require({"policy","reference"} <= {entry[1] for entry in batches if entry[0]==step},
                    "missing policy or reference")
        n=len(batches)
    require(logs=={f"{i}_logits.json" for i in range(n)},"incomplete logit trace")


_VECTOR_TASKS = ("cpo", "bco", "kto", "orpo", "ppo")


def vector_owner(task):
    """Validate the installed ordinary scorer without modifying the trainer."""
    import sys
    from hashlib import sha256
    from trl.trainer import utils
    from jittor_trl_cuda import _cuda

    require(task in _VECTOR_TASKS, "unexpected score task")
    name = _cuda.COMPAT_TARGETS[task]
    module = sys.modules[name]
    fn = module.selective_log_softmax
    expected = _cuda._vector_score(utils.selective_log_softmax, sys.modules["torch"])
    require(getattr(fn, "__wrapped__", None) is utils.selective_log_softmax
            and fn.__code__ is expected.__code__ and fn.__globals__ is vars(_cuda)
            and getattr(fn, "_jittor_trl_vector", False), "unexpected vector score owner")
    digest = sha256(Path(module.__file__).read_bytes()).hexdigest()
    require(digest == (_cuda._PPO_DIGEST if task == "ppo" else _cuda.TARGETS[name]),
            "unexpected trainer source")
    return fn, name


def check_roles(idx,task,counts,*,vector_module=None,pair_batch=None):
    if vector_module is not None:
        require(idx == 1 and task in _VECTOR_TASKS
                and vector_module == f"trl.experimental.{task}.{task}_trainer",
                "unexpected vector module")
        # These are the locked 15-step runs. KTO includes a KL score for
        # each policy/reference forward. PPO scores one rollout, one
        # reference and two training microbatches per optimizer step.
        if task in ("cpo", "orpo"):
            require(type(pair_batch) is int and pair_batch in (1, 2), "unexpected pair batch")
            expected = 30 // pair_batch
        else:
            expected = {"kto": 60, "bco": 30, "ppo": 60}[task]
        require(set(counts) == {"vector_logp"} and type(counts["vector_logp"]) is int
                and counts["vector_logp"] == expected, "unexpected compatibility scoring calls")
        return
    plain_tasks=("rloo","grpo","gspo","openenv","nemo_gym","dpo","mpo")
    allowed={"vector_logp"} if idx==1 and task in plain_tasks else set()
    if idx == 1 and task in ("xpo", "nash_md") and counts:
        expected = 60 if task == "xpo" else 30
        allowed = {"vector_logp", "indexed_completion"}
        require(counts.get("vector_logp") == expected and 0 <= counts.get("indexed_completion", 0) <= expected // 2,
                "unexpected online compatibility calls")
    require(idx==2 or set(counts)<=allowed,"public operation outside C")
    require(idx!=2 or not {"vector_logp", "indexed_completion"}.intersection(counts),"baseline operation inside C")


# TRL 0.29.1 PPOTrainer.train logs these before the display callback rounds
# them. Throughput (eps) and wall time are not numerical training metrics.
PPO_METRICS = (
    "episode", "loss/policy_avg", "loss/value_avg", "lr", "objective/entropy",
    "objective/kl", "objective/non_score_reward", "objective/rlhf_reward",
    "objective/scores", "policy/approxkl_avg", "policy/clipfrac_avg",
    "policy/entropy_avg", "val/clipfrac_avg", "val/num_eos_tokens",
    "val/ratio", "val/ratio_var",
)


def ppo_metrics(history):
    """Keep the original precision and retain invalid numbers in strict JSON."""
    require(len(history) == 15, "incomplete PPO log history")
    rows = []
    for i, row in enumerate(history, 1):
        require(row["step"] == i and row["episode"] == 2*i, "PPO log order")
        values = {}
        for key in PPO_METRICS:
            value = row[key]
            require(type(value) in (int, float), f"invalid PPO input {key}")
            values[key] = value if math.isfinite(value) else str(value)
        rows.append(values)
    return rows


def compare_ppo_metrics(reference, actual):
    require(len(reference) == len(actual) == 15, "incomplete PPO metrics")
    failed = {}
    for i, (ref, got) in enumerate(zip(reference, actual), 1):
        require(set(ref) == set(got) == set(PPO_METRICS), "PPO metric names")
        require(ref["episode"] == got["episode"] == 2*i, "PPO episode order")
        for key in PPO_METRICS:
            x, y = ref[key], got[key]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (x, y)):
                failed[f"{i}_nonfinite_{key}"] = 1
            elif abs(y-x) > 1e-5 + 1e-4 * abs(x):
                failed[f"{i}_metric_{key}"] = 1
    return failed


def compare(folder):
    import numpy as np
    dirs = [Path(folder) / d for d in ("native", "base", "jittor")]
    rows = [json.loads((d / "result.json").read_text()) for d in dirs]
    native = rows[0]
    trajectory=native.get("status")=="trajectory_only"
    require(all(r.get("status")==native.get("status") for r in rows),"mixed recording modes")
    require(native.get("status") in (None,"trajectory_only","screening_completed"),"unsupported mode")
    times = []
    hits = []
    files = {p.name for p in dirs[0].glob("*.npy")}
    require({"initial.npy", "final.npy", "first_grad.npy"} <= files, "missing checkpoints")
    summary_names = {p.name for p in dirs[0].glob("*_logits.json")}
    if native["task"] in ("sft", "dpo", "mpo", "cpo", "orpo", "kto", "bco"):
        require((dirs[0]/"state.json").is_file(), "missing model fingerprint")
        for step in range(3):
            require(all(f"{step}_{key}.npy" in files for key in
                        ("gradient","momentum","updated","pre","lr","loss")), "missing trajectory")

    if trajectory:
        check_inventory(native,files,summary_names)
    diffs = {}
    for idx, (d, row) in enumerate(zip(dirs, rows)):
        require(row["nonfla"] and row["cuda_extension"] == (idx == 2), "invalid arm")
        require(row["backend"] == ("jittor" if idx else "native"), "backend")
        for key in ("task", "checkpoint", "inputs", "dtype", "hardware", "lr"):
            require(row[key] == native[key], key)
        require(row["delta"]["used"] == 0, "forbidden path")
        if "auxiliary" in row["delta"]:
            aux=row["delta"]["auxiliary"]
            require(aux["used"]==0,"forbidden auxiliary path")
            if "qwen" in row["checkpoint"].lower():
                require(aux["original"]>0,"no original auxiliary call")
        counts = row["delta"].get("public_calls")
        vector_module = row.get("compatibility_vector_module")
        if vector_module is not None:
            require(counts is not None, "missing compatibility scoring calls")
        if counts is not None:
            require(isinstance(counts, dict) and all(type(v) is int and v > 0 for v in counts.values()), "call counts")
            check_roles(idx,row["task"],counts,vector_module=vector_module,pair_batch=row.get("pair_batch"))
        hits.append(counts)
        require(row["dtype"] == "float32", "unexpected precision")
        require(row.get("scope") == native.get("scope"), "scope mismatch")
        require({p.name for p in d.glob("*_logits.json")} == summary_names, "logits inventory")
        if (dirs[0]/"state.json").exists():
            require((d/"state.json").is_file() and (d/"state.json").read_bytes() == (dirs[0]/"state.json").read_bytes(),
                    "model fingerprint")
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
        require(files == {p.name for p in d.glob("*.npy")}, "array inventory")
        failures = {}
        for name in sorted(files | {"training_loss"}):
            a, b = ([np.asarray(r[name]) for r in (native,row)] if name == "training_loss"
                    else [np.load(p/name, allow_pickle=False, mmap_mode="r") for p in (dirs[0],d)])
            require(a.shape == b.shape and a.dtype == b.dtype, name)
            failures[name] = int(np.count_nonzero(~np.isclose(b,a,atol=1e-5,rtol=1e-4) | ~np.isfinite(a)))
        if native["task"]=="openenv":
            reference,actual=[json.loads((p/"episodes.json").read_text()) for p in (dirs[0],d)]
            require(len(reference)==len(actual)==15,"episode count")
            require(reference==actual,"episode action or reward changed")
            if idx==2 and counts is not None:
                require(row["history_counts"]["hits"]==counts.get("rollout_history",0),"history count")
        if native["task"] in ("bco","kto"):
            ref_metrics,got_metrics=[json.loads((p/"unpaired.json").read_text()) for p in (dirs[0],d)]
            require(len(ref_metrics)==len(got_metrics)==15,"incomplete batch metrics")
            for i,(ref,actual) in enumerate(zip(ref_metrics,got_metrics)):
                require(set(ref)==set(actual) and bool(ref),"batch metric names")
                for key,x in ref.items():
                    y=actual[key]
                    require(np.isfinite(x) and np.isfinite(y),"non-finite metric")
                    if not np.isclose(y,x,atol=1e-5,rtol=1e-4):
                        failures[f"{i}_metric_{key}"]=1
        if native["task"] == "ppo":
            for arm in (native,row):
                require(arm["microbatch"]==1 and arm["accumulation"]==2 and arm["update_ticks"]==list(range(2,31,2)),"PPO updates")
                require(len(arm["inputs"]["batches"]) == (75 if trajectory else 15),"PPO logits")
                if trajectory:
                    for name in ("micro_pre", "micro_grad"):
                        require(all(f"{i}_{name}.npy" in files for i in range(30)), "incomplete "+name)
            failures.update(compare_ppo_metrics(native["ppo_metrics"], row["ppo_metrics"]))
            a,b = [np.asarray(r["losses"]) for r in (native,row)]
            require(a.shape == b.shape == (30,), "incomplete PPO loss trace")
            failures["losses"] = int(np.count_nonzero(~np.isclose(b,a,atol=1e-5,rtol=1e-4) | ~np.isfinite(a)))
            if idx==2 and counts is not None:
                require(row["critic_reuse"]["hits"] == counts.get("critic_reuse",0), "incorrect reuse count")
        summaries = sorted(dirs[0].glob("*_logits.json"))
        if row["task"] in ("reward","prm"):
            require(all(f"{i}_logits.npy" in files for i in range(3)), "missing scores")
        elif row["task"] not in ("grpo","gspo"):
            require(len(summaries) >= 3, "missing logits")
        for path in summaries:
            ref = json.loads(path.read_text())
            result = json.loads((d/path.name).read_text())
            require(result["reference"] == ref["sha256"] and result["shape"] == ref["shape"], "reference")
            require((result["atol"], result["rtol"]) == (1e-5, 1e-4), "changed tolerances")
            require(np.isfinite(result["max_abs"]) and result["max_abs"] >= 0, "invalid error")
            require(type(result["outside"]) is int and 0 <= result["outside"] <= np.prod(ref["shape"]), "invalid count")
            failures[path.name] = result["outside"]
        diffs[d.name] = {k:v for k,v in failures.items() if v}
    if trajectory:
        return dict(task=native["task"], trajectory_only=True, outside=diffs,
                    public_calls=hits, numerical_pass=not any(diffs.values()))
    return dict(task=native["task"], median_ms=[v*1000 for v in times], A_over_C=times[0]/times[2],
                B_over_C=times[1]/times[2], peak_C_over_A=rows[2]["peak_allocated_bytes"]/native["peak_allocated_bytes"],
                outside=diffs, public_calls=hits, screen_only=True,
                attribution_ready=bool(hits[2]) and not any(diffs.values()),
                candidate_screen_pass=not diffs["jittor"] and times[0] > times[2] and
                    rows[2]["peak_allocated_bytes"] <= 1.05*native["peak_allocated_bytes"])


if __name__ == "__main__":
    import sys
    print(json.dumps(compare(sys.argv[1]), indent=2))

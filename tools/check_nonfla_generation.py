"""Three-arm generation check. Scoring through the independent judge is separate."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(folder, dataset):
    root=Path(folder)
    arms=("native","base","jittor")
    raw=[(root/name/"result.json").read_bytes() for name in arms]
    rows=[json.loads(item) for item in raw]
    native=rows[0]
    prompts=[r["pair"]["chosen"][0]["content"] for r in json.loads(Path(dataset).read_text())["rows"]]
    require(len(prompts)==30 and native["prompts"]==prompts,"unexpected prompts")
    require(len(native["inputs"])==15,"incomplete input batches")
    for batch in native["inputs"]:
        for field in ("input_ids","attention_mask"):
            require(len(batch[field])==2 and all(len(x)==256 for x in batch[field]),"input layout")
    timings=[]
    different={}
    for i,row in enumerate(rows):
        require(row["status"]=="generation_only" and row["task"]=="evaluation","wrong task")
        require(row["backend"]==("jittor" if i else "native"),"backend")
        require(row["nonfla"] is True and row["cuda_extension"] is (i==2),"wrong arm")
        require(row["delta"]["used"]==0 and not row["static_generation"],"private fast path")
        if "generation_walk" in row["delta"]:
            walk = row["delta"]["generation_walk"]
            require(i == 2 and isinstance(walk, dict), "unexpected traversal")
            require(all(type(walk.get(k)) is int and walk[k] > 0 for k in ("hits", "count"))
                    and type(walk.get("fallback")) is int and walk["fallback"] == 0,
                    "invalid traversal evidence")
        require(not row["grouped_hits"] and not row["norm_calls"],"private dispatch")
        if "qwen" in row["checkpoint"].lower():
            require(row["delta"]["original"]>0 and row["delta"]["recurrent"]>0,"missing reference")
        if i:
            require(row["fallback_before"]==row["fallback_after"]==0,"backend fallback")
        if i!=2:
            require(not row["delta"].get("decode"),"public decode outside C")
        for key in ("checkpoint","scope","hardware","inputs","prompts","model"):
            require(row[key]==native[key],key)
        require(row["dtype"]=="float32" and row["iterations"]==10 and row["warmup"]==5,"settings")
        require(row["peak_allocated_bytes"]>0,"peak")
        require(len(row["answers"])==15,"answer count")
        for batch in row["answers"]:
            require(len(batch["text"])==len(batch["ids"])==2,"answer pairs")
            require(all(type(t) is str and t.strip() for t in batch["text"]),"empty answer")
            require(all(0<len(xs)<=16 and all(type(t) is int and t>=0 for t in xs)
                        for xs in batch["ids"]),"invalid token ids")
        stages=row["stages_s"]
        require(len(stages)==len(row["step_seconds"])==10,"steps")
        for values,step in zip(stages,row["step_seconds"]):
            require(len(values)==4 and all(math.isfinite(x) and x>0 for x in values),"times")
            require(values[1]==step and math.isclose(sum(values[:3]),values[3],abs_tol=1e-8),"stage sum")
        require(median(row["step_seconds"])==row["median_step_seconds"],"median")
        timings.append([1000*median(x) for x in zip(*stages)])
        if i:
            different[arms[i]]=[j for j,(x,y) in enumerate(zip(native["answers"],row["answers"])) if x!=y]
    a,b,c=timings
    return dict(model=native["model"],hashes=[hashlib.sha256(x).hexdigest() for x in raw],
                stages_ms=timings,peak_ratio=rows[2]["peak_allocated_bytes"]/native["peak_allocated_bytes"],
                generated_match=not any(different.values()),different_batches=different,
                generated_faster=c[1]<a[1] and c[3]<a[3],A_over_C=a[1]/c[1],B_over_C=b[1]/c[1],
                decode=rows[2]["delta"].get("decode"),judge_pending=True,screen_only=True)


if __name__=="__main__":
    import sys
    print(json.dumps(compare(*sys.argv[1:]),indent=2))

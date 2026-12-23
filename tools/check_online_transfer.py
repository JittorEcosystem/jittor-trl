"""Check installed online scoring methods with independent native TRL logits and gradients."""
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace
import json
import sys
import numpy as np


def main(arm, scratch, output):
    import torch
    jt = None
    if arm == "candidate":
        import jittor as jt
        import jittor_trl_cuda
        jittor_trl_cuda.enable()
    else:
        assert arm == "native" and "jittor" not in sys.modules
    from trl.experimental.online_dpo.online_dpo_trainer import OnlineDPOTrainer
    from trl.experimental.xpo.xpo_trainer import selective_log_softmax as xpo
    from trl.experimental.nash_md.nash_md_trainer import selective_log_softmax as nash
    for op in (OnlineDPOTrainer._forward,xpo,nash):
        assert bool(getattr(op,"_jittor_trl_cuda",False)) == bool(jt)
    rng = np.random.default_rng(169)
    with jt.runtime.scope(use_cuda=1,backend_fallback="error") if jt else nullcontext():
        for idx,(b,n,v,keep) in enumerate(((1,3,513,0),(3,7,8195,4),(5,31,513,8),(1,2,49280,1))):
            tokens = rng.integers(0,v,(b,n+8),dtype="int64")
            ids = torch.tensor(tokens,device="cuda",dtype=torch.int64)
            mask = torch.ones_like(ids)
            vision = {"image_grid_thw": mask}
            raw = rng.integers(-64,65,(b,keep+n,v),dtype="int32").astype("f")/16
            for dtype in ("float32","float16","bfloat16"):
                for name in ("online_dpo","xpo","nash_md"):
                    x = torch.tensor(raw,device="cuda",dtype=getattr(torch,dtype),requires_grad=True)
                    def model(inputs, **kw):
                        assert kw["image_grid_thw"] is mask
                        np.testing.assert_array_equal(inputs.cpu().numpy(),tokens[:,8-keep:])
                        return SimpleNamespace(logits=x)
                    with jittor_trl_cuda.count_calls() if jt else nullcontext({}) as counts:
                        if name == "online_dpo":
                            y = OnlineDPOTrainer._forward(SimpleNamespace(max_length=keep+n),model,
                                ids[:,:8],mask[:,:8],ids[:,8:],mask[:,8:],vision)
                        else:
                            op = xpo if name=="xpo" else nash
                            y = op(x[:,keep:],ids[:,8:])
                        y.float().sum().backward()
                        data = {"score":y.detach(),"grad":x.grad}
                        data = {k:a.float().cpu().numpy() for k,a in data.items()}
                    if jt:
                        assert counts == {"logp":1,"logp_backward":1}
                        assert jt.core.backend_fallback_count() == 0
                    row = dict(shape=[b,n,v],kept=keep,dtype=dtype,op=name,calls=counts)
                    for k,value in data.items():
                        assert np.isfinite(value).all()
                        path = scratch/f"{idx}-{dtype}-{name}-{k}.npy"
                        if jt:
                            a = np.load(path,allow_pickle=False)
                            assert a.shape == value.shape
                            diff = np.abs(a-value)
                            row[k] = dict(max_abs=float(diff.max()),outside=int((diff>1e-5+1e-4*np.abs(a)).sum()))
                        else:
                            np.save(path,value)
                    with output.open("a") as stream:
                        print(json.dumps(row),file=stream)


if __name__ == "__main__":
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))

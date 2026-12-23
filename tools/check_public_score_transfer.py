"""Paired device check for installed TRL score entry points, independent of a checkpoint."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import numpy as np


def cases():
    for b, n, v in ((1,31,513), (3,63,8195), (5,255,513), (1,256,8195),
                    (3,257,513), (5,513,513), (1,31,49280), (1,31,248320), (1,31,262144)):
        for precision in ("float32", "float16", "bfloat16"):
            yield b, n, v, precision


def main(arm, scratch, output):
    import torch
    assert arm in ("native","candidate") and torch.cuda.device_count() == 1
    jt = None
    if arm == "candidate":
        import jittor as jt
        import jittor_trl_cuda
        from jittor.compat.module_patcher import install_module_patches
        jittor_trl_cuda.enable()
        assert install_module_patches(expected_entry_points=("jittor_trl","jittor_transformers")).ok
        assert issubclass(torch.Tensor,jt.Var)
    else:
        assert "jittor" not in sys.modules
    from trl.trainer.dpo_trainer import selective_log_softmax as selected
    from trl.experimental.orpo.orpo_trainer import ORPOTrainer
    causal = ORPOTrainer.get_batch_logps
    for op in (selected,causal):
        assert bool(getattr(op,"_jittor_trl_cuda",False)) == (arm == "candidate")
    rng = np.random.default_rng(2718)
    with jt.runtime.scope(use_cuda=1,backend_fallback="error") if jt else nullcontext():
        for idx,(b,n,v,precision) in enumerate(cases()):
            # Round inputs exactly representably in all three formats.
            raw = rng.integers(-64,65,(n,b,v)).astype("f") / 16
            labels = rng.integers(0,v,(b,n),dtype="int64")
            for name in ("selected","sum","mean"):
                ids = labels.copy()
                if name != "selected":
                    ids[:,2::5] = -100
                ids = torch.tensor(ids,device="cuda",dtype=torch.int64)
                x = torch.tensor(raw,dtype=getattr(torch,precision),device="cuda",requires_grad=True)
                with jittor_trl_cuda.count_calls() if jt else nullcontext({}) as counts:
                    logits = x.transpose(0,1)
                    y = selected(logits,ids) if name=="selected" else causal(logits,ids,name=="mean")
                    y.float().sum().backward()
                    data = {"score":y.detach().float().cpu().numpy(),"grad":x.grad.detach().float().cpu().numpy()}
                if jt:
                    assert counts.get("logp") == counts.get("logp_backward") == 1, counts
                    assert jt.core.backend_fallback_count() == 0
                row = dict(case=idx,shape=[b,n,v],precision=precision,op=name,calls=counts)
                for key,value in data.items():
                    assert np.isfinite(value).all()
                    path = scratch/f"{idx}-{name}-{key}.npy"
                    if jt:
                        a = np.load(path,mmap_mode="r",allow_pickle=False)
                        assert a.shape == value.shape
                        diff = np.abs(value-a)
                        row[key] = dict(max_abs=float(diff.max()),outside=int((diff>1e-5+1e-4*np.abs(a)).sum()))
                    else:
                        with path.open("xb") as stream:
                            np.save(stream,value,allow_pickle=False)
                with output.open("a") as stream:
                    print(json.dumps(row),file=stream)


if __name__ == "__main__":
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))

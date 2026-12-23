"""Exercise the installed ORPO method against native TRL with distinct loss masks."""
from contextlib import nullcontext
from types import SimpleNamespace
import sys
import json
from pathlib import Path
import numpy as np


def main(arm, scratch, out):
    import torch
    jt = None
    if arm == "candidate":
        import jittor as jt
        import jittor_trl_cuda
        jittor_trl_cuda.enable()
    from trl.experimental.orpo.orpo_trainer import ORPOTrainer
    assert bool(getattr(ORPOTrainer.concatenated_forward, "_jittor_trl_cuda", False)) == bool(jt)
    rng = np.random.default_rng(201)
    with jt.runtime.scope(use_cuda=1,backend_fallback="error") if jt else nullcontext():
        trainer = object.__new__(ORPOTrainer)
        trainer.is_encoder_decoder = trainer.aux_loss_enabled = False
        trainer.padding_value = 0
        trainer.accelerator = SimpleNamespace(device="cuda",num_processes=1)
        for idx,(b,n,v) in enumerate(((1,31,513),(3,63,8195),(5,257,513),(1,31,49280))):
            shape = (2*b,n)
            ids = rng.integers(0,v,shape,dtype="int64")
            mask = np.ones_like(ids)
            mask[::2,-3:] = 0
            targets = rng.integers(0,v,shape,dtype="int64")
            targets[:,::3] = -100
            def device(x):
                return torch.tensor(x,device="cuda",dtype=torch.int64)
            joined = dict(concatenated_input_ids=device(ids),concatenated_attention_mask=device(mask),
                          concatenated_labels=device(targets))
            trainer.concatenated_inputs = lambda *a,**kw: joined
            raw = rng.standard_normal((*shape,v),dtype="f")
            x = torch.tensor(raw,device="cuda",requires_grad=True)
            def model(*a,**kw):
                return SimpleNamespace(logits=x)
            with jittor_trl_cuda.count_calls() if jt else nullcontext({}) as calls:
                left,right,cl,rl,nll = trainer.concatenated_forward(model,dict(chosen_labels=device(targets[:b])))
                loss = nll + .7*left.sum() - .2*right.sum()
                loss.backward()
                assert cl.shape == rl.shape and tuple(cl.shape) == (b,n-1,v)
                results = dict(left=left,right=right,nll=nll,grad=x.grad)
                values = {k:t.detach().cpu().numpy() for k,t in results.items()}
            if jt:
                assert calls == dict(dual_scores=1,dual_scores_backward=1), calls
                assert jt.core.backend_fallback_count() == 0
            row = dict(shape=[b,n,v],calls=calls)
            for k,x in values.items():
                assert np.isfinite(x).all()
                path = scratch/f"{idx}-{k}.npy"
                if jt:
                    a = np.load(path)
                    assert a.shape == x.shape, (a.shape,x.shape)
                    d = np.abs(a-x)
                    row[k] = dict(max_abs=float(d.max()),outside=int((d>1e-5+1e-4*np.abs(a)).sum()))
                else:
                    np.save(path,x)
            with out.open("a") as stream:
                print(json.dumps(row),file=stream)


if __name__ == "__main__":
    main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))

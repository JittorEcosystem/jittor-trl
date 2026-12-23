from types import SimpleNamespace as NS
import numpy as np
import pytest
from jittor_trl_cuda.paired import _eligible, _averages


def test_arbitrary_pairs():
    a = np.array([[1,3,1,1],[0,0,0,0],[3,5,0,1],[2,2,0,1],[4,2,1,1],[0,0,0,0]],dtype='f')
    assert _averages(a)=={'entropy':2.5,'logits/chosen':4,'logits/rejected':2,'mean_token_accuracy':.5}
    b = _averages(a*0)
    assert np.isnan(b["entropy"]) and b["mean_token_accuracy"]==0


def test_scope_eligibility():
    torch = NS(float32='f',int64='i')
    dev = NS(type='cuda')
    m = NS(training=True)
    o = NS(model=m,precompute_ref_logps=True,use_liger_kernel=False,use_weighting=False,
           ld_alpha=None,accelerator=NS(num_processes=1),f_divergence_type="reverse_kl",
           loss_types=['sigmoid'],loss_weights=[.6])
    args = {k:NS(dtype='i',ndim=2,device=dev,shape=(10,31),numel=lambda:310)
            for k in ('input_ids','completion_mask','attention_mask')}
    for k in ('ref_chosen_logps','ref_rejected_logps'):
        args[k] = NS(dtype='f',device=dev,shape=(5,),requires_grad=False)
    assert _eligible(o,m,args,torch)
    for owner,key,value in [(o,'use_weighting',True),(o,'ld_alpha',.2),(o,'loss_types',['sigmoid','sft']),
                            (m,'training',False),(o,'precompute_ref_logps',False),
                            (o.accelerator,'num_processes',2),(args['input_ids'],'shape',(3,31)),
                            (args['completion_mask'],'dtype','f'),(args['ref_rejected_logps'],'requires_grad',True)]:
        old=getattr(owner,key)
        setattr(owner,key,value)
        assert not _eligible(o,m,args,torch)
        setattr(owner,key,old)

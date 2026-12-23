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


@pytest.mark.parametrize("batch,length", [(2, 2), (6, 31), (10, 257)])
def test_predictor_alignment_and_score_backward(monkeypatch, batch, length):
    from jittor_trl_cuda import paired, _cuda_ops
    calls = []
    class Array(np.ndarray):
        def contiguous(self):
            return self.copy()
        def detach(self):
            return self
    class Function:
        @classmethod
        def apply(cls, *args):
            ctx = NS()
            ctx.save_for_backward = lambda *vals: setattr(ctx, 'saved_tensors', vals)
            calls.append((cls, ctx))
            return cls.forward(ctx, *args)
    torch = NS(autograd=NS(Function=Function))
    labels = np.arange(batch*length).reshape(batch, length).view(Array)
    labels[::2, -1] = -100
    x = object()
    invalid = np.zeros((batch, length-1), dtype=np.int32)
    def fake_rows(jt, logits, ids):
        assert logits is x
        np.testing.assert_array_equal(ids, labels[:, 1:])
        return np.maximum(ids, 0), ids+7, invalid, ids
    monkeypatch.setattr(paired, "_rows", fake_rows)
    def backward(t, jt, logits, ids, norm, maxima, grad, causal, log_softmax):
        assert logits is x and causal and not log_softmax and norm is maxima
        np.testing.assert_array_equal(norm, labels[:, 1:] + 7)
        np.testing.assert_array_equal(ids, labels[:, 1:])
        return grad
    monkeypatch.setattr(_cuda_ops, "_selected_backward", backward)
    score = paired._paired_score(torch, None)
    values, rows = score(x, labels)
    np.testing.assert_array_equal(values, np.maximum(labels[:, 1:], 0).sum(-1))
    np.testing.assert_array_equal(rows, labels[:, 1:])
    cls, ctx = calls[0]
    assert cls.backward(ctx, "gradient") == ("gradient", None, None, None)
    invalid[-1,-1] = 1
    with pytest.raises(IndexError, match="outside vocabulary"):
        score(x, labels)
    assert len(calls) == 1

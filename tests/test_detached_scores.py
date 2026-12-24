from contextlib import nullcontext
from types import SimpleNamespace as NS
import pytest
from jittor_trl_cuda import _cuda_ops as ops


@pytest.mark.parametrize("grad,width,dtype,invalid", [
    (False, 8192, "fp32", False), (False, 8192, "fp32", True),
    (True, 8192, "fp32", False), (False, 8193, "fp32", False),
    (False, 8192, "fp16", False), (False, 4096, "fp32", False)])
def test_frozen_ordered_scores(monkeypatch, grad, width, dtype, invalid):
    calls = []
    class Function:
        @staticmethod
        def apply(x, labels):
            return "autograd"
    class Labels:
        def __getitem__(self, item):
            assert item == (slice(None),slice(1,None))
            return NS(contiguous=lambda:"shifted")
    x = NS(dtype=dtype,shape=(3,17,width),requires_grad=grad,contiguous=lambda:"rows")
    torch = NS(float32="fp32", autograd=NS(Function=Function), no_grad=nullcontext)
    def rows(jt, x, labels, shifted):
        assert (x,labels,shifted)==("rows","shifted",True)
        calls.append("score")
        return 1, None, NS(max=lambda:NS(item=lambda:invalid))
    monkeypatch.setattr(ops, "selected_rows", rows)
    monkeypatch.setattr(ops, "sequence_sum", lambda *_:NS(
        sync=lambda:calls.append("sync"),detach=lambda:"frozen"))
    apply = ops.operation(torch,None,causal=True,ordered=True)
    if invalid:
        with pytest.raises(IndexError):
            apply(x, Labels())
        assert calls == ["score"]
    elif not grad and dtype=="fp32" and width==8192:
        assert apply(x,Labels()) == "frozen"
        assert calls == ["score","sync"]
    else:
        assert apply(x,Labels()) == "autograd"
        assert not calls

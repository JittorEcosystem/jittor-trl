"""Dispatch boundaries for optional CUDA scores and entropy."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from dpo_scores import _route
from sft_entropy import _operation

@pytest.mark.parametrize('shape,active', [
    ((1,31,32003),True), ((3,127,49153),True), ((8,65,16384),True),
    ((2,257,151936),True), ((4,0,8192),False), ((1,4,511),False),
    ((2,65536,512),False), ((8,2048,262144),False)])
def test_logprob_route(shape,active):
    t=NS(float32='fp32',int64='long')
    dev=NS(type='cuda')
    x=NS(dtype='fp32',device=dev,shape=shape,ndim=3,is_contiguous=lambda:True)
    ids=NS(device=dev,dtype='long',shape=shape[:2])
    route=_route(lambda *_:False,lambda *_:True,t)
    assert route(x,ids) is active
    ids.shape=(*shape[:2],2)
    assert not route(x,ids)
    ids.shape=shape[:2]
    x.is_contiguous=lambda:False
    assert not route(x,ids)

@pytest.mark.parametrize('shape', [(1,31,32003),(3,127,49153),(8,65,16384)])
def test_entropy_shape(shape):
    t=NS(float32='fp32',is_grad_enabled=lambda:False)
    x=NS(device=NS(type='cuda'),dtype='fp32',shape=shape,ndim=3)
    x.detach=x.contiguous=lambda:x
    def emit(out,dtype,inputs,**kw):
        assert inputs==[x] and dtype=='float32' and kw['backend']=='cuda'
        return NS(detach=lambda:tuple(out))
    assert _operation(t,NS(code=emit),lambda *_:None)(logits=x)==shape[:-1]


@pytest.mark.parametrize("shifted", [True, False])
def test_ordered_row_stride_and_ignore_semantics(shifted):
    from jittor_trl_cuda._cuda_ops import selected_rows
    index = NS(shape=(3, 127))
    x = NS()
    def emit(shapes, dtypes, inputs, backend, cuda_src):
        assert backend == "cuda" and inputs == [x, index]
        assert shapes == [index.shape]*3
        mode = str(shifted).lower()
        assert f"({mode} ? r+r/stride : r)" in cuda_src
        assert f"if({mode} && idx==-100)" in cuda_src
        assert "invalid[r]=bad" in cuda_src
        return (1, 2, 3)
    assert selected_rows(NS(code=emit), x, index, shifted=shifted) == (1, 2, 3)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("amp", [False, True])
def test_general_score_target_guard_precedes_vocabulary_loads(causal, dtype, amp):
    from jittor_trl_cuda._cuda_ops import operation

    class Labels:
        shape = (3, 5)

        def __getitem__(self, index):
            assert causal and index == (slice(None), slice(1, None))
            return self

        def contiguous(self):
            return self

    class Inspect(Exception):
        pass

    def emit(shapes, dtypes, inputs, backend, cuda_src):
        assert backend == "cuda"
        assert shapes == [Labels.shape] * 4
        assert dtypes == ["float32" if amp else dtype, "float32", "float32", "int32"]
        guard, loads = cuda_src.split("const in0_type *row=")
        assert "if(idx<0 || idx>=width)" in guard
        assert f"invalid[r]=!({str(causal).lower()} && idx==-100);" in guard
        assert "norm[r]=maxima[r]=0.f;" in guard and "y[r]=out0_type(0.f);" in guard
        assert "return;" in guard and "__syncthreads" not in guard
        assert "invalid[r]=0;" in loads
        raise Inspect

    x = NS(shape=(3, 6, 513), dtype=dtype, device=NS(type="cuda"))
    x.contiguous = lambda: x
    torch = NS(float32="float32", float16="float16", bfloat16="bfloat16",
               is_autocast_enabled=lambda: amp, autograd=NS(Function=object))
    # Intercept code emission without claiming this exercises CUDA.
    class Function:
        @classmethod
        def apply(cls, *args):
            return cls.forward(NS(), *args)
    torch.autograd.Function = Function
    with pytest.raises(Inspect):
        operation(torch, NS(code=emit), causal=causal)(x, Labels())

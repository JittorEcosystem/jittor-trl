"""Contract checks for the source-pinned XPO and Nash-MD completion slice."""
from types import SimpleNamespace as NS
import numpy as np
import pytest
from jittor_trl_cuda.online_memory import _completion_call, _CompletionRows


class Ids(np.ndarray):
    device = NS(type="cuda")


class Decoder:
    def __init__(self):
        self.calls = []

    def forward(self, ids, *, attention_mask, logits_to_keep=0):
        self.calls.append(logits_to_keep)
        return NS(logits=ids[:, -logits_to_keep:, None] * 3)

    __call__ = forward


def batch(b, n):
    x = np.arange(b*n, dtype=np.int64).reshape(b, n).view(Ids)
    return dict(input_ids=x, attention_mask=(x % 4 != 0))


def score(owner, model, *args):
    *data, context = args
    return [m(d["input_ids"], attention_mask=d["attention_mask"]).logits[:, context-1:-1]
            for m in (model, owner.ref_model) for d in data]


def counters():
    return dict(calls=0, skipped_rows=0, fallback=0)


@pytest.mark.parametrize("b,n,p", [(1,3,2), (3,13,9), (5,259,128)])
@pytest.mark.parametrize("pairs", [1,2])
def test_completion_slice(b, n, p, pairs):
    owner = NS(model=Decoder(), ref_model=Decoder())
    data = [batch(b,n+i) for i in range(pairs)]
    expected = score(owner, owner.model, *data, p)
    counts = counters()
    actual = _completion_call(score, owner, owner.model, owner.ref_model, p,
                              counts, NS(int64=np.int64), data)
    for a,e in zip(actual,expected,strict=True):
        np.testing.assert_array_equal(a,e)
    assert counts == dict(calls=2*pairs, skipped_rows=2*pairs*b*(p-1), fallback=0)
    for m in (owner.model,owner.ref_model):
        assert m.calls == [0]*pairs+[n+i-p+1 for i in range(pairs)]


@pytest.mark.parametrize("case", ["owner","reference","shared","missing","unknown",
                                  "mask","dtype","short","empty","boolean","device"])
def test_decline_before_partial_execution(case):
    a,b = Decoder(), Decoder()
    owner = NS(model=a,ref_model=b)
    d = batch(2,9)
    p = 3
    if case=="owner":owner.model=Decoder()
    if case=="reference":owner.ref_model=Decoder()
    if case=="shared":owner.ref_model=b=a
    if case=="missing":owner.ref_model=b=None
    if case=="unknown":b.forward=lambda x, **kwargs: None
    if case=="mask":d["attention_mask"]=None
    if case=="dtype":d["input_ids"]=d["input_ids"].astype("f")
    if case=="short":p=1
    if case=="empty":p=9
    if case=="boolean":p=True
    if case=="device":d["input_ids"].device=NS(type="cpu")
    counts=counters()
    result = _completion_call(lambda *a:a,owner,a,b,p,counts,NS(int64=np.int64),[d])
    assert result == (owner,a,d,p)
    assert counts==dict(calls=0,skipped_rows=0,fallback=1)


def test_reject_unexpected_access_and_wrong_output():
    with pytest.raises(RuntimeError,match="slice"):
        _CompletionRows(np.ones((1,3,4)),3).logits[:, 1:-1]
    class Wrong(Decoder):
        def __call__(self, ids, **kwargs):
            return NS(logits=ids[:,:,None])
    o=NS(model=Wrong(),ref_model=Decoder())
    with pytest.raises(RuntimeError,match="honor"):
        _completion_call(score,o,o.model,o.ref_model,3,counters(),NS(int64=np.int64),[batch(1,6)])

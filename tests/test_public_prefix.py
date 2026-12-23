import sys
from types import SimpleNamespace as Obj
import pytest
from test_shared_prefix import Core,Tensor
from jittor_trl_cuda.prefix import shared_prefix


class Model(Core):
    def modules(self):
        return (self,self.body.norm)


@pytest.mark.parametrize("change",["input","weight","random","step","detach","hook","past","disabled",
                                   "mode_token","param_replace","norm_replace","stochastic"])
def test_prefix(monkeypatch,change):
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor))
    shared=Tensor(b"w")
    a,b=Model(shared,2),Model(shared,3)
    step=[0]
    b.body.norm.weight.requires_grad=True
    state=[0]
    marker=lambda core:(state[0],getattr(core,"extra",None))
    with shared_prefix(a,b,a.body.norm,b.body.norm,step=lambda:step[0],state_token=marker) as stats:
        x=Tensor(b"abc")
        assert a.forward(x).last_hidden_state==b"abcabc"
        assert b.forward(x).last_hidden_state==b"abcabcabc"
        assert b.calls==0
        kw={}
        if change=="input":x.data=b"def"
        if change=="step":step[0]+=1
        if change=="random":state[0]+=1
        if change=="weight":shared._version+=1
        if change=="detach":shared.requires_grad=True
        if change=="past":kw["past_key_values"]=object()
        if change=="disabled":kw["use_cache"]=True
        if change=="hook":b._forward_hooks={0:object()}
        if change=="mode_token":b.extra=3
        if change=="param_replace":b.weight=Tensor(b"w")
        if change=="norm_replace":b.body.norm=type(b.body.norm)(4)
        if change=="stochastic":b.p=0.3
        b.forward(x,**kw)
        assert b.calls==1 and stats["hits"]==1
    assert "forward" not in vars(a) and "forward" not in vars(b)


def test_prefix_rejects_independent_weights(monkeypatch):
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor))
    a,b=Model(Tensor(b"a"),2),Model(Tensor(b"a"),3)
    with pytest.raises(ValueError):
        with shared_prefix(a,b,a.body.norm,b.body.norm,step=lambda:0,state_token=lambda m:0):
            pass

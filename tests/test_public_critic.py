import sys
from types import SimpleNamespace as NS
import pytest
from test_frozen_critic import Core, Tensor
from jittor_trl_cuda.critic import critic_cache


@pytest.mark.parametrize("change", ["ids","mask","step","rng","weight","buffer","replace","grad",
                                    "past","cache","output","mode","hook","dropout","new_parameter"])
def test_critic_public_scope(monkeypatch,change):
    monkeypatch.setitem(sys.modules,"torch",NS(Tensor=Tensor))
    core=Core()
    clock=[0,0]
    kw=dict(input_ids=Tensor(b"ab"),attention_mask=Tensor(b"11"),output_hidden_states=True)
    with critic_cache(core,core,step=lambda:clock[0],state_token=lambda:clock[1]) as counts:
        first=core.forward(**kw)
        assert core.forward(**kw) is first
        if change=="ids": kw["input_ids"].values=b"cc"
        if change=="mask": kw["attention_mask"].values=b"01"
        if change=="step": clock[0]+=1
        if change=="rng": clock[1]+=1
        if change=="weight": core.w._version+=1
        if change=="buffer": core.b._version+=1
        if change=="replace": core.w=Tensor(b"xy")
        if change=="grad": core.w.requires_grad=True
        if change=="past": kw["past_key_values"]=object()
        if change=="cache": kw["use_cache"]=True
        if change=="output": first.hidden_states[0]._version+=1
        if change=="mode": core.training=True
        if change=="hook": core._forward_hooks={1:object()}
        if change=="dropout": core.p=.1
        if change=="new_parameter": core.parameters=lambda:(core.w,core.b)
        assert core.forward(**kw) is not first
        assert core.calls==2 and counts["hits"]==1
    assert "forward" not in vars(core)


def test_reject_different_backbones(monkeypatch):
    monkeypatch.setitem(sys.modules,"torch",NS(Tensor=Tensor))
    with pytest.raises(ValueError):
        with critic_cache(Core(),Core(),step=lambda:0,state_token=lambda:0):
            pass


def test_recorder_guard(monkeypatch):
    from types import ModuleType
    from contextvars import ContextVar
    from jittor_trl_cuda.critic import _inactive_recorders
    owner=ModuleType("transformers.utils.output_capturing")
    monkeypatch.setitem(sys.modules,owner.__name__,owner)
    owner._active_collector=ContextVar('active',default=None)
    exec("""def install_output_capuring_hook(key):
    def output_capturing_hook():
        return key
    return output_capturing_hook
""",vars(owner))
    hook=owner.install_output_capuring_hook("hidden_states")
    records=[]
    assert _inactive_recorders(owner,{0:hook},records)
    assert records==[(id(owner),hook,("hidden_states",))]
    assert not _inactive_recorders(owner,{0:hook,1:lambda:None},[])
    owner._active_collector.set({})
    assert not _inactive_recorders(owner,{0:hook},[])

from contextlib import contextmanager
from types import SimpleNamespace as NS
import sys,pytest
from test_public_prefix import Model, Tensor
from jittor_trl_cuda import paired
from jittor_trl_cuda.prefix import reference_features
@pytest.mark.parametrize("mode",["valid","fallback","auxiliary","mutation"])
def test_kto_training_modes(monkeypatch,mode):
    grad=False
    @contextmanager
    def on():
        nonlocal grad
        old=grad
        grad=True
        try: yield
        finally: grad=old
    torch=NS(Tensor=Tensor,is_grad_enabled=lambda:grad,enable_grad=on)
    monkeypatch.setitem(sys.modules,"torch",torch)
    core=Model(Tensor(b"w"),2)
    core.training=True
    norm=core.body.norm
    norm.weight.requires_grad=True
    seen=[]
    class Net:
        model=core
        training=True
        def __call__(self,x):
            seen.append(grad)
            v=core.forward(x,use_cache=False)
            return NS(logits=NS(detach=lambda:v.last_hidden_state))
    owner=NS(model=Net(),ref_model=None,calculate_KL=True)
    stats=dict(calls=0,fallback=0)
    # Isolate the branch decision from actual module enumeration.
    monkeypatch.setattr(paired,"_unsafe_unpaired",lambda *a:mode=="fallback")
    def original(model,x):
        return model(x)
    kl=paired._kl_call(owner,original,torch,stats,())
    score=paired._UnpairedView(owner,torch,dict(calls=0)).model
    recording=True
    with reference_features(core,norm,recording=lambda:recording,state_token=lambda m:0,capacity=4,auxiliary_scores=mode=="auxiliary",deterministic=True) as cache:
        for name in (b"abc",b"def",b"ghi"):
            score(Tensor(name))
        assert not grad and cache["stored"]==(0 if mode=="auxiliary" else 3)
        recording=False
        with on():
            core.forward(Tensor(b"abc"),use_cache=False)
        if mode=="mutation":core.weight._version+=1
        calls=core.calls
        kl(owner.model,Tensor(b"def"))
        assert not grad and seen[-1]==(mode!="fallback")
        assert stats==dict(calls=int(mode!="fallback"),fallback=int(mode=="fallback"))
        assert core.calls-calls==int(mode!="valid")
        assert cache["hits"]==int(mode=="valid")
    assert "forward" not in vars(core)

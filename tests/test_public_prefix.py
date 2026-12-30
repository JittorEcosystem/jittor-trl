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


def test_history_live_scale_and_eviction(monkeypatch):
    from jittor_trl_cuda.prefix import rollout_history
    grad=[False]
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor,is_grad_enabled=lambda:grad[0]))
    weight=Tensor(b"w")
    a=Model(weight,2)
    a.training=False
    token=[0]
    x,y,z=(Tensor(data) for data in (b"abc",b"def",b"xyz"))
    with rollout_history(a,a.body.norm,capacity=2,state_token=lambda core:token[0]) as stats:
        a.forward(x)
        a.forward(y)
        assert a.forward(x).last_hidden_state==b"abcabc"
        a.forward(z)
        a.forward(y)
        assert stats["hits"]==1 and stats["misses"]==4
        grad[0]=True
        a.forward(y)
        grad[0]=False
        a.training=True
        a.forward(y)
        a.training=False
        assert stats["bypass"]==2
        token[0]+=1
        a.forward(y)
        weight._version+=1
        a.forward(y)
        assert stats["misses"]==6
        a.body.norm.weight.requires_grad=True
        a.body.norm.scale=4
        assert a.forward(y).last_hidden_state==b"def"*4
        assert stats["hits"]==2
    assert "forward" not in vars(a)


@pytest.mark.parametrize("cap",[0,-1,True,1.5])
def test_bad_capacity(cap):
    from jittor_trl_cuda.prefix import rollout_history
    with pytest.raises(ValueError):
        rollout_history(None,None,capacity=cap,state_token=lambda m:0)


def test_interleaved_inputs_and_eviction(monkeypatch):
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor))
    w=Tensor(b"w")
    a,b=Model(w,2),Model(w,3)
    clock=[0]
    with shared_prefix(a,b,a.body.norm,b.body.norm,step=lambda:clock[0],
                       state_token=lambda core:0,capacity=2) as stats:
        x,y,z=[Tensor(v) for v in (b"abc",b"def",b"ghi")]
        a.forward(x)
        a.forward(y)
        assert b.forward(x).last_hidden_state==b"abcabcabc"
        a.forward(z)
        b.forward(y)
        assert b.calls==1 and stats["hits"]==1
        clock[0]+=1
        b.forward(z)
        assert b.calls==2


@pytest.mark.parametrize("capacity",[0,-1,True,1.5])
def test_invalid_limit(capacity):
    with pytest.raises(ValueError):
        with shared_prefix(None,None,None,None,step=lambda:0,state_token=lambda m:0,capacity=capacity):
            pass


@pytest.mark.parametrize("mismatch", [False, True])
def test_first_cross_owner_hit_is_verified(monkeypatch, mismatch):
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor))
    class Checked(Model):
        def forward(self, input_ids, **kwargs):
            if self is b and mismatch:
                input_ids = Tensor(b"bad")
            return super().forward(input_ids, **kwargs)
    shared=Tensor(b"w")
    a,b=Checked(shared,2),Checked(shared,3)
    clock=[0]
    x=Tensor(b"abc")
    with shared_prefix(a,b,a.body.norm,b.body.norm,step=lambda:clock[0],
                       state_token=lambda core:0, verify_pair=True) as stats:
        for i in range(3):
            clock[0]=i
            if i==2:
                shared._version += 1
            a.forward(x)
            assert b.forward(x).last_hidden_state == (b"bad" if mismatch else b"abc")*3
            if i==0:
                assert b.calls==1 and stats["hits"]==0
        assert stats["pair_checks"]==(1 if mismatch else 2)
        assert stats["pair_rejected"]==int(mismatch)
        assert stats["hits"]==int(not mismatch)
        assert b.calls==(3 if mismatch else 2)


@pytest.mark.parametrize("change", ["same", "replace", "version", "bytes", "grad", "float", "disabled"])
def test_owner_integer_metadata(monkeypatch, change):
    monkeypatch.setitem(sys.modules, "torch", Obj(Tensor=Tensor, int32="int32", int64="int64"))
    class WithMetadata(Model):
        def forward(self, input_ids, **kwargs):
            out = super().forward(input_ids, **kwargs)
            out["positions"] = self.positions
            return out
    model = WithMetadata(Tensor(b"w"), 2)
    model.positions = Tensor(b"a")
    if change == "float":
        model.positions.dtype = "float32"
    x = Tensor(b"abc")
    with shared_prefix(model, model, model.body.norm, model.body.norm, step=lambda:0,
                       state_token=lambda core:0, owner_metadata=change!="disabled") as stats:
        model.forward(x)
        if change == "replace":
            model.positions = Tensor(b"a")
        if change == "version":
            model.positions._version += 1
        if change == "bytes":
            model.positions.data = b"b"
        if change == "grad":
            model.positions.requires_grad = True
        assert model.forward(x).positions is model.positions
        assert stats["hits"] == int(change=="same")
        assert model.calls == (1 if change=="same" else 2)


def test_completion_scope(monkeypatch):
    from jittor_trl_cuda.online_memory import scoring_active, _scoring_scope
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor))
    t,u=object(),object()
    weight=Tensor(b"w")
    a,b=Model(weight,2),Model(weight,3)
    checks=[]
    x=Tensor(b"abc")
    with shared_prefix(a,b,a.body.norm,b.body.norm,step=lambda:0,
                       state_token=lambda core:checks.append(core) or 0,
                       enabled=lambda:scoring_active(t)) as stats:
        a.forward(x)
        assert not checks
        with _scoring_scope(t):
            a.forward(x)
            b.forward(x)
            assert stats["hits"]==1 and b.calls==0
            with pytest.raises(RuntimeError):
                with _scoring_scope(u):
                    assert not scoring_active(t)
                    a.forward(x)
                    raise RuntimeError
            assert scoring_active(t)
            b.forward(x)
            assert b.calls==1
            weight._version+=1
            a.forward(x)
            assert stats["hits"]==1
        assert not scoring_active(t) and not scoring_active(u)
        assert stats["bypass"]==2


def test_bad_gate():
    with pytest.raises(TypeError):
        shared_prefix(None,None,None,None,step=lambda:0,state_token=lambda core:0,enabled=True)


@pytest.mark.parametrize("change", ["weights","mode","grad","input","state","unfreeze","hook","random"])
def test_frozen_features_keeps_scale_live(monkeypatch,change):
    from jittor_trl_cuda.prefix import frozen_features
    enabled=[True]
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor,is_grad_enabled=lambda:enabled[0]))
    shared=Tensor(b"w")
    m=Model(shared,2)
    m.training=True
    n=m.body.norm
    n.weight.requires_grad=True
    x=Tensor(b"abc")
    epoch=[0]
    with pytest.raises(ValueError):
        frozen_features(m,n,state_token=lambda core:0)
    with frozen_features(m,n,deterministic=True,state_token=lambda core:epoch[0]) as s:
        assert m.forward(x).last_hidden_state==b"abcabc"
        n.scale=3
        n.weight._version+=1
        assert m.forward(x).last_hidden_state==b"abcabcabc"
        assert m.calls==1
        if change=="weights":shared._version+=1
        if change=="mode":m.training=False
        if change=="grad":enabled[0]=False
        if change=="input":x.data=b"def"
        if change=="state":epoch[0]+=1
        if change=="unfreeze":shared.requires_grad=True
        if change=="hook":m._forward_hooks={0:object()}
        if change=="random":m.p=0.2
        m.forward(x)
        assert m.calls==2 and s["hits"]==1
        if change in ("mode","grad"):
            m.training=enabled[0]=True
            m.forward(x)
            assert m.calls==3
    assert "forward" not in vars(m)


@pytest.mark.parametrize("change", ["token","params","hook","grad","step","ids"])
def test_isolated_score_windows(monkeypatch, change):
    from jittor_trl_cuda.prefix import score_pair_windows
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor))
    weight=Tensor(b"w")
    model=Model(weight,2)
    ids=Tensor(b"abc")
    step=[0]
    token=[17]
    with score_pair_windows(model,model.body.norm,step=lambda:step[0],
                            state_token=lambda core:token[0]) as (window,stats):
        model.forward(ids)
        assert model.calls==1 and stats["bypass"]==1
        with window():
            assert model.forward(ids)==model.forward(ids)
            assert model.calls==2 and stats["hits"]==1
            with pytest.raises(RuntimeError),window():
                pass
        with pytest.raises(LookupError),window():
            model.forward(ids)
            assert model.calls==3
            raise LookupError
        with window():
            model.forward(ids)
            assert model.calls==4
            if change=="token":token[0]+=1
            if change=="params":weight._version+=1
            if change=="hook":model._forward_hooks={0:object()}
            if change=="grad":weight.requires_grad=True
            if change=="step":step[0]+=1
            if change=="ids":ids.data=b"def"
            model.forward(ids)
            assert model.calls==5 and stats["hits"]==1
    assert "forward" not in vars(model)
    with pytest.raises(RuntimeError),window():
        pass


def test_prefix_distinguishes_mask_strides(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", Obj(Tensor=Tensor))
    weight = Tensor(b"w")
    a, b = Model(weight, 2), Model(weight, 3)
    x = Tensor(b"abc")
    a_mask, b_mask = Tensor(b"123"), Tensor(b"123")
    a_mask.dtype = b_mask.dtype = "float32"
    a_mask.stride = lambda: (1, 8)
    with shared_prefix(a, b, a.body.norm, b.body.norm, step=lambda: 0,
                       state_token=lambda _: 0) as stats:
        a.forward(x, attention_mask=a_mask)
        b.forward(x, attention_mask=b_mask)
        assert (a.calls, b.calls, stats["hits"]) == (1, 1, 0)
        a.forward(x, attention_mask=b_mask)
        assert (a.calls, stats["hits"]) == (1, 1)


def test_score_window_snapshots_plain_state_after_generation(monkeypatch):
    from jittor_trl_cuda.prefix import score_pair_windows
    monkeypatch.setitem(sys.modules,"torch",Obj(Tensor=Tensor))
    model = Model(Tensor(b"w"),2)
    norm = model.body.norm
    fields = []
    model._var_roles = lambda: [("weight", model.weight, "parameter"), *fields]
    norm._var_roles = lambda: [("weight", norm.weight, "parameter")]
    ids = Tensor(b"abc")
    with score_pair_windows(model,norm,step=lambda:0,state_token=lambda m:0) as (window,stats):
        fields.append(("metadata",Tensor(b"first"),"plain"))
        with window():
            model.forward(ids)
            model.forward(ids)
            assert stats["hits"] == 1
            fields[0] = ("metadata",Tensor(b"next"),"plain")
            model.forward(ids)
            assert stats["bypass"] == 1
        with window():
            model.forward(ids)
            model.forward(ids)
            assert stats["hits"] == 2
        model.weight = Tensor(b"other")
        with window():
            model.forward(ids)
            model.forward(ids)
        assert stats["hits"] == 2 and stats["bypass"] == 3

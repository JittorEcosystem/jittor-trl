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


class ExplicitCache(Core):
    def forward(self, *, use_cache=None, **kw):
        self.last_cache = use_cache
        out = super().forward(**kw)
        if use_cache is not False:
            out.past_key_values = object()
        return out


@pytest.mark.parametrize("case", ["same","true","past","vision","mode","auto","bad","empty","unknown"])
def test_cache_free_full_sequence(monkeypatch, case):
    monkeypatch.setitem(sys.modules, "torch", NS(Tensor=Tensor))
    core = ExplicitCache()
    kw = dict(input_ids=Tensor(b"ab"),attention_mask=Tensor(b"11"),output_hidden_states=True)
    with critic_cache(core, core, step=lambda:0, state_token=lambda:1, cache_free=True) as counts:
        initial = core.forward(**kw)
        assert core.last_cache is False and counts["explicit_no_cache"] == 1
        if case == "same": kw["use_cache"] = False
        if case == "true": kw["use_cache"] = True
        if case == "auto": kw["use_cache"] = None
        if case == "empty": kw.update(pixel_values=None, inputs_embeds=None, past_key_values=None)
        if case == "unknown": kw["other"] = None
        if case == "bad": kw["use_cache"] = 0
        if case == "past": kw["past_key_values"] = object()
        if case == "vision": kw["pixel_values"] = object()
        if case == "mode": core.config.use_cache = True
        result = core.forward(**kw)
        if case in ("same","auto","empty"):
            assert result is initial and counts["hits"] == 1
        else:
            assert result is not initial and counts["bypass"] == 1
            assert core.last_cache is kw.get("use_cache")


def test_cache_free_rejects_unsupported(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", NS(Tensor=Tensor))
    for core in (Core(), ExplicitCache()):
        if isinstance(core, ExplicitCache):
            core.config.use_cache = True
        with pytest.raises(ValueError):
            with critic_cache(core, core, step=lambda:0, state_token=lambda:1, cache_free=True):
                pass


@pytest.mark.parametrize("field", ["same","mask","ids","position","dtype","multiplicity","constant"])
def test_row_identity(field):
    from jittor_trl_cuda.critic import _row_order
    def inputs(ids, mask, pos, dtype="int", flag=True):
        return dict, (("input_ids",("cpu",dtype,(3,2),ids)),
                      ("attention_mask",("cpu","int",(3,2),mask)),
                      ("position_ids",("cpu","int",(3,2),pos)),
                      ("output_hidden_states",(bool,flag)))
    base=inputs(b"ababcd", b"110111", b"010001")
    opts=dict(ids=b"cdabab", mask=b"110111", pos=b"010001")
    if field=="mask": opts["mask"]=b"111111"
    if field=="ids": opts["ids"]=b"caabab"
    if field=="position": opts["pos"]=b"000001"
    if field=="dtype": opts["dtype"]="other"
    if field=="multiplicity": opts.update(ids=b"cdcdab",mask=b"111111",pos=b"010101")
    if field=="constant": opts["flag"]=False
    assert _row_order(base,inputs(**opts),(3,2))==([2,1,0] if field=="same" else None)


def test_reorder_requires_cache_free(monkeypatch):
    monkeypatch.setitem(sys.modules,"torch",NS(Tensor=Tensor))
    core=Core()
    with pytest.raises(ValueError):
        with critic_cache(core,core,step=lambda:0,state_token=lambda:1,independent_rows=True):
            pass


def test_row_permutation_requires_matching_strides():
    from jittor_trl_cuda.critic import _key, _row_order
    torch = NS(Tensor=Tensor)
    def inputs(values, stride):
        ids = Tensor(values)
        ids.shape = (2, 2)
        ids.stride = lambda: stride
        return _key({"input_ids": ids}, torch, 4)
    prior = inputs(b"abcd", (2, 1))
    assert _row_order(prior, inputs(b"cdab", (2, 1)), (2, 2)) == [1, 0]
    assert _row_order(prior, inputs(b"cdab", (1, 2)), (2, 2)) is None


@pytest.mark.parametrize("key", ["pixel_values_videos", "input_features", "input_features_mask",
                                  "mm_token_type_ids", "per_layer_inputs", "image_position_ids",
                                  "video_position_ids", "labels", "other"])
def test_optional_modalities_require_text_only_contract(monkeypatch, key):
    monkeypatch.setitem(sys.modules, "torch", NS(Tensor=Tensor))
    core = ExplicitCache()
    kw = dict(input_ids=Tensor(b"ab"), attention_mask=Tensor(b"11"), output_hidden_states=True)
    for active in (False, True):
        with critic_cache(core, core, step=lambda: 0, state_token=lambda: 1,
                          cache_free=True, empty_text_options=active) as counts:
            first = core.forward(**kw, **{key: None})
            second = core.forward(**kw)
            assert (first is second) == (active and key != "other")
            assert core.forward(**kw, **{key: object()}) is not second
            assert counts["bypass"] >= 1

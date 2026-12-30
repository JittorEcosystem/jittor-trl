import sys
from types import SimpleNamespace as NS
import pytest
from jittor_trl_cuda.prefix import reference_features
from test_public_prefix import Model, Tensor


@pytest.mark.parametrize("change", ["none", "new_input", "adapter", "update", "unfreeze",
                                     "hook", "phase", "reject", "evict", "eval", "cache", "restart", "inference"])
def test_reference_features(monkeypatch, change):
    active = [False]
    collecting = [True]
    external = [0]
    monkeypatch.setitem(sys.modules, "torch", NS(Tensor=Tensor, is_grad_enabled=lambda: active[0]))

    class Backbone(Model):
        def forward(self, input_ids, **kw):
            if change == "reject" and active[0]:
                input_ids = Tensor(b"xyz")
            return super().forward(input_ids, **kw)

    weight = Tensor(b"w")
    core = Backbone(weight, 2)
    core.training = False
    norm = core.body.norm
    norm.weight.requires_grad = True
    def call(data, cache=False):
        return core.forward(Tensor(data), use_cache=cache).last_hidden_state
    with reference_features(core, norm, recording=lambda: collecting[0],
                            state_token=lambda m: external[0], capacity=2,
                            deterministic=True) as stats:
        if change == "evict":
            call(b"old")
        call(b"abc")
        call(b"def")
        assert stats["hits"] == 0
        collecting[0] = False
        active[0] = True
        core.training = True
        if change == "evict":
            call(b"old")
            assert stats["evicted"] == 1
        call(b"abc")
        assert stats["pair_checks"] == 1 and stats["hits"] == 0
        norm.scale = 3
        if change in ("restart", "inference"):
            collecting[0], active[0], core.training = True, False, False
            if change == "inference":
                sys.modules["torch"].is_inference = lambda x: True
            call(b"def")
            collecting[0], active[0], core.training = False, True, True
        if change == "adapter": external[0] += 1
        if change == "update": weight._version += 1
        if change == "unfreeze": weight.requires_grad = True
        if change == "hook": core._forward_hooks = {1: object()}
        if change == "phase": collecting[0] = True
        if change == "eval": core.training = False
        before = core.calls
        value = call(b"zzz" if change == "new_input" else b"def", change == "cache")
        if change in ("none", "evict"):
            assert value == b"def"*3 and stats["consumed"] == stats["hits"] == 1
            assert core.calls == before
            call(b"def")
            assert core.calls == before+1
        else:
            assert core.calls == before+1 and stats["hits"] == 0
        assert stats["pair_checks"] == 1 + int(change == "restart")
        assert stats["pair_rejected"] == int(change == "reject")
    assert "forward" not in vars(core)


@pytest.mark.parametrize("capacity", [0, -1, True, None])
def test_reference_capacity(capacity):
    with pytest.raises(ValueError):
        reference_features(None, None, recording=lambda: True, state_token=lambda m: 1,
                           capacity=capacity, deterministic=True)


@pytest.mark.parametrize("scenario", ["both", "disabled", "text_cache", "model_cache", "unknown", "mismatch"])
def test_auxiliary_scores(monkeypatch, scenario):
    active = [False]
    collecting = [True]
    monkeypatch.setitem(sys.modules, "torch", NS(Tensor=Tensor, is_grad_enabled=lambda: active[0]))

    class Backbone(Model):
        def forward(self, input_ids, **kw):
            if scenario == "mismatch" and active[0]:
                input_ids = Tensor(b"xyz")
            return super().forward(input_ids, **kw)

    core = Backbone(Tensor(b"w"), 2)
    core.training = True
    core.body.norm.weight.requires_grad = True
    if scenario != "unknown":
        core.config = NS(use_cache=scenario == "model_cache",
                         get_text_config=lambda: NS(use_cache=scenario == "text_cache"))
    with reference_features(core, core.body.norm, recording=lambda: collecting[0],
                            state_token=lambda m: 1, deterministic=True, capacity=4,
                            auxiliary_scores=scenario != "disabled") as stats:
        for data in (b"abc", b"def", b"ghi", b"jkl"):
            core.forward(Tensor(data))
        collecting[0] = False
        for active[0], data in [(False, b"abc"), (True, b"def"), (False, b"ghi"), (True, b"jkl")]:
            core.forward(Tensor(data))
        assert stats["hits"] == (2 if scenario == "both" else 0)
        assert stats["pair_checks"] == (2 if scenario in ("both", "mismatch") else 0)
        assert stats["pair_rejected"] == int(scenario == "mismatch")


@pytest.mark.parametrize("abort", [False, True])
def test_stateful_callbacks_are_not_replayed(monkeypatch, abort):
    from contextlib import contextmanager
    changes = []

    @contextmanager
    def scope(auto_graph_replay):
        changes.append(auto_graph_replay)
        try:
            yield
        finally:
            changes.append("restored")

    torch = NS(Tensor=Tensor, is_grad_enabled=lambda: False)
    jt = NS(flag_scope=scope)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "jittor", jt)
    monkeypatch.setitem(sys.modules, "jittor.compat.torch.publication",
                        NS(namespace_owner=lambda obj: jt if obj is torch else None))
    core = Model(Tensor(b"w"), 2)
    core.body.norm.weight.requires_grad = True

    def check():
        with reference_features(core, core.body.norm, recording=lambda: True,
                                state_token=lambda m: 0, capacity=2,
                                deterministic=True):
            assert changes == [0]
            if abort:
                raise RuntimeError("deliberate abort")

    if abort:
        with pytest.raises(RuntimeError, match="deliberate abort"):
            check()
    else:
        check()
    assert changes == [0, "restored"]

from contextlib import nullcontext
from contextvars import copy_context
import sys
from types import SimpleNamespace as NS

import pytest

from jittor_trl_cuda.paired import _ReferenceView, _UnpairedView
from jittor_trl_cuda.prefix import reference_features
from test_public_prefix import Model, Tensor


@pytest.mark.parametrize("case", ["match", "wrong_owner", "raw", "failed_detach",
                                  "expired", "duplicate", "late_change", "auxiliary", "changed_version", "input_gradient", "mismatch"])
@pytest.mark.parametrize("paired", [False, True])
def test_detached_reference(monkeypatch, case, paired):
    torch = NS(Tensor=Tensor, is_grad_enabled=lambda: True, enable_grad=nullcontext)
    monkeypatch.setitem(sys.modules, "torch", torch)
    core = Model(Tensor(b"w"), 2)
    core.training = True
    norm = core.body.norm
    norm.weight.requires_grad = True
    contexts = []
    class Network:
        model = object() if case == "wrong_owner" else core

        def __call__(self, x):
            contexts.append(copy_context())
            core.forward(x, use_cache=False)
            if case == "duplicate":
                core.forward(x, use_cache=False)
            if case == "late_change":
                core.weight._version += 1
            def detach():
                if case == "failed_detach":
                    raise RuntimeError("failed detach")
                return Tensor(b"ok")
            return NS(logits=NS(detach=detach))

    owner = NS(model=Network(), ref_model=None)
    if paired:
        reference = owner.model
        reference.training = False
        owner.model = object()
        owner.ref_model = reference
        view = _ReferenceView(owner, reference, torch, {"calls": 0})

        def score(x):
            return view.ref_model(x=x)
    else:
        score = _UnpairedView(owner, torch, {"calls": 0}).model
    recording = True
    with reference_features(core, norm, recording=lambda: recording,
                            state_token=lambda m: 0, capacity=3, auxiliary_scores=case == "auxiliary", deterministic=True) as stats:
        for key in (b"abc", b"def"):
            x = Tensor(key)
            if case == "input_gradient":
                x.requires_grad = True
            if case == "raw":
                core.forward(x, use_cache=False)
            elif case == "failed_detach":
                with pytest.raises(RuntimeError, match="failed detach"):
                    score(x)
            else:
                score(x)
        if case == "expired":
            contexts[0].run(core.forward, Tensor(b"xyz"), use_cache=False)
        if case == "changed_version":
            core.weight._version += 1
        recording = False
        if case == "mismatch":
            # A new return class must invalidate a byte-identical feature.
            from test_shared_prefix import Output
            class Other(Output):
                pass
            monkeypatch.setattr("test_shared_prefix.Output", Other)
        core.forward(Tensor(b"abc"), use_cache=False)
        before = core.calls
        norm.scale = 3
        assert core.forward(Tensor(b"def"), use_cache=False).last_hidden_state == b"def"*3
        assert stats["hits"] == int(case == "match")
        assert core.calls - before == int(case != "match")
        assert stats["pair_rejected"] == int(case == "mismatch")
        if case in ("failed_detach", "duplicate", "late_change", "auxiliary"):
            assert stats["stored"] == 0
        if case == "match":
            assert stats["pair_checks"] == 1 and stats["consumed"] == 1
    assert "forward" not in vars(core)

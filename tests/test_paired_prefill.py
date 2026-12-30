import sys
from types import SimpleNamespace
import pytest
from test_public_prefix import Model, Tensor
from jittor_trl_cuda.prefix import shared_prefix, PairedPrefill


@pytest.mark.parametrize("case", ["same", "different", "version", "state", "cache", "implicit", "grad", "mismatch"])
def test_first_prompt_only(monkeypatch, case):
    torch = SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: case == "grad")
    monkeypatch.setitem(sys.modules, "torch", torch)

    class Core(Model):
        def forward(self, input_ids, **kw):
            if case == "mismatch" and self is b:
                input_ids = Tensor(b"bad")
            return super().forward(input_ids, **kw)

    window, weight = PairedPrefill(), Tensor(b"w")
    a, b = Core(weight, 2), Core(weight, 3)
    state = [0]
    x, y = Tensor(b"abc"), Tensor(b"def")
    with shared_prefix(a,b,a.body.norm,b.body.norm,step=lambda:i, state_token=lambda m:state[0],
                       prefill=window, enabled=lambda:False) as stats:
        for i in range(3):
            if i == 1 and case == "version":
                weight._version += 1
            if i == 1 and case == "state":
                state[0] += 1
            with window.generation():
                a.forward(x, **({} if case=="implicit" else {"use_cache":case=="cache"}))
                a.forward(y)
                z = b.forward(y if case=="different" else x, **({} if case=="implicit" else {"use_cache":case=="cache"}))
                assert z.last_hidden_state == (b"bad" if case=="mismatch" else b"def" if case=="different" else b"abc")*3
                b.forward(x)
            assert window._window.get() is None
        assert stats["prefill_hits"] == {"same":2, "version":1, "state":1}.get(case,0)
        assert stats["prefill_rejected"] == int(case=="mismatch")
        assert stats["decode_skipped"] == 6
        before=b.calls
        b.forward(x)
        assert b.calls==before+1


def test_nested_generation_cleans_up():
    w=PairedPrefill()
    with pytest.raises(RuntimeError):
        with w.generation(), w.generation():
            pass
    assert w._window.get() is None


def test_decode_requires_matching_full_input(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda:False))
    with pytest.raises(TypeError):
        PairedPrefill(shared_decode=1)
    w, weight = PairedPrefill(shared_decode=True), Tensor(b"weight")
    a,b = Model(weight,2),Model(weight,3)
    with shared_prefix(a,b,a.body.norm,b.body.norm,step=lambda:0,state_token=lambda m:0,
                       capacity=2, prefill=w, enabled=lambda:False) as stats:
        with w.generation():
            for first, second in [(b"ab",b"ab"), (b"abc",b"abc"), (b"abcd",b"abce")]:
                a.forward(Tensor(first),use_cache=False)
                out=b.forward(Tensor(second),use_cache=False)
                assert out.last_hidden_state == second*3
            assert len(w._window.get()[1]) <= 2
        with w.generation():
            before=b.calls
            b.forward(Tensor(b"abc"),use_cache=False)
            assert b.calls == before+1
        assert stats["decode_hits"] == stats["prefill_checks"] == 1


def test_paired_generation_restores_replay_and_window():
    from contextlib import contextmanager
    from types import SimpleNamespace
    from jittor_trl_cuda.online_memory import _paired_generation
    import pytest

    window = PairedPrefill(shared_decode=True)
    flags = {"auto_graph_replay": 1}
    counts = {}

    @contextmanager
    def scope(**options):
        old = flags.copy()
        flags.update(options)
        try:
            yield
        finally:
            flags.update(old)

    def generate(value, *, fail=False):
        assert flags["auto_graph_replay"] == 0
        assert window._window.get() is not None
        if fail:
            raise RuntimeError("generation failed")
        return value

    wrapped = _paired_generation(generate, window, SimpleNamespace(flag_scope=scope), counts)
    assert wrapped(7) == 7
    assert flags["auto_graph_replay"] == 1 and window._window.get() is None
    flags["auto_graph_replay"] = 0
    with pytest.raises(RuntimeError, match="generation failed"):
        wrapped(9, fail=True)
    assert flags["auto_graph_replay"] == 0 and window._window.get() is None
    assert counts == {"paired_generation": 2}


def test_implicit_position_scope(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: False))
    with pytest.raises(TypeError):
        PairedPrefill(implicit_positions_only=1)
    window = PairedPrefill(shared_decode=True, implicit_positions_only=True)
    weight, x = Tensor(b"weight"), Tensor(b"abc")
    a, b = Model(weight, 2), Model(weight, 3)
    with shared_prefix(a, b, a.body.norm, b.body.norm, step=lambda: 0, state_token=lambda m: 0,
                       prefill=window, enabled=lambda: False) as stats:
        for _ in range(2):
            with window.generation():
                before = a.calls
                for _ in range(2):
                    a.forward(x, use_cache=False, position_ids=Tensor(b"pos"))
                assert a.calls == before + 2
                assert not window._window.get()[1]
                a.forward(x, use_cache=False, position_ids=None)
                assert b.forward(x, use_cache=False, position_ids=None).last_hidden_state == b"abc"*3
                assert window._window.get()[1]
                a.forward(x, use_cache=False, position_ids=Tensor(b"pos"))
                assert not window._window.get()[1]
        assert stats["prefill_checks"] == stats["prefill_hits"] == 1
        assert stats["position_skips"] == 6

"""Guard the outer dispatch, including exceptional exit and nested scopes."""
from contextlib import contextmanager
import sys
from types import SimpleNamespace as NS

import pytest
from test_public_prefix import Model, Tensor
from jittor_trl_cuda.prefix import shared_prefix


@pytest.mark.parametrize("initial", [0, 1])
@pytest.mark.parametrize("backend", ["jt", "native"])
def test_outer_scope(monkeypatch, initial, backend):
    setting = [initial]
    entered = []

    @contextmanager
    def flags(*, auto_graph_replay):
        old = setting[0]
        setting[0] = auto_graph_replay
        entered.append(old)
        try:
            yield
        finally:
            setting[0] = old

    jt = NS(flag_scope=flags)
    monkeypatch.setitem(sys.modules, "torch", NS(Tensor=Tensor))
    monkeypatch.setitem(sys.modules, "jittor", jt)
    monkeypatch.setitem(sys.modules, "jittor.compat.torch.publication",
                        NS(namespace_owner=lambda t: jt if backend == "jt" else None))
    def make(**kwargs):
        shared = Tensor(b"w")
        a, b = Model(shared, 2), Model(shared, 3)
        return shared_prefix(a, b, a.body.norm, b.body.norm, verify_pair=True,
                             step=lambda: 1, state_token=lambda _: 0, **kwargs)
    with pytest.raises(TypeError, match="stateful_calls"):
        make(stateful_calls=1)
    with make():
        assert setting[0] == initial
    assert not entered
    expected = 0 if backend == "jt" else initial
    with pytest.raises(RuntimeError, match="interrupted"):
        with make(stateful_calls=True) as counters:
            assert counters["hits"] == 0 and setting[0] == expected
            with make(stateful_calls=True):
                assert setting[0] == expected
            assert setting[0] == expected
            raise RuntimeError("interrupted")
    assert setting[0] == initial
    assert entered == ([initial, 0] if backend == "jt" else [])

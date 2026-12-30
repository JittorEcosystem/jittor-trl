import sys
from contextlib import contextmanager
from types import SimpleNamespace
import pytest

from jittor_trl_cuda.training import optimizations


@pytest.mark.parametrize("gates", [False, True])
def test_nonexpanding_composition(monkeypatch, gates):
    model = object()
    scopes = []

    @contextmanager
    def projections(owner, **kwargs):
        assert owner is model
        scopes.append(kwargs)
        try:
            yield {"square": 1} if kwargs.get("nonexpanding") else {"wide": 1}
        finally:
            assert scopes.pop() == kwargs

    @contextmanager
    def packed(owner, **kwargs):
        with projections(owner, expansions=True, **kwargs) as stats:
            yield {"packed_pairs": 1}, stats

    monkeypatch.setitem(sys.modules, "jittor_transformers_cuda", SimpleNamespace(
        linear_projections=projections, packed_expansions=packed))
    with pytest.raises(TypeError):
        with optimizations(model, nonexpanding=1):
            pass
    with optimizations(model, expansions=True, readout=True) as stats:
        assert "nonexpanding" not in stats
        assert len(scopes) == 1
    with pytest.raises(RuntimeError, match="training failure"):
        with optimizations(model, expansions=True, gates=gates, readout=True, nonexpanding=True) as stats:
            assert scopes == [dict(expansions=True, readout=True), dict(nonexpanding=True)]
            assert stats["projections"]["wide"] == stats["nonexpanding"]["square"] == 1
            raise RuntimeError("training failure")
    assert not scopes

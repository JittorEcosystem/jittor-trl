from contextlib import contextmanager
import sys
from types import SimpleNamespace
import pytest

from jittor_trl_cuda.training import optimizations


class IndependentModel:
    pass


def test_functional_l2_opt_in(monkeypatch):
    calls = []
    @contextmanager
    def scope(module):
        calls.append(module)
        try:
            yield {"installed": 1, "packed": 4, "fallback": 2}
        finally:
            calls.append("closed")
    monkeypatch.setitem(sys.modules, "jittor_transformers_cuda",
                        SimpleNamespace(functional_l2_norms=scope))
    model = IndependentModel()
    with optimizations(model) as counts:
        assert not counts and not calls
    with pytest.raises(TypeError):
        with optimizations(model, functional_l2=1):
            pass
    with pytest.raises(RuntimeError, match="exit probe"):
        with optimizations(model, functional_l2=True) as counts:
            assert counts["functional_l2"]["packed"] == 4
            assert calls == [sys.modules[__name__]]
            raise RuntimeError("exit probe")
    assert calls == [sys.modules[__name__], "closed"]


def test_functional_l2_unavailable_owner(monkeypatch):
    monkeypatch.setitem(sys.modules, "jittor_transformers_cuda", SimpleNamespace())
    class Unknown:
        __module__ = "missing.functional.module"
    with pytest.raises(ValueError, match="defining module"):
        with optimizations(Unknown(), functional_l2=True):
            pass


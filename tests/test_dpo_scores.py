import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from dpo_scores import _route, _scope


@pytest.mark.parametrize("mode", ["ok","cpu","index","layout","tokens","width","dtype","rank"])
def test_routing(mode):
    torch = NS(float32="float", int64="long")
    dev = NS(type="cpu" if mode == "cpu" else "cuda")
    ids = NS(device=dev, dtype="long", shape=(2, 254 if mode == "index" else 255))
    x = NS(device=dev, dtype="half" if mode == "dtype" else "float",
           shape=(2, 254 if mode == "tokens" else 255, 32 if mode == "width" else 49280),
           ndim=2 if mode == "rank" else 3, is_contiguous=lambda: mode != "layout")
    fn = _route(lambda *args: False, lambda *args: True, torch)
    assert fn(x, ids) == (mode == "ok")


def test_ownership():
    old, new, other = object(), object(), object()
    m = NS(selective_log_softmax=old)
    with pytest.raises(ValueError):
        with _scope(m, old, new):
            assert m.selective_log_softmax is new
            raise ValueError
    assert m.selective_log_softmax is old
    with pytest.raises(RuntimeError):
        with _scope(m, old, new):
            m.selective_log_softmax = other
    assert m.selective_log_softmax is other
    with pytest.raises(RuntimeError):
        with _scope(m, old, new):
            pytest.fail()

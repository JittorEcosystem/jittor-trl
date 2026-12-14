import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from sft_entropy import _replace, _operation


@pytest.mark.parametrize("mode", ["grad", "dtype", "shape", "cpu", "chunk", "ndim"])
def test_original_out_of_scope(mode):
    torch = NS(float32="float", is_grad_enabled=lambda: mode == "grad")
    x = NS(device=NS(type="cpu" if mode == "cpu" else "cuda"),
           dtype="half" if mode == "dtype" else "float", ndim=4 if mode == "ndim" else 3,
           shape=(2,256,123 if mode == "shape" else 49280))
    fn = _operation(torch, None, lambda v, n: (v, n))
    n = 1 if mode == "chunk" else 128
    assert fn(x, n) == (x, n)


def test_rollback_and_ownership():
    original, candidate, foreign = object(), object(), object()
    m = NS(entropy_from_logits=original)
    with pytest.raises(ValueError):
        with _replace(m, original, candidate):
            assert m.entropy_from_logits is candidate
            raise ValueError
    assert m.entropy_from_logits is original
    with pytest.raises(RuntimeError):
        with _replace(m, original, candidate):
            m.entropy_from_logits = foreign
    assert m.entropy_from_logits is foreign
    with pytest.raises(RuntimeError):
        with _replace(m, original, candidate):
            pytest.fail()

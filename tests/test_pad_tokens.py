"""Unsupported inputs must retain upstream TRL behavior."""
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from jittor_trl_cuda.padding import pad_tokens

def test_pad_passthrough(monkeypatch):
    pad = Mock()
    monkeypatch.setitem(sys.modules, "trl.trainer.utils", SimpleNamespace(pad=pad))
    torch = SimpleNamespace(int64="int64")
    for data in ([], [None]*33, [SimpleNamespace(ndim=2)], [SimpleNamespace(ndim=1,dtype="float32")]):
        assert pad_tokens(data, torch=torch) is pad.return_value
        pad.assert_called_with(data, padding_value=0, padding_side="right", pad_to_multiple_of=8)
    assert pad_tokens([None], torch=torch, padding_value=7) is pad.return_value


def test_large_batch_uses_one_width(monkeypatch):
    import jittor_trl_cuda.padding as module
    class Var:
        device = SimpleNamespace(type="cuda")
        ndim = 1
        dtype = "int64"

        def __init__(self, size):
            self.shape = (size,)

        def is_contiguous(self):
            return True

    batch = [Var(i+1) for i in range(129)]
    monkeypatch.setitem(sys.modules, "trl.trainer.utils", SimpleNamespace(pad=Mock()))
    monkeypatch.setitem(sys.modules, "jittor", SimpleNamespace(Var=Var))
    monkeypatch.setattr(module, "_chunk", lambda x,w,s,p,j: (len(x),w,s,p))
    torch = SimpleNamespace(int64="int64", cat=lambda parts,dim: parts)
    for multiple, width in ((None, 129), (1, 129), (7, 133), (32, 160)):
        result = pad_tokens(batch, torch=torch, padding_side="left", padding_value=77,
                            pad_to_multiple_of=multiple)
        assert result == [(b,width,"left",77) for b in (128,1)]


def test_matrix_chunk_bounds(monkeypatch):
    import jittor_trl_cuda.padding as module
    class Var:
        device = SimpleNamespace(type="cuda")
        dtype = "int64"

        def __init__(self, *dims):
            self.shape = dims
            self.ndim = len(dims)

        def is_contiguous(self):
            return True

    original = Mock()
    monkeypatch.setitem(sys.modules, "trl.trainer.utils", SimpleNamespace(pad=original))
    monkeypatch.setitem(sys.modules, "jittor", SimpleNamespace(Var=Var))
    monkeypatch.setattr(module, "_matrix_chunk", lambda x, dims, s, p, j: (len(x), dims, s, p))
    torch = SimpleNamespace(int64="int64", cat=lambda parts, dim: parts)
    batch = [Var(7, 3)] * 128 + [Var(2, 13)]
    for side in ("left", "right"):
        assert pad_tokens(batch, torch=torch, padding_side=side, padding_value=-1) == [
            (128, (8, 13), side, -1), (1, (8, 13), side, -1)]
    original.assert_not_called()
    for bad in ([Var(2, 0)], [Var(1), Var(1, 2)], [Var(1, 2, 3)], [Var(65536, 65536)]):
        assert pad_tokens(bad, torch=torch) is original.return_value

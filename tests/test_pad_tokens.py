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
    monkeypatch.setattr(module, "_launch", lambda x,w,s,p,j: (len(x),w,s,p))
    torch = SimpleNamespace(int64="int64", cat=lambda parts,dim: parts)
    for multiple, width in ((None, 129), (1, 129), (7, 133), (32, 160)):
        result = pad_tokens(batch, torch=torch, padding_side="left", padding_value=77,
                            pad_to_multiple_of=multiple)
        assert result == (129, (width,), "left", 77)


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
    monkeypatch.setattr(module, "_launch", lambda x, dims, s, p, j: (len(x), dims, s, p))
    torch = SimpleNamespace(int64="int64", cat=lambda parts, dim: parts)
    batch = [Var(7, 3)] * 128 + [Var(2, 13)]
    for side in ("left", "right"):
        assert pad_tokens(batch, torch=torch, padding_side=side, padding_value=-1) == (129, (8, 13), side, -1)
    original.assert_not_called()
    for bad in ([Var(1)] * 1000, [Var(2, 0)], [Var(1), Var(1, 2)], [Var(1, 2, 3)], [Var(65536, 65536)]):
        assert pad_tokens(bad, torch=torch) is original.return_value


def test_direct_output_offsets():
    from jittor_trl_cuda.padding import _launch
    for dims in ((7,), (7, 4)):
        jt = SimpleNamespace(code=Mock())
        data = [object()] * 257
        _launch(data, dims, "right", 0, jt)
        jt.code.assert_called_once()
        assert jt.code.call_args.args == ((257, *dims), "int64", data)
        src = jt.code.call_args.kwargs["cuda_src"]
        assert src.count("__global__ void pad_rows_128(") == 1
        assert src.count("pad_rows_128<<<") == 2
        assert src.count("pad_rows_1<<<") == 1
        assert "in256_p,in256->shape[0]" in src
        for start in (0, 128, 256):
            assert f"out0_p+{start}*" in src

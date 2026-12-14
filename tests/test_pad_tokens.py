"""Unsupported inputs must retain upstream TRL behavior."""
import sys
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import Mock
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from pad_tokens import pad_tokens

def test_pad_passthrough(monkeypatch):
    pad = Mock()
    monkeypatch.setitem(sys.modules, "trl.trainer.utils", SimpleNamespace(pad=pad))
    torch = SimpleNamespace(int64="int64")
    for data in ([], [None]*33, [SimpleNamespace(ndim=2)], [SimpleNamespace(ndim=1,dtype="float32")]):
        assert pad_tokens(data, torch=torch) is pad.return_value
        pad.assert_called_with(data, padding_value=0, padding_side="right", pad_to_multiple_of=8)
    assert pad_tokens([None], torch=torch, padding_value=7) is pad.return_value

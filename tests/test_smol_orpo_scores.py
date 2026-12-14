from pathlib import Path
import sys
from types import SimpleNamespace as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from smol_orpo_scores import _eligible


def test_scope():
    torch = T(is_grad_enabled=lambda: True, float32="fp32", int64="long")
    device = T(type="cuda")
    x = T(shape=(4, 256, 49280), dtype="fp32", device=device, requires_grad=True)
    y = T(shape=(4, 256), dtype="long", device=device, requires_grad=False)
    assert _eligible(x, y, torch, True, False)
    assert not _eligible(x, y, torch, False, False)
    assert not _eligible(x, y, torch, True, True)
    for value in [dict(shape=(4, 256, 248320)), dict(dtype="fp16"), dict(device=T(type="cpu")),
                  dict(requires_grad=False), dict(shape=(1, 256, 49280))]:
        assert not _eligible(T(**{**vars(x), **value}), y, torch, True, False)
    for value in [dict(shape=(4, 255)), dict(dtype="int"), dict(requires_grad=True)]:
        assert not _eligible(x, T(**{**vars(y), **value}), torch, True, False)
    torch.is_grad_enabled = lambda: False
    assert not _eligible(x, y, torch, True, False)

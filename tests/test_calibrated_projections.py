from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from calibrated_projections import entry
from fixed_training import _temporary


class Weight:
    def __getitem__(self, key):
        return list(range(self.shape[0]))[key]

    def is_contiguous(self):
        return True


class Linear:
    bias = None

    def forward(self, x):
        return "native"


def sample():
    layer = Linear()
    w = layer.weight = Weight()
    w.shape = (6144, 2048)
    w.device = NS(type="cuda")
    w.dtype = "fp32"
    w.requires_grad = False
    torch = NS(nn=NS(Linear=Linear, functional=NS(linear=lambda x, w: w)),
               float32=w.dtype, cat=lambda parts, dim: sum(parts, []))
    x = NS(shape=(8, 128, 2048), device=w.device, dtype=w.dtype,
           requires_grad=False, is_contiguous=lambda: True)
    return layer, torch, x


def test_equivalent_rows_and_rollback():
    layer, torch, x = sample()
    hits = {}
    with _temporary([entry(layer, torch, hits)]):
        for batch in (1, 2, 4, 8, 32):
            x.shape = (batch, 1024 // batch, 2048)
            assert layer.forward(x) == list(range(6144))
        assert hits == {"1024x2048x6144": 5}
        for change in (dict(shape=(3, 257, 2048)), dict(shape=(4, 256, 256)),
                       dict(dtype="fp16"), dict(requires_grad=True),
                       dict(is_contiguous=lambda: False)):
            assert layer.forward(NS(**{**vars(x), **change})) == "native"
        layer.weight.requires_grad = True
        assert layer.forward(x) == "native"
        assert hits == {"1024x2048x6144": 5}
    assert "forward" not in vars(layer)


@pytest.mark.parametrize("reason", ["subclass", "bias", "trainable", "shape", "forward"])
def test_abstain(reason):
    layer, torch, _ = sample()
    if reason == "subclass":
        layer.__class__ = type("Custom", (Linear,), {})
    elif reason == "bias":
        layer.bias = object()
    elif reason == "trainable":
        layer.weight.requires_grad = True
    elif reason == "shape":
        layer.weight.shape = (9000, 3000)
    else:
        layer.forward = lambda x: None
    assert entry(layer, torch, {}) is None

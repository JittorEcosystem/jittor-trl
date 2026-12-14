from pathlib import Path
import sys
from types import SimpleNamespace as T

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gemma_preference import _projection
from fixed_training import _temporary


@pytest.mark.parametrize("width", [4096, 6144, 8960, 12288])
def test_projection(width):
    cuda = T(type="cuda")
    fields = dict(device=cuda, requires_grad=False, dtype="fp32")
    weight = T(shape=(width, 1536), unsqueeze=lambda axis: axis, **fields)
    layer = type("Linear", (), dict(forward=lambda self, x: "original", bias=None, weight=weight))()
    x = T(shape=(2, 256, 1536), **fields)
    output = T(reshape=lambda *shape: shape)
    x.contiguous = lambda: output

    def product(a, b):
        assert a == (1, 512, 1536) and b == 0
        return output

    entry = _projection(layer, T(float32="fp32"), T(nn=T(bmm_transpose=product)))
    with _temporary([entry]):
        assert layer.forward(x) == (2, 256, width)
        for change in (dict(requires_grad=True), dict(dtype="bf16"), dict(device=T(type="cpu")),
                       dict(shape=(1, 512, 1536))):
            assert layer.forward(T(**{**vars(x), **change})) == "original"
        layer.weight = T(**vars(weight))
        assert layer.forward(x) == "original"
    assert layer.forward(x) == "original"


def test_bad_weights():
    for width, bias, trainable in [(2048, None, False), (6144, 1, False), (6144, None, True)]:
        layer = T(forward=lambda x: x, bias=bias, weight=T(shape=(width, 1536), requires_grad=trainable))
        with pytest.raises(ValueError):
            _projection(layer, None, None)

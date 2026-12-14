from pathlib import Path
from types import SimpleNamespace as NS
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gemma_reward import _tile


def test_skip_unknown_and_refuse_unsafe():
    layer = NS(weight=NS(shape=(12288, 1536)))
    assert _tile(layer, None) is None
    layer.weight = NS(shape=(6144, 1536), requires_grad=True)
    layer.bias = None
    with pytest.raises(RuntimeError):
        _tile(layer, None)


@pytest.mark.parametrize("width", [4096, 6144, 8960])
def test_channel_order_and_guard(width):
    class Weight:
        requires_grad = False
        dtype = "float"
        device = NS(type="cuda")
        shape = (width, 1536)

        def __getitem__(self, key):
            return list(range(width))[key]

    torch = NS(float32="float", cat=lambda items, dim: sum(items, []),
               nn=NS(functional=NS(linear=lambda x, w: w)))
    layer = NS(weight=Weight(), bias=None, forward=lambda x: "original")
    x = NS(shape=(4, 256, 1536), requires_grad=False, dtype="float", device=layer.weight.device)
    fn = _tile(layer, torch)[2]
    assert fn(x) == list(range(width))
    x.requires_grad = True
    assert fn(x) == "original"
    x.requires_grad = False
    x.shape = (2, 256, 1536)
    assert fn(x) == "original"

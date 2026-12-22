from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tiled_readout import tile_width, tiled_entry


@pytest.mark.parametrize("batch,vocab,width", [(1, 11, 3), (2, 262144, 1536), (7, 151936, 2048),
                                              (5, 3, 67), (0, 3, 67), (10, 2**26, 48)])
def test_budget(batch, vocab, width):
    n = tile_width(batch, vocab, width)
    assert 0 <= n <= min(width, 64)
    assert 4 * n * batch * vocab <= 128 << 20
    assert (n > 0) == (batch > 0 and batch*vocab*4 <= 128 << 20)


def test_head_validation():
    class Linear:
        bias = None
        weight = SimpleNamespace(requires_grad=False)

        def forward(self, x):
            return x

    head = Linear()
    torch = SimpleNamespace(autograd=SimpleNamespace(Function=object), nn=SimpleNamespace(Linear=Linear))
    _, _, call = tiled_entry(head, torch, {})
    x = SimpleNamespace(ndim=2)
    assert call(x) is x
    head.bias = object()
    with pytest.raises(ValueError):
        tiled_entry(head, torch, {})

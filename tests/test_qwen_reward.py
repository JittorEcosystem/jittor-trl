import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fixed_training import _temporary
from qwen_reward import _projection


class Weight:
    dtype = "float32"
    requires_grad = False
    device = SimpleNamespace(type="cuda")

    def __getitem__(self, index):
        return range(index.start, index.stop)


class Projection:
    bias = None

    def __init__(self, width):
        self.weight = Weight()
        self.weight.shape = (width, 2048)

    def forward(self, x):
        return "original"


def setup_projection(width):
    torch = SimpleNamespace(
        float32="float32", cat=lambda entries, dim: [j for entry in entries for j in entry],
        nn=SimpleNamespace(Linear=Projection, functional=SimpleNamespace(linear=lambda x, w: w)))
    op = Projection(width)
    x = SimpleNamespace(device=op.weight.device, dtype="float32", requires_grad=False, shape=(4, 256, 2048))
    return op, x, torch


@pytest.mark.parametrize("width", [4096, 6144])
def test_tile_order_and_rollback(width):
    op, x, torch = setup_projection(width)
    with _temporary([_projection(op, width, torch)]):
        assert op.forward(x) == list(range(width))
        x.requires_grad = True
        assert op.forward(x) == "original"
        x.requires_grad = False
        x.shape = (2, 256, 2048)
        assert op.forward(x) == "original"
        x.shape = (4, 256, 2048)
        op.weight.requires_grad = True
        assert op.forward(x) == "original"
    assert "forward" not in vars(op)


def test_projection_ownership_and_bias():
    op, x, torch = setup_projection(4096)
    op.bias = object()
    with pytest.raises(RuntimeError, match="bias-free"):
        _projection(op, 4096, torch)
    op.bias = None
    op.forward = lambda x: None
    with pytest.raises(RuntimeError, match="owner"):
        with _temporary([_projection(op, 4096, torch)]):
            pytest.fail()

import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from frozen_projection import frozen_projection


@pytest.mark.parametrize("shape", [(1, 1, 7), (3, 19, 7), (5, 257, 7)])
def test_dynamic(shape):
    fields = dict(dtype="fp32", device=NS(type="cuda"), requires_grad=False)
    weight = NS(shape=(13, 7), unsqueeze=lambda axis: axis, **fields)
    layer = NS(weight=weight, bias=None, forward=lambda x: "fallback")
    x = NS(shape=shape, contiguous=lambda: NS(reshape=lambda *s: s), **fields)
    def product(a, b):
        assert a == (1, shape[0]*shape[1], 7)
        return NS(reshape=lambda *s: s)
    fn = frozen_projection(layer, NS(float32="fp32"), jt=NS(nn=NS(bmm_transpose=product)))[2]
    assert fn(x) == (*shape[:2], 13)
    for change in (dict(shape=(3, 0, 7)), dict(shape=(3, 7)), dict(dtype="half"),
                   dict(requires_grad=True), dict(shape=(1, 1, 8))):
        assert fn(NS(**{**vars(x), **change})) == "fallback"
    layer.weight = NS(**vars(weight))
    assert fn(x) == "fallback"


@pytest.mark.parametrize("cuts", [(), (0, 4, 4, 13), (0, 14, 13), (1, 13), (0, 12)])
def test_bad_cuts(cuts):
    layer = NS(weight=NS(shape=(13, 7), requires_grad=False), bias=None)
    with pytest.raises(ValueError):
        frozen_projection(layer, None, cuts=cuts)

def test_gated_odd_width():
    from frozen_projection import gated_projection
    class Output:
        def __getitem__(self, key):
            return list(range(10))[key[-1]]
    torch = NS(nn=NS(functional=NS(linear=lambda x, w: Output())), cat=lambda ws, dim: ws)
    w = NS(shape=(5, 3))
    assert gated_projection(None, w, w, sum, torch) == list(range(5, 10)) * 10
    with pytest.raises(ValueError):
        gated_projection(None, w, NS(shape=(4, 3)), sum, torch)


def test_readout_tail():
    from contextlib import nullcontext
    from frozen_projection import tiled_readout
    class Weight:
        shape = (13, 7)
        def __getitem__(self, key):
            return NS(unsqueeze=lambda axis: NS(expand=lambda b, *args: (b, list(range(13))[key])))
    def product(x, block):
        assert block[0] == 3
        return NS(sync=lambda: None, rows=block[1])
    torch = NS(no_grad=nullcontext, cat=lambda ys, dim: sum([y.rows for y in ys], []))
    jt = NS(nn=NS(bmm_transpose=product))
    assert tiled_readout(NS(shape=(3, 2, 7)), Weight(), torch, jt, tile=5) == list(range(13))

@pytest.mark.parametrize("width", [256, 517, 1536, 2048])
def test_frozen_norm_guards(width):
    from frozen_ops import frozen_rms
    fields = dict(device=NS(type="cuda"), dtype="fp32", requires_grad=False,
                  contiguous=lambda: None)
    x = NS(shape=(7, width), numel=lambda: 7 * width, **fields)
    w = NS(shape=(width,), **fields)
    torch = NS(float32="fp32")
    jt = NS(code=lambda *args, **kw: NS(detach=lambda: kw["cuda_src"]))
    src = frozen_rms(x, w, 1e-6, torch, jt)
    assert "CHANNELS" not in src and "EPS" not in src and f"j+i<{width}" in src
    for bad in (dict(shape=(width+1,)), dict(requires_grad=True), dict(dtype="half")):
        with pytest.raises(ValueError):
            frozen_rms(x, NS(**{**vars(w), **bad}), 1e-6, torch, jt)


def test_position_mismatch():
    from frozen_ops import axis_positions
    with pytest.raises(ValueError):
        axis_positions(None, NS(shape=(3, 7, 5)), NS(shape=(2, 9, 2)), NS(shape=(2, 9)))

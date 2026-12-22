"""Projection strategy must not depend on a machine name or a lookup table."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
from flat_expansions import expansion
from fixed_training import _temporary


class Linear:
    bias = None

    def forward(self, x):
        return x


@pytest.mark.parametrize("width,out", [(2048,6144),(2048,8192),(1536,8960),(137,277),(769,1538)])
def test_unseen_expansion(width, out):
    module = Linear()
    torch = NS(float32="float", nn=NS(Linear=Linear))
    w = module.weight = NS(ndim=2, shape=(out,width), dtype="float", device=NS(type="cuda"),
                           requires_grad=False, is_contiguous=lambda: True)
    assert expansion(module,width,torch)
    with _temporary([(module, "forward", lambda x: None)]):
        assert not expansion(module,width,torch)
    assert expansion(module,width,torch)
    w.requires_grad=True
    assert not expansion(module,width,torch)
    w.requires_grad=False
    module.bias=object()
    assert not expansion(module,width,torch)


def test_no_static_partition_dispatch():
    for name in ("frozen_norms", "flat_expansions", "benchmark_reward"):
        source = (TOOLS / (name + ".py")).read_text()
        assert "_PARTITIONS" not in source and "RTX 4090" not in source
        assert "legacy_projections" not in source


@pytest.mark.parametrize("shape,valid", [
    ((2, 17, 3), True), ((2, 384, 129), True), ((3, 7, 5), False),
    ((2, 0, 3), False), ((2, 3), False),
])
def test_position_axes(shape, valid):
    from gemma_position import position_table
    assert position_table(NS(shape=shape)) is valid


@pytest.mark.parametrize("batch,length,width,out", [
    (4, 256, 3, 11), (4, 255, 3, 8), (3, 256, 5, 17), (1, 1, 7, 19),
])
def test_output_order_owner_and_rollback(batch, length, width, out):
    import numpy as np
    from frozen_projection import frozen_projection
    dtype = "float"
    device = NS(type="cuda")
    fields = dict(dtype=dtype, device=device, requires_grad=False)
    data = np.arange(batch * length * width).reshape(batch, length, width)
    matrix = np.arange(out * width).reshape(out, width)
    x = NS(shape=data.shape, contiguous=lambda: data, **fields)
    w = NS(shape=matrix.shape, unsqueeze=lambda axis: matrix[None], **fields)
    layer = Linear()
    layer.weight = w
    jt = NS(nn=NS(bmm_transpose=lambda a, b: a @ b.swapaxes(-1, -2)))
    entry = frozen_projection(layer, NS(float32=dtype), jt=jt)
    with pytest.raises(RuntimeError, match="stop"):
        with _temporary([entry]):
            assert np.array_equal(layer.forward(x), data @ matrix.T)
            for obj, attr, val in [(layer, "bias", 1), (w, "requires_grad", True),
                                   (x, "requires_grad", True), (layer, "weight", NS(**vars(w))),
                                   (x, "dtype", "bf16"), (x, "device", NS(type="cpu"))]:
                old = getattr(obj, attr)
                setattr(obj, attr, val)
                assert layer.forward(x) is x
                setattr(obj, attr, old)
            raise RuntimeError("stop")
    assert "forward" not in vars(layer)
    assert layer.forward(x) is x

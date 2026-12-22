from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen_trajectory_delta import _eligible, _replace


class Tensor:
    dtype = "fp32"
    requires_grad = False
    device = SimpleNamespace(type="cuda")

    def __init__(self, *shape):
        self.shape = shape


@pytest.mark.parametrize("batch,length,ok", [
    (1, 254, True), (1, 255, True), (1, 256, True), (2, 256, True),
    (3, 256, True), (17, 256, False), (1, 0, False), (3, 65, True), (0, 254, False), (1, 253, True), (1, 257, False),
])
def test_limits(batch, length, ok):
    torch = SimpleNamespace(Tensor=Tensor, float32="fp32")
    q = Tensor(batch, length, 16, 128)
    g = Tensor(batch, length, 16)
    kw = dict(g=g, beta=g, use_qk_l2norm_in_kernel=True)
    assert _eligible(torch, q, q, q, kw) is ok
    for key, value in [("initial_state", g), ("cu_seqlens", g), ("other", 1)]:
        assert not _eligible(torch, q, q, q, {**kw, key: value})
    q.requires_grad = True
    assert not _eligible(torch, q, q, q, kw)


def test_restore():
    old, new = object(), object()
    layer = SimpleNamespace(chunk_gated_delta_rule=old)
    with pytest.raises(ValueError):
        with _replace([layer], old, new):
            assert layer.chunk_gated_delta_rule is new
            raise ValueError()
    assert layer.chunk_gated_delta_rule is old

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen_short_delta import _eligible, _replace


def test_restore_on_error_and_do_not_overwrite_foreign_owner():
    orig, new, foreign = object(), object(), object()
    a, b = [SimpleNamespace(chunk_gated_delta_rule=orig) for _ in range(2)]
    with pytest.raises(ValueError):
        with _replace([a, b], orig, new):
            assert a.chunk_gated_delta_rule is new
            raise ValueError()
    assert a.chunk_gated_delta_rule is b.chunk_gated_delta_rule is orig
    with pytest.raises(RuntimeError, match="owner changed"):
        with _replace([a, b], orig, new):
            b.chunk_gated_delta_rule = foreign
    assert a.chunk_gated_delta_rule is orig and b.chunk_gated_delta_rule is foreign
    with pytest.raises(RuntimeError, match="Unexpected"):
        with _replace([a, b], orig, new):
            pytest.fail()
    assert a.chunk_gated_delta_rule is orig


def test_short_boundary():
    torch = SimpleNamespace(Tensor=SimpleNamespace, float32="float32")

    def tensor(shape):
        return SimpleNamespace(shape=shape, dtype="float32", device=SimpleNamespace(type="cuda"),
                               requires_grad=False)

    for n in (0, 1, 6, 32, 33, 64, 65, 96, 256, 257):
        q = tensor((2, n, 16, 128))
        kw = dict(g=tensor(q.shape[:-1]), beta=tensor(q.shape[:-1]), use_qk_l2norm_in_kernel=True)
        assert _eligible(torch, q, q, q, kw) == (1 <= n <= 256)
        for extra in (dict(initial_state=object()), dict(cu_seqlens=object()), dict(chunk_size=64),
                      dict(beta=None), dict(g=tensor((1, 1))), dict(use_qk_l2norm_in_kernel=False)):
            assert not _eligible(torch, q, q, q, {**kw, **extra})
        q.requires_grad = True
        assert not _eligible(torch, q, q, q, kw)

    for batch in (0, 1, 2, 3, 4, 5):
        q = tensor((batch, 9, 16, 128))
        kw = dict(g=tensor(q.shape[:-1]), beta=tensor(q.shape[:-1]), use_qk_l2norm_in_kernel=True)
        assert _eligible(torch, q, q, q, kw) == (batch in (1, 2, 4))
        for key in ("beta", "g"):
            with_grad = tensor(q.shape[:-1])
            with_grad.requires_grad = True
            assert not _eligible(torch, q, q, q, {**kw, key: with_grad})
        q.dtype = "bfloat16"
        assert not _eligible(torch, q, q, q, kw)

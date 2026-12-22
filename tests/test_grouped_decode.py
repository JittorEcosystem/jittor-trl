import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from grouped_decode import _install, _wrap, eligible


@pytest.mark.parametrize("mode", ["valid", "cpu", "grad", "dtype", "prefill", "groups",
                                  "mask", "size", "scale", "empty", "no_mask"])
def test_grouped_shape(mode):
    dev = NS(type="cpu" if mode == "cpu" else "cuda")
    def tensor(*shape):
        return NS(device=dev, shape=shape, ndim=len(shape), dtype="float", requires_grad=False,
                  numel=lambda: 2**31 if mode == "size" else 600)
    q = tensor(3, 12, 2 if mode == "prefill" else 1, 24)
    k = tensor(3, 4, 0 if mode == "empty" else 7, 24)
    v = tensor(*k.shape)
    v.requires_grad = mode == "grad"
    if mode == "dtype":
        k.dtype = "half"
    mask = None if mode == "no_mask" else tensor(3, 1, 1, 8 if mode == "mask" else 7)
    scale = float("inf") if mode == "scale" else 0.25
    assert eligible(q, k, v, mask, scale, 2 if mode == "groups" else 3,
                    NS(float32="float")) == (mode in ("valid", "no_mask"))


def test_grouped_restore_and_fallback():
    def old(*a, **kw):
        return kw
    module = NS(training=False)
    ns = NS(eager_attention_forward=old)
    wrapper = _wrap(old, {id(module)}, None, [0])
    with pytest.raises(ValueError):
        with _install(ns, old, wrapper):
            for kw in ({"softcap": 2}, {"dropout": 0.1}):
                assert wrapper(module, None, None, None, None, **kw) == kw
            assert wrapper(object(), None, None, None, None) == {}
            raise ValueError()
    assert ns.eager_attention_forward is old
    with pytest.raises(RuntimeError):
        with _install(ns, old, wrapper):
            ns.eager_attention_forward = None
    assert ns.eager_attention_forward is None
    with pytest.raises(RuntimeError):
        with _install(ns, old, wrapper):
            pytest.fail("Unexpected replacement")


@pytest.mark.parametrize("b,heads,groups,length,width", [
    (1, 8, 4, 41, 17), (3, 12, 3, 7, 24), (5, 6, 2, 93, 16),
])
def test_decode_contraction(b, heads, groups, length, width):
    import numpy as np
    from grouped_decode import grouped

    class A(np.ndarray):
        def contiguous(self):
            return self

        def transpose(self, a, b):
            return self.swapaxes(a, b)

    def softmax(x, dim, dtype):
        ex = np.exp(x - x.max(axis=dim, keepdims=True))
        return ex / ex.sum(axis=dim, keepdims=True)

    gen = np.random.default_rng(93)
    def tensor(*shape):
        return gen.standard_normal(shape).astype(np.float32).view(A)
    q = tensor(b, heads, 1, width)
    k = tensor(b, heads // groups, length, width)
    v = tensor(*k.shape)
    torch = NS(float32=np.float32, bmm=np.matmul, nn=NS(functional=NS(softmax=softmax)))
    jt = NS(nn=NS(bmm=np.matmul, bmm_transpose=lambda a, b: a @ b.swapaxes(-2, -1)))
    for mask in (None, tensor(b, 1, 1, length)):
        expected = grouped(q, k, v, mask, 0.25, torch)
        actual = grouped(q, k, v, mask, 0.25, torch, jt=jt)
        for x, y in zip(expected, actual):
            np.testing.assert_array_equal(x, y)

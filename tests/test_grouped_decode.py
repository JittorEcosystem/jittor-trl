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

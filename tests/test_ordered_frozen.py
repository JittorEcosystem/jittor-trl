from pathlib import Path
from types import SimpleNamespace as NS
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from ordered_frozen import readout_entry, norm_entry
from unpaired_benchmark import labeled


@pytest.mark.parametrize("b,t,d,n", [(1, 1, 3, 6), (7, 9, 11, 13), (3, 129, 8, 17)])
def test_dynamic_readout(b, t, d, n):
    import numpy as np
    device = NS(type="cuda")
    w = NS(shape=(n, d), dtype="float", ndim=2, device=device, requires_grad=False)
    values = np.arange(b*t*d).reshape(b,t,d)
    x = NS(requires_grad=False, shape=values.shape, dtype="float", ndim=3, device=device,
           numel=lambda: values.size, sync=lambda: None, reshape=values.reshape)
    x.contiguous = lambda: x
    matrix = np.arange(n*d).reshape(n,d)
    torch = NS(float32="float", nn=NS(functional=NS(linear=lambda a,weight: a @ matrix.T)))
    layer = NS(weight=w, bias=None, forward=lambda x: "fallback")
    apply = readout_entry(layer, torch)[2]
    assert np.array_equal(apply(x), values @ matrix.T)
    w.requires_grad = True
    assert apply(x) == "fallback"
    w.requires_grad = False
    x.dtype = "half"
    assert apply(x) == "fallback"
    x.dtype = "float"
    layer.variance_epsilon = 1e-6
    w.shape, w.ndim = (d,), 1
    x.requires_grad = True
    assert norm_entry(layer, torch, None)[2](x) == "fallback"


def test_labeled_balance():
    rows = [dict(prompt=str(i), chosen="good", rejected="bad") for i in range(30)]
    items = labeled(rows)
    assert [x["label"] for x in items] == [True, False] * 15
    assert [x["completion"] for x in items] == ["good", "bad"] * 15
    assert [x["prompt"] for x in items] == [str(i) for i in range(30)]


@pytest.mark.parametrize("shape", [(1, 4, 9, 7), (5, 3, 13, 17)])
def test_frozen_readout_backward(shape):
    import numpy as np
    from readout_backward import readout_gradient

    class Tensor(np.ndarray):
        def contiguous(self):
            return np.ascontiguousarray(self).view(Tensor)

        def sync(self):
            pass

        def unsqueeze(self, axis):
            return np.expand_dims(self, axis)

    b, t, d, n = shape
    grad = np.arange(b*t*n).reshape(b,n,t).transpose(0,2,1).view(Tensor)
    weight = np.arange(n*d).reshape(n,d).view(Tensor)
    dx = readout_gradient(grad, weight, NS(bmm=np.matmul))
    assert dx.shape == (b,t,d)
    assert np.array_equal(dx, np.einsum("btn,nd->btd", grad, weight))

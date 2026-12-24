from types import SimpleNamespace as NS
import numpy as np
import pytest
from jittor_trl_cuda.paired import _pair_step, _PairOps
from jittor_trl_cuda.training import _override


class Scores(np.ndarray):
    device = NS(type="cuda")


class Trainer:
    def training_step(self, x, *, n=1):
        return torch.split(x, n)


torch = NS(float32=np.float32, float16=np.float16, bfloat16=object(), split=lambda *args: "original")


@pytest.mark.parametrize("n", [1, 3, 5, 11])
@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_paired_split_is_scoped(n, dtype):
    values = np.arange(4*n, dtype=dtype).view(Scores)[::2]
    a, b = Trainer(), Trainer()
    counts = dict(slices=0, fallback=0)
    with _override(a, "training_step", _pair_step(a.training_step, torch, counts)):
        left, right = a.training_step(values, n=n)
        np.testing.assert_array_equal(left, values[:n])
        np.testing.assert_array_equal(right, values[n:])
        assert b.training_step(values, n=n) == "original"
        assert a.training_step(values[:-1], n=n) == "original"
        assert a.training_step(values.astype("d"), n=n) == "original"
        assert a.training_step(values.reshape(2, n), n=n) == "original"
    assert counts == dict(slices=1, fallback=3)
    assert a.training_step(values) == "original"
    assert _PairOps(torch, counts).float32 is torch.float32


def test_bfloat16_split_checks_axis_and_device():
    class Group:
        ndim = 1
        shape = (6,)
        device = NS(type="cuda")
        dtype = torch.bfloat16

        def __getitem__(self, key):
            return key

    x = Group()
    counts = dict(slices=0, fallback=0)
    ops = _PairOps(torch, counts)
    assert ops.split(x, 3) == (slice(None, 3), slice(3, None))
    assert ops.split(x, 3, 1) == "original"
    x.device = NS(type="cpu")
    assert ops.split(x, 3) == "original"
    assert counts == dict(slices=1, fallback=2)

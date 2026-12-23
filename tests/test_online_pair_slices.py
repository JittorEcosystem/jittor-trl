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


torch = NS(float32=np.float32, split=lambda *args: "original")


@pytest.mark.parametrize("n", [1, 3, 5, 11])
def test_paired_split_is_scoped(n):
    values = np.arange(4*n, dtype="f").view(Scores)[::2]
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

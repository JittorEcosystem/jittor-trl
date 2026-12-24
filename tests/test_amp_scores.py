from types import SimpleNamespace as NS
import numpy as np
import pytest
from jittor_trl_cuda._cuda_ops import _amp_score
from jittor_trl_cuda._cuda import _chosen_nll


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("enabled", [False, True])
def test_score_policy(dtype, device, enabled):
    def loss(reduction="mean"):
        if reduction == "mean":
            return lambda x, target: (x.dtype, target)
        assert reduction == "none"
        return lambda x, target: NS(float=lambda: np.array([0., 2., 3.], dtype=np.float32))
    torch = NS(int64=np.dtype("int64"), float16="float16", bfloat16="bfloat16", is_autocast_enabled=lambda: enabled,
               nn=NS(CrossEntropyLoss=loss))
    x = NS(dtype=dtype, device=NS(type=device), ndim=2, shape=(3, 7), is_contiguous=lambda: False)
    promote = enabled and device == "cuda" and dtype in ("float16", "bfloat16")
    assert _amp_score(torch, x) is promote
    if promote:
        assert _chosen_nll(torch, x, np.array([-100, 1, 2], dtype=np.int64)) == 2.5
    else:
        assert _chosen_nll(torch, x, 3) == (dtype, 3)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_chosen_nll_split_precision(monkeypatch, dtype):
    import sys
    from contextlib import contextmanager
    from jittor_trl_cuda import _cuda_ops

    class T(np.ndarray):
        def view(self, *shape):
            return self.reshape(*shape)

        def float(self):
            return self.astype(np.float32)

    def tensor(a):
        return np.asarray(a).view(T)

    state = [True]

    @contextmanager
    def autocast(device_type, enabled):
        assert device_type == "cuda" and not enabled
        state[0] = False
        try:
            yield
        finally:
            state[0] = True

    torch = NS(int64=np.dtype("int64"), float16="float16", bfloat16="bfloat16",
               is_autocast_enabled=lambda: state[0], autocast=autocast,
               where=lambda *a: tensor(np.where(*a)))
    x = NS(dtype=dtype, device=NS(type="cuda"), shape=(3, 7), ndim=2,
           numel=lambda: 21, is_contiguous=lambda: True, view=lambda *shape: shape)

    def operation(api, jt, *, log_softmax):
        assert api is torch and log_softmax

        def select(shape, ids):
            assert not state[0] and shape == (1, -1, 7)
            np.testing.assert_array_equal(ids, [[0, 4, 6]])
            return tensor([[-7., -2., -3.]])
        return select

    monkeypatch.setitem(sys.modules, "jittor", NS())
    monkeypatch.setattr(_cuda_ops, "operation", operation)
    assert _chosen_nll(torch, x, tensor([-100, 4, 6])) == 2.5
    assert state[0]


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("device", ["cuda", "cpu"])
@pytest.mark.parametrize("fail", [True, False])
def test_orpo_odds_autocast_restored(enabled, device, fail):
    from contextlib import contextmanager
    from jittor_trl_cuda._cuda import _orpo_odds
    state = [enabled]
    @contextmanager
    def autocast(device_type, enabled):
        assert device_type == "cuda" and not enabled
        previous, state[0] = state[0], False
        try:
            yield
        finally:
            state[0] = previous
    torch = NS(autocast=autocast, is_autocast_enabled=lambda: state[0])
    owner = object()
    x, y = NS(device=NS(type=device)), NS(device=NS(type=device))
    def original(self, a, b):
        assert self is owner and a is x and b is y
        assert state[0] == (enabled and device != "cuda")
        if fail:
            raise ValueError("expected")
        return 42
    loss = _orpo_odds(original, torch)
    if fail:
        with pytest.raises(ValueError, match="expected"):
            loss(owner, x, y)
    else:
        assert loss(owner, policy_chosen_logps=x, policy_rejected_logps=y) == 42
    assert state == [enabled]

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
    torch = NS(float16="float16", bfloat16="bfloat16", is_autocast_enabled=lambda: enabled,
               nn=NS(CrossEntropyLoss=loss))
    x = NS(dtype=dtype, device=NS(type=device), float=lambda: NS(dtype="float32"))
    promote = enabled and device == "cuda" and dtype in ("float16", "bfloat16")
    assert _amp_score(torch, x) is promote
    if promote:
        assert _chosen_nll(torch, x, np.array([-100, 1, 2])) == 2.5
    else:
        assert _chosen_nll(torch, x, 3) == (dtype, 3)

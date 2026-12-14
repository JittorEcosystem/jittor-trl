from pathlib import Path
import sys
from types import SimpleNamespace as T

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen_delta_training import _eligible


@pytest.mark.parametrize("batch,length", [(1, 91), (2, 91), (3, 91), (1, 90), (2, 92)])
def test_training_scope(batch, length):
    torch = T(Tensor=T, float32="float32")
    shape = (batch, length, 16, 128)

    def tensor(dims, device="cuda", dtype="float32"):
        return T(shape=dims, dtype=dtype, device=T(type=device), requires_grad=True)

    x = tensor(shape)
    args = dict(beta=tensor(shape[:-1]), g=tensor(shape[:-1]), use_qk_l2norm_in_kernel=True)
    assert _eligible(torch, x, x, x, args) == (batch in (1, 2) and length == 91)
    for change in (dict(initial_state=x), dict(cu_seqlens=x), dict(output_final_state=True),
                   dict(g=None), dict(beta=x), dict(g=tensor(shape[:-1], "cpu")),
                   dict(use_qk_l2norm_in_kernel=False), dict(chunk_size=32)):
        assert not _eligible(torch, x, x, x, {**args, **change})
    for bad in (tensor(shape, "cpu"), tensor(shape, dtype="float16"), tensor(shape[:-1])):
        assert not _eligible(torch, x, bad, x, args)

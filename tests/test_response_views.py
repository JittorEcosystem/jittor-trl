from types import SimpleNamespace
import numpy as np
import pytest
from jittor_trl_cuda.online_memory import _compact_forward


class Values(np.ndarray):
    def clone(self):
        raise AssertionError("Do not clone before in-place scaling")


@pytest.mark.parametrize("shape", [(1, 7, 13), (3, 9, 5), (5, 17, 23)])
@pytest.mark.parametrize("paired", [True, False])
def test_temperature_is_local(shape, paired):
    x = np.arange(np.prod(shape),dtype="f").reshape(shape).view(Values)
    initial = x.copy()
    v = object()
    policy = SimpleNamespace(logits=x)
    counts = dict(scaled=0)
    def forward():
        return (policy, v) if paired else policy
    out = _compact_forward(forward, counts)()
    if paired:
        out, values = out
        assert values is v
    answer = out.logits[:, 2:-1]
    answer /= 1.25
    np.testing.assert_array_equal(x, initial)
    np.testing.assert_array_equal(answer, initial[:, 2:-1]/1.25)
    assert counts == dict(scaled=1)


def test_compact_scores_materialize_only_selected_rows():
    from jittor_trl_cuda.online_memory import _compact_score
    events = []
    class Scores(np.ndarray):
        device = SimpleNamespace(type="cuda")
        def numel(self):
            return self.size
        def clone(self):
            events.append(("clone", self.shape))
            return self.copy()
        def sync(self):
            events.append(("sync", self.shape))
    values = np.arange(3*13*7,dtype="f").reshape(3,13,7).view(Scores)
    ids = np.zeros((3,4), dtype="int64")
    counts = dict(compact=0, fallback=0)
    op = _compact_score(lambda x, i: x[...,0], SimpleNamespace(float32=np.float32), counts)
    np.testing.assert_array_equal(op(values[:,8:-1],ids), values[:,8:-1,0])
    op(values[:,8:-1].astype("d"),ids)
    assert events == [("clone",(3,4,7)), ("sync",(3,4))]
    assert counts == dict(compact=1, fallback=1)

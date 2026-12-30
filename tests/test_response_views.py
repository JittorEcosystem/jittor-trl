from types import SimpleNamespace
import numpy as np
import pytest
from contextlib import contextmanager
import sys
from jittor_trl_cuda import online_memory


@pytest.mark.parametrize("initial", [0,1])
@pytest.mark.parametrize("fail", [False, True])
def test_scoped_ppo_replay(monkeypatch, initial, fail):
    values = [initial]
    @contextmanager
    def scope(auto_graph_replay):
        values.append(auto_graph_replay)
        try:
            yield
        finally:
            values.pop()
    monkeypatch.setitem(sys.modules, "jittor", SimpleNamespace(flag_scope=scope))
    for name in ("trl", "trl.experimental"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    module = SimpleNamespace(PPOTrainer=object)
    monkeypatch.setitem(sys.modules,"trl.experimental.ppo",SimpleNamespace(ppo_trainer=module))
    monkeypatch.setattr(online_memory,"_verify",lambda *a:None)
    try:
        with online_memory.ppo_independent_forwards(object()):
            assert values == [initial,0]
            if fail:
                raise LookupError
    except LookupError:
        assert fail
    assert values == [initial]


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

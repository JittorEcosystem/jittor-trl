import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rollout_readout import FrozenHistory, _eligible


def test_cache_guards_and_eviction():
    h = Mock(requires_grad=False, device=NS(type="cuda"))
    body = Mock(training=False, return_value=NS(last_hidden_state=h))
    body.parameters.return_value = []
    torch = NS(is_grad_enabled=lambda: False)
    cache = FrozenHistory(body, torch, 1)
    for actions in ([0], [0], [1], [0]):
        cache.get([1, 2], actions)
    assert body.call_count == 3
    body.training = True
    with pytest.raises(RuntimeError):
        cache.get([1, 2], [0])
    body.training = False
    body.parameters.return_value = [NS(requires_grad=True)]
    with pytest.raises(ValueError):
        FrozenHistory(body, torch)


@pytest.mark.parametrize("b,m,v,d,ok", [
    (1, 13, 32003, 1024, True), (3, 21, 49153, 768, True),
    (2, 12, 262144, 1536, True), (2, 28, 49280, 2048, True),
    (3, 65, 50000, 768, False), (1, 0, 50000, 128, False),
    (64, 4, 10000, 4096, False), (1, 1, 2**25, 128, False)])
def test_dynamic_route(b,m,v,d,ok):
    gpu = NS(type="cuda")
    w = NS(shape=(v,d), requires_grad=False, dtype="fp32", device=gpu, is_contiguous=lambda: True)
    x = NS(shape=(b,m,d), ndim=3, dtype="fp32", device=gpu)
    head = NS(weight=w, bias=None)
    def check():
        return _eligible(head,w,x,NS(float32="fp32"))
    assert check() == ok
    x.shape = (b,m,d+1)
    assert not check()
    x.shape = (b,m,d)
    w.requires_grad = True
    assert not check()
    w.requires_grad = False
    head.weight = NS(**vars(w))
    assert not check()


def test_default_preserves_linear_even_for_known_task():
    from rollout_readout import rollout_readout
    sentinel = object()
    model = NS(lm_head=NS(forward=sentinel))
    with rollout_readout(model, None, None, task="openenv") as installed:
        assert installed is False
        assert model.lm_head.forward is sentinel
    assert model.lm_head.forward is sentinel

def test_history_invalidates_on_state_and_tokens():
    class Input:
        requires_grad = False
        device = NS(type="cuda")
        shape = (1, 1)
        dtype = "int64"
        def numel(self):
            return 1
        def detach(self):
            return self
        cpu = numpy = detach
        def tobytes(self):
            return self.content

    class Body:
        training = False
        def parameters(self):
            return (self.weight,)
        def buffers(self):
            return (self.buffer,)
        def __call__(self, **kw):
            return NS(last_hidden_state=Mock(requires_grad=False, device=Input.device))

    body = Body()
    def frozen():
        return NS(requires_grad=False, device="cuda", dtype="fp32", _version=0)
    body.weight, body.buffer = frozen(), frozen()
    cache = FrozenHistory(body, NS(Tensor=Input, is_grad_enabled=lambda: False))
    tokens = Input()
    tokens.content = b"a"
    def run():
        return cache.get([1], [2], input_ids=tokens)
    first = run()
    assert run() is first
    tokens.content = b"b"
    other = run()
    assert other is not first
    body.weight._version += 1
    changed = run()
    assert changed is not other
    body.buffer = frozen()
    rebound = run()
    assert rebound is not changed
    assert cache.stats == {"hits": 1, "misses": 4}
    assert run() is rebound
    body.buffer._version += 1
    updated = run()
    assert updated is not rebound
    body.weight = frozen()
    replaced = run()
    assert replaced is not updated
    body.weight.dtype = "half"
    recast = run()
    assert recast is not replaced
    body.weight.device = "cuda:1"
    assert run() is not recast
    body.weight.requires_grad = True
    with pytest.raises(RuntimeError):
        run()
    assert not cache.entries
    assert cache.stats == {"hits": 2, "misses": 8}

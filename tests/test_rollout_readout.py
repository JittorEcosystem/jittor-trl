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

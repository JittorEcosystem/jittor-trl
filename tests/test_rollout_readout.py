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


def test_frozen_weight_identity_and_shapes():
    gpu = NS(type="cuda")
    w = NS(shape=(49280, 2048), requires_grad=False, dtype="fp32", device=gpu)
    x = NS(shape=(2, 31, 2048), ndim=3, dtype="fp32", device=gpu)
    head = NS(weight=w, bias=None)
    def check():
        return _eligible(head, w, x, NS(float32="fp32"), (12, 15, 31))
    assert check()
    x.shape = (2, 28, 2048)
    assert not check()
    x.shape = (2, 15, 2048)
    w.requires_grad = True
    assert not check()
    w.requires_grad = False
    head.weight = NS(**vars(w))
    assert not check()


def test_gemma_layout_is_opt_in():
    gpu = NS(type="cuda")
    w = NS(shape=(262144, 1536), requires_grad=False, dtype="fp32", device=gpu)
    x = NS(shape=(2, 12, 1536), ndim=3, dtype="fp32", device=gpu)
    head = NS(weight=w, bias=None)
    args = head, w, x, NS(float32="fp32"), (12, 16, 32)
    assert not _eligible(*args)
    assert _eligible(*args, w.shape)
    x.shape = (2, 15, 1536)
    assert not _eligible(*args, w.shape)

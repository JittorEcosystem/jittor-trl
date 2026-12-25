from contextlib import contextmanager
import sys
from types import SimpleNamespace

import pytest

from jittor_trl_cuda.online_memory import independent_rollout


@pytest.fixture
def runtime(monkeypatch):
    flags = SimpleNamespace(use_cuda=1, auto_graph_replay=1)

    @contextmanager
    def scope(auto_graph_replay):
        old = flags.auto_graph_replay
        flags.auto_graph_replay = auto_graph_replay
        try:
            yield
        finally:
            flags.auto_graph_replay = old

    jt = SimpleNamespace(flags=flags, flag_scope=scope)
    monkeypatch.setitem(sys.modules, "jittor", jt)
    monkeypatch.setitem(sys.modules, "torch", object())
    publication = SimpleNamespace(namespace_owner=lambda _: jt)
    monkeypatch.setitem(sys.modules, "jittor.compat.torch.publication", publication)
    return flags, publication


@pytest.mark.parametrize("enabled", [0, 1])
def test_rollout_restore(runtime, enabled):
    flags, _ = runtime
    flags.auto_graph_replay = enabled

    def generate(prompt, *, fail=False):
        assert flags.auto_graph_replay == 0
        if fail:
            raise ValueError("failed generation")
        return prompt

    rollout, stats = independent_rollout(generate)
    assert flags.auto_graph_replay == enabled
    token = object()
    assert rollout(token) is token
    assert flags.auto_graph_replay == enabled
    with pytest.raises(ValueError, match="failed generation"):
        rollout(token, fail=True)
    assert flags.auto_graph_replay == enabled
    assert stats == dict(calls=1, disabled=enabled)


def test_rollout_guards(runtime):
    flags, publication = runtime
    with pytest.raises(TypeError):
        independent_rollout(None)
    flags.use_cuda = 0
    with pytest.raises(RuntimeError):
        independent_rollout(lambda: None)
    flags.use_cuda = 1
    publication.namespace_owner = lambda _: None
    with pytest.raises(RuntimeError):
        independent_rollout(lambda: None)

"""Host-only scope contracts. No concurrent accelerator use is implied."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import SimpleNamespace
import sys

from jittor_trl_cuda._scope import CallScope
from jittor_trl_cuda import count_calls, _count
from jittor_trl_cuda.online_memory import _scoring_scope, scoring_active
from jittor_trl_cuda.prefix import PairedPrefill, shared_prefix
from test_public_prefix import Model, Tensor


def test_child_cannot_reuse_parent_activation(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, is_grad_enabled=lambda: False))
    window = PairedPrefill(shared_decode=True)
    trainer = object()
    weight, x = Tensor(b"w"), Tensor(b"abc")
    a, b = Model(weight, 2), Model(weight, 3)

    async def child():
        assert not scoring_active(trainer)
        assert window._window.get() is None
        _count("child")
        before = b.calls
        b.forward(x, use_cache=False)
        assert b.calls == before + 1
        with window.generation():
            assert not window._window.get()[1]

    async def run():
        with shared_prefix(a, b, a.body.norm, b.body.norm, step=lambda: 0, state_token=lambda m: 0,
                           prefill=window, enabled=lambda: False) as stats:
            with window.generation():
                a.forward(x, use_cache=False)
                b.forward(x, use_cache=False)
            with window.generation(), _scoring_scope(trainer), count_calls() as calls:
                a.forward(x, use_cache=False)
                saved = copy_context()
                await asyncio.create_task(child())
                assert scoring_active(trainer) and window._window.get()[1]
                assert "child" not in calls
                before = b.calls
                b.forward(x, use_cache=False)
                assert b.calls == before and stats["hits"] == 1
            assert not saved.run(scoring_active, trainer)
            assert saved.run(window._window.get) is None
            saved.run(_count, "late")
            assert "late" not in calls

    asyncio.run(run())


def test_copied_scope_thread_nested_and_expired():
    scope = CallScope("test_scope", default=False)
    outer = scope.set("outer")
    try:
        inner = scope.set("inner")
        snapshot = copy_context()
        try:
            assert snapshot.run(scope.get) == "inner"
            with ThreadPoolExecutor(max_workers=1) as worker:
                assert worker.submit(snapshot.run, scope.get).result() is False
        finally:
            scope.reset(inner)
        assert scope.get() == "outer"
        assert snapshot.run(scope.get) is False
    finally:
        scope.reset(outer)
    assert scope.get() is False

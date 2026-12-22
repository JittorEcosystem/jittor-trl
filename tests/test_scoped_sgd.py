import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from scoped_sgd import _entry
from fixed_training import _temporary


class Wrapper:
    def step(self, closure=None):
        return "original"


@pytest.mark.parametrize("case", ["update", "skip", "closure", "replace", "distributed", "scaler"])
def test_sgd_dispatch(case):
    calls = []
    opt = NS(step=calls.append)
    w = Wrapper()
    w.optimizer = opt if case != "replace" else object()
    w.scaler = None if case != "scaler" else object()
    w.accelerator_state = NS(distributed_type=case == "distributed")
    w.gradient_state = NS(sync_gradients=case != "skip")
    stats = dict(updates=0, skips=0)
    with _temporary([_entry(w, opt, False, stats)]):
        result = w.step(object() if case == "closure" else None)
    assert w.step() == "original"
    assert result == (None if case in ("update", "skip") else "original")
    assert calls == ([None] if case == "update" else [])
    assert stats == dict(updates=int(case=="update"), skips=int(case=="skip"))

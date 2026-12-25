"""Exercise the Python replay guards with a recorder that freezes constants."""
from contextlib import nullcontext
from types import SimpleNamespace as NS
import math
import sys

import pytest

from jittor_trl_cuda import _state
from jittor_trl_cuda.training import frozen_replay


class Layer:
    training = False

    def __init__(self, value):
        self.value = value
        self.weight = NS(_version=0, device="cpu", dtype="float32")

    def parameters(self):
        return (self.weight,)

    def buffers(self):
        return ()

    def modules(self):
        return (self,)

    def forward(self, option=None):
        value = self.value if option is None else option
        if isinstance(value, dict):
            return tuple(value)
        if isinstance(value, list):
            return value[0]
        return type(value), math.copysign(1, value)


class Recorder:
    def __init__(self, fn, *, record):
        self.fn = fn
        self.stats = {"replayed": 0, "captured": 0}

    def __call__(self, *args, **kw):
        if not self.stats["captured"]:
            self.stats["captured"] += 1
            self.value = self.fn(*args, **kw)
        else:
            self.stats["replayed"] += 1
        return self.value

    def invalidate(self):
        self.value = None


@pytest.mark.parametrize("mode", ["state", "argument", "mapping", "type", "unsupported"])
def test_replay_constants(monkeypatch, mode):
    jt = NS(capture_step=Recorder, flag_scope=lambda **kw: nullcontext())
    monkeypatch.setitem(sys.modules, "jittor", jt)
    monkeypatch.setitem(sys.modules, "jittor.compat.torch.publication",
                        NS(namespace_owner=lambda t: jt))
    monkeypatch.setitem(sys.modules, "torch",
                        NS(Tensor=type("Tensor", (), {}), no_grad=nullcontext,
                           is_autocast_enabled=lambda: False))
    monkeypatch.setattr(_state, "unchanged", lambda *a, **kw: lambda: True)
    before, after = {
        "state": (0., -0.), "argument": (0., -0.), "mapping": ({0: 0, 1: 1}, {1: 1, 0: 0}),
        "type": (True, 1), "unsupported": (1, [5]),
    }[mode]
    layer = Layer(before)
    original = layer.forward
    with frozen_replay([layer], state_token=lambda m: m.value, deterministic=True) as counts:
        for value in (before, before, after, after):
            if mode == "argument":
                assert layer.forward(value) == original(value)
            else:
                layer.value = value
                assert layer.forward() == original()
        if mode == "argument":
            assert counts["captured"] == counts["replayed"] == 2
        else:
            assert counts["invalidated"] == counts["replayed"] == 1
            assert counts["rejected"] == {"external_state": 2}
    assert layer.forward == original

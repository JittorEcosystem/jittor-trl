import math
import random
import sys
from types import SimpleNamespace as Obj

import pytest

from jittor_trl_cuda.critic import critic_cache
from jittor_trl_cuda.prefix import shared_prefix
from test_shared_prefix import Core, Output, Tensor


@pytest.mark.parametrize("before,after,encode", [
    (0.0, -0.0, lambda v: b"+" if math.copysign(1, v) > 0 else b"-"),
    ({"a": 1, "b": 2}, {"b": 2, "a": 1}, lambda v: next(iter(v)).encode()),
    ({True: 1}, {1: 1}, lambda v: type(next(iter(v))).__name__.encode()),
])
def test_external_state_identity(monkeypatch, before, after, encode):
    monkeypatch.setitem(sys.modules, "torch", Obj(Tensor=Tensor))
    current = [before]

    class Model(Core):
        def modules(self):
            return (self, self.body.norm)

        def forward(self, input_ids, **kw):
            self.calls += 1
            value = Tensor(input_ids.data + encode(current[0]))
            return Output(last_hidden_state=self.body.norm(value))

    frozen = Tensor(b"w")
    a, b = Model(frozen, 1), Model(frozen, 1)
    ids = Tensor(b"abc")
    with shared_prefix(a, b, a.body.norm, b.body.norm, step=lambda: 1,
                       state_token=lambda _: current[0]) as stats:
        assert a.forward(ids).last_hidden_state == b"abc" + encode(before)
        assert b.forward(ids).last_hidden_state == b"abc" + encode(before)
        assert stats["hits"] == 1
        current[0] = after
        assert b.forward(ids).last_hidden_state == b"abc" + encode(after)
        assert stats["hits"] == 1 and b.calls == 1


def test_critic_external_rng_and_signed_zero(monkeypatch):
    from test_frozen_critic import Core as Critic, Tensor as Value

    monkeypatch.setitem(sys.modules, "torch", Obj(Tensor=Value))
    rng = random.Random(113)
    core = Critic()
    state = {"scale": 0.0}
    kw = dict(input_ids=Value(b"ab"), attention_mask=Value(b"11"), output_hidden_states=True)
    with critic_cache(core, core, step=lambda: 0,
                      state_token=lambda: (rng.getstate(), state)) as counts:
        first = core.forward(**kw)
        assert core.forward(**kw) is first
        rng.random()
        second = core.forward(**kw)
        assert second is not first
        assert core.forward(**kw) is second
        state["scale"] = -0.0
        assert core.forward(**kw) is not second
        assert counts["hits"] == 2 and core.calls == 3


def test_nested_keys_do_not_use_python_numeric_equality():
    from jittor_trl_cuda.critic import _key

    fake = Obj(Tensor=Tensor)
    pairs = [
        ({(0.0,): "v"}, {(-0.0,): "v"}),
        ({(True,): "v"}, {(1,): "v"}),
        ({"a": {"z": 2, "x": 1}}, {"a": {"x": 1, "z": 2}}),
        ({"a": (0.0,)}, {"a": (-0.0,)}),
    ]
    for first, second in pairs:
        assert _key(first, fake, 0) != _key(second, fake, 0)
        assert _key(first, fake, 0) == _key(dict(first), fake, 0)


def test_unsupported_mapping_key_is_never_compared():
    from jittor_trl_cuda.critic import _key

    class Custom:
        def __eq__(self, other):
            raise AssertionError("unexpected comparison")
        __hash__ = object.__hash__

    with pytest.raises(ValueError, match="mapping key"):
        _key({Custom(): 12}, Obj(Tensor=Tensor), 0)

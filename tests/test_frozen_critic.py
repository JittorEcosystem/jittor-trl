import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from frozen_critic import critic_entry


class Tensor:
    ndim = 2
    shape = (1, 2)
    device = "cuda"
    dtype = "int64"
    requires_grad = False
    _version = 0

    def __init__(self, values):
        self.values = values

    def numel(self):
        return len(self.values)

    def detach(self):
        return self

    cpu = numpy = detach

    def stride(self):
        return self.shape[-1], 1

    def tobytes(self):
        return self.values


class Core:
    def __init__(self):
        self.config = NS(use_cache=False)
        self.w, self.b = Tensor(b"aa"), Tensor(b"bb")
        self.calls = 0

    def modules(self):
        return [self]

    def parameters(self):
        return (self.w,)

    def buffers(self):
        return (self.b,)

    def forward(self, **kw):
        self.calls += 1
        self.kwargs = kw
        return NS(hidden_states=(Tensor(b"hh"),))


@pytest.mark.parametrize("change", ["ids", "mask", "step", "weight", "buffer", "replace", "grad", "past", "cache"])
def test_critic(change):
    c = Core()
    step = [0]
    stats = dict(hits=0, misses=0)
    run = critic_entry(c, NS(Tensor=Tensor), lambda: step[0], stats)[2]
    kv = dict(input_ids=Tensor(b"ax"), attention_mask=Tensor(b"11"), output_hidden_states=True)
    first = run(**kv, return_dict=True, pixel_values=None)
    assert c.kwargs["use_cache"] is False
    assert run(**kv, use_cache=False) is first and stats["hits"] == 1
    if change == "ids":
        kv["input_ids"].values = b"bx"
    elif change == "mask":
        kv["attention_mask"].values = b"01"
    elif change == "step":
        step[0] += 1
    elif change == "replace":
        c.w = Tensor(b"aa")
    elif change == "grad":
        c.w.requires_grad = True
        with pytest.raises(ValueError):
            critic_entry(c, None, None, stats)
    elif change == "buffer":
        c.b._version += 1
    elif change == "weight":
        c.w._version += 1
    elif change == "past":
        kv["past_key_values"] = object()
    else:
        c.config.use_cache = True
    assert run(**kv) is not first and c.calls == 2


def test_critic_preserves_explicit_generation():
    c = Core()
    run = critic_entry(c, NS(Tensor=Tensor), lambda: 0, dict(hits=0, misses=0))[2]
    run(input_ids=Tensor(b"ab"), output_hidden_states=True, use_cache=True)
    assert c.kwargs["use_cache"] is True
    run(input_ids=Tensor(b"ab"), output_hidden_states=False)
    assert "use_cache" not in c.kwargs

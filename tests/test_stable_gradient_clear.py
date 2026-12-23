from types import SimpleNamespace as NS
import sys
import pytest
from jittor_trl_cuda.training import stable_gradient_clear


class Module:
    def __init__(self):
        self.items = [NS(grad=3, requires_grad=train, device=NS(type="cuda")) for train in (False,True,True)]
        self.original_calls = []
    def parameters(self):
        return iter(self.items)
    def zero_grad(self, set_to_none=True):
        self.original_calls.append(set_to_none)
        for p in self.items:
            if p.grad is not None:
                p.grad = None if set_to_none else 0


@pytest.fixture
def model(monkeypatch):
    jt = NS()
    monkeypatch.setitem(sys.modules,"jittor",jt)
    monkeypatch.setitem(sys.modules,"torch",NS(nn=NS(Module=Module)))
    monkeypatch.setitem(sys.modules,"jittor.compat.torch.publication",NS(namespace_owner=lambda torch:jt))
    return Module()


def test_roster(model):
    with stable_gradient_clear(model,fixed_topology=True) as stats:
        model.zero_grad()
        assert all(p.grad is None for p in model.items)
        model.items[0].requires_grad=True
        model.items[0].grad=7
        model.zero_grad(False)
        assert model.items[0].grad==0
        model.zero_grad()
        assert model.items[0].grad is None
    assert model.original_calls==[False] and stats==dict(hits=2,fallback=1)
    assert "zero_grad" not in vars(model)


def test_changed_version(model):
    version=[3]
    with stable_gradient_clear(model,topology_version=lambda:version[0]) as stats:
        model.zero_grad()
        version[0]+=1
        model.items[1]=Module().items[0]
        model.zero_grad()
        assert model.items[1].grad is None
        model.zero_grad()
    assert stats==dict(hits=1,fallback=2)


def test_unsupported_and_exit(model):
    with pytest.raises(ValueError):
        with stable_gradient_clear(model):
            pass
    with pytest.raises(RuntimeError,match="roster"):
        with stable_gradient_clear(model,fixed_topology=True):
            model.items.pop()
    assert "zero_grad" not in vars(model)
    with pytest.raises(LookupError):
        with stable_gradient_clear(model,fixed_topology=True):
            raise LookupError
    assert "zero_grad" not in vars(model)
    model.zero_grad=lambda:None
    with pytest.raises(ValueError):
        with stable_gradient_clear(model,fixed_topology=True):
            pass

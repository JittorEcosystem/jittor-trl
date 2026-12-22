import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fixed_training import _check, _temporary


class Owner:
    def train(self):
        return "original"


def test_scoped_rollback():
    owner = Owner()
    with pytest.raises(ValueError):
        with _temporary([(owner, "train", lambda: 1)]):
            assert owner.train() == 1
            with pytest.raises(RuntimeError, match="owner"):
                with _temporary([(owner, "train", lambda: 2)]):
                    pytest.fail()
            raise ValueError
    assert owner.train() == "original" and "train" not in vars(owner)


def test_scoped_conflict_and_partial_install():
    first, second = Owner(), Owner()
    second.train = lambda: "external"
    entries = [(first, "train", lambda: 1), (second, "train", lambda: 2)]
    with pytest.raises(RuntimeError, match="owner"):
        with _temporary(entries):
            pytest.fail()
    assert first.train() == "original" and second.train() == "external"
    del second.train
    with pytest.raises(RuntimeError, match="changed"):
        with _temporary(entries):
            second.train = lambda: "new"
    assert first.train() == "original" and second.train() == "new"


def test_fixed_parameter_inventory():
    head = SimpleNamespace(requires_grad=True, grad=None)
    body = SimpleNamespace(requires_grad=False, grad=None)
    model = SimpleNamespace(parameters=lambda: iter([body, head]))
    opt = SimpleNamespace(param_groups=[{"params": [head]}])
    _check(model, opt, head)
    body.requires_grad = True
    with pytest.raises(RuntimeError):
        _check(model, opt, head)
    body.requires_grad = False
    body.grad = object()
    with pytest.raises(RuntimeError):
        _check(model, opt, head)
    body.grad = None
    opt.param_groups[0]["params"] = [body]
    with pytest.raises(RuntimeError):
        _check(model, opt, head)


def test_fixed_parameter_groups_keep_model_order():
    # Equal-valued parameters must still be compared by identity.
    a, b, wrong = [SimpleNamespace(requires_grad=True, grad=None) for _ in range(3)]
    body = SimpleNamespace(requires_grad=False, grad=None)
    model = SimpleNamespace(parameters=lambda: iter([a, body, b]))
    opt = SimpleNamespace(param_groups=[{"params": [b]}, {"params": [a]}])
    actual = _check(model, opt, [b, a])
    assert actual[0] is a and actual[1] is b
    for invalid in ([], [a], [b, b], [a, b, a], [a, wrong], [a, body]):
        with pytest.raises(RuntimeError):
            _check(model, opt, invalid)
        bad = SimpleNamespace(param_groups=[{"params": invalid}])
        with pytest.raises(RuntimeError):
            _check(model, bad, (a, b))
    body.grad = object()
    with pytest.raises(RuntimeError):
        _check(model, opt, (a, b))

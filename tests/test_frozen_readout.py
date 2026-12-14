from pathlib import Path
from types import SimpleNamespace as NS
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from frozen_readout import _entry
from fixed_training import _temporary


class Head:
    bias = None

    def __init__(self):
        self.weight = NS(shape=(49280, 2048), requires_grad=False, device=NS(type="cuda"), dtype="fp32")

    def forward(self, x):
        return "original"


def test_unsafe_weight_and_unmeasured_shapes():
    head = Head()
    with pytest.raises(ValueError):
        _entry(head, None, None, 4)
    head.weight.requires_grad = True
    with pytest.raises(RuntimeError):
        _entry(head, None, None, 3)


def test_owner_and_rollback():
    head = Head()
    torch = NS(autograd=NS(Function=object), float32="fp32")
    x = NS(shape=(2, 3, 2048), device=head.weight.device, dtype="fp32")
    with pytest.raises(ValueError):
        with _temporary([_entry(head, torch, None, 3)]):
            assert head.forward(NS(shape=(2, 10, 2048))) == "original"
            head.weight = Head().weight
            assert head.forward(x) == "original"
            raise ValueError
    assert "forward" not in vars(head)

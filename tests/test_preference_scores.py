from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from preference_scores import _entry, _eligible
from fixed_training import _temporary


class Trainer:
    @staticmethod
    def get_batch_logps(logits, labels, **kw):
        return "original"


def inputs():
    cuda = NS(type="cuda")
    return (NS(shape=(4, 256, 248320), device=cuda, dtype="f32", requires_grad=True),
            NS(shape=(4, 256), device=cuda, dtype="i64", requires_grad=False),
            NS(float32="f32", int64="i64", is_grad_enabled=lambda: True))


@pytest.mark.parametrize("side,field,value", [
    (0, "device", NS(type="cpu")), (1, "device", NS(type="cpu")), (0, "shape", (2, 256, 248320)),
    (0, "shape", (4, 255, 248320)), (0, "shape", (4, 256, 0)), (1, "shape", (4, 255)),
    (0, "requires_grad", False), (0, "dtype", "f16"), (1, "dtype", "i32"),
    (2, "is_grad_enabled", lambda: False),
])
def test_reject_outside_profile(side, field, value):
    args = inputs()
    setattr(args[side], field, value)
    assert not _eligible(*args, average=False, encoder=False, task="cpo")


def test_scoped_routing():
    x, y, torch = inputs()
    assert _eligible(x, y, torch, average=True, encoder=False, task="orpo")
    trainer = Trainer()
    with pytest.raises(ValueError, match="test"):
        with _temporary([_entry(trainer, torch, "cpo", lambda x, y: "selected")]):
            assert trainer.get_batch_logps(x, y) == "selected"
            assert trainer.get_batch_logps(x, y, average_log_prob=True) == "original"
            assert trainer.get_batch_logps(x, y, is_encoder_decoder=True) == "original"
            raise ValueError("test")
    assert "get_batch_logps" not in vars(trainer)

@pytest.mark.parametrize("shape", [(3,127,49153),(1,31,32003),(2,513,8193)])
def test_dynamic_preference(shape):
    x, labels, torch = inputs()
    x.shape = shape
    labels.shape = shape[:2]
    assert _eligible(x, labels, torch, average=False, encoder=False, task="cpo")
    assert _eligible(x, labels, torch, average=True, encoder=False, task="orpo")

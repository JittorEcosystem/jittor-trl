from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vision_preference as vp


def test_context_is_local_and_restores():
    class Model:
        def forward(self):
            return 0

    model = Model()
    with pytest.raises(ValueError):
        with vp._temporary(model, "forward", lambda: 1):
            assert model.forward() == 1 and Model().forward() == 0
            with pytest.raises(RuntimeError, match="override"):
                with vp._temporary(model, "forward", lambda: 2):
                    pytest.fail()
            raise ValueError()
    assert model.forward() == 0 and "forward" not in vars(model)


def test_no_rewrite_for_foreign_source():
    with pytest.raises(RuntimeError, match="Unexpected DPO"):
        vp._suffix(test_no_rewrite_for_foreign_source)


def test_suffix_guards():
    trainer = SimpleNamespace(model=SimpleNamespace(training=True), use_weighting=False,
                              precompute_ref_logps=True, ld_alpha=None, loss_types=["sigmoid"])
    inputs = dict(input_ids=SimpleNamespace(shape=(2, 91)), pixel_values=True,
                  completion_mask=True, ref_chosen_logps=True, ref_rejected_logps=True)
    assert vp._eligible(trainer, inputs, False)
    assert not vp._eligible(trainer, inputs, True)
    trainer.loss_types = ["sigmoid", "bco_pair", "sft"]
    assert vp._eligible(trainer, inputs, False)
    for name, value in (("use_weighting", True), ("precompute_ref_logps", False),
                        ("ld_alpha", 1.), ("loss_types", ["ipo"])):
        assert not vp._eligible(SimpleNamespace(**{**vars(trainer), name: value}), inputs, False)
    for key in inputs:
        assert not vp._eligible(trainer, {k:v for k,v in inputs.items() if k != key}, False)

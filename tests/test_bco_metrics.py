from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bco_metrics import _slices, _entry
from fixed_training import _temporary


@pytest.mark.parametrize("labels", [[True, False], [False, True], [True, True], [False, False]])
def test_contiguous_groups(labels):
    for sign, span in zip((True, False), _slices(labels)):
        assert [0, 1][span] == [i for i, value in enumerate(labels) if value is sign]


@pytest.mark.parametrize("labels", [None, [1, 0], [True, 0], [None], []])
def test_invalid_labels(labels):
    assert _slices(labels) is None


class Fake:
    model = object()
    accelerator = SimpleNamespace(num_processes=2)
    def get_batch_loss_metrics(self, model, batch, do_train=True):
        return do_train


def test_fallback_and_rollback():
    trainer = Fake()
    with pytest.raises(ValueError):
        with _temporary([_entry(trainer, None)]):
            assert trainer.get_batch_loss_metrics(trainer.model, {"label": [True, False]})
            assert not trainer.get_batch_loss_metrics(trainer.model, {}, False)
            raise ValueError
    assert "get_batch_loss_metrics" not in vars(trainer)


def test_ownership():
    trainer = Fake()
    trainer.get_batch_loss_metrics = lambda *a: 0
    with pytest.raises(RuntimeError, match="owner"):
        with _temporary([_entry(trainer, None)]):
            pytest.fail()


@pytest.mark.parametrize("n", [1, 3, 7, 32])
def test_arbitrary_batches(n):
    import numpy as np
    values = np.arange(n)
    for labels in ([i % 2 == 0 for i in range(n)], [i < n // 2 for i in range(n)], [False] * n):
        for flag, index in zip((True, False), _slices(labels)):
            assert list(values[index]) == [i for i, x in enumerate(labels) if x is flag]

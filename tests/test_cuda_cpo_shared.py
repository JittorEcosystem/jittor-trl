from types import SimpleNamespace as NS

import numpy as np
import pytest

from jittor_trl_cuda import _cuda, count_calls


class Trainer:
    is_encoder_decoder = aux_loss_enabled = False
    cpo_alpha = 1
    accelerator = NS(num_processes=1, device="cuda")
    pad_token_id = 7

    def concatenated_inputs(self, batch, **kwargs):
        assert kwargs == dict(is_encoder_decoder=False, padding_value=7, device="cuda")
        return batch


@pytest.mark.parametrize("condition", ["subclass", "encoder", "aux", "distributed", "override", "disabled"])
def test_cpo_unsupported(condition):
    class Child(Trainer):
        pass
    obj = Child() if condition == "subclass" else Trainer()
    obj.is_encoder_decoder = condition == "encoder"
    obj.aux_loss_enabled = condition == "aux"
    obj.accelerator = NS(num_processes=2 if condition == "distributed" else 1)
    obj.cpo_alpha = 0 if condition == "disabled" else 1
    score = object()
    obj.get_batch_logps = None if condition == "override" else score
    fn = _cuda._cpo_forward(Trainer, lambda self, model, batch: (model, batch), score, None)
    assert fn(obj, 1, 2) == (1, 2)


@pytest.mark.parametrize("kind", ["sigmoid", "ipo", "simpo"])
@pytest.mark.parametrize("n", [1, 3, 5])
def test_cpo_token_denominator_and_logits(kind, n, monkeypatch):
    monkeypatch.setattr(_cuda, "_eligible", lambda *a: True)
    x = np.arange(n * 2 * 7 * 3, dtype=np.float32).reshape(2*n, 7, 3)
    labels = np.ones((2*n, 7), dtype=np.int64)
    for i, row in enumerate(labels):
        row[1:2+i%5] = -100
    totals = -np.arange(1, 2*n+1, dtype=np.float32)
    calls = []

    def score(v, y, average_log_prob, is_encoder_decoder):
        assert v is x and y is labels and not average_log_prob and not is_encoder_decoder
        calls.append("score")
        return totals

    def model(ids, attention_mask, use_cache):
        assert not use_cache
        calls.append("model")
        return NS(logits=x)

    obj = Trainer()
    obj.loss_type = kind
    obj.get_batch_logps = score
    joined = dict(chosen_labels=labels[:n], concatenated_labels=labels,
                  concatenated_input_ids=labels, concatenated_attention_mask=labels)
    fn = _cuda._cpo_forward(Trainer, None, score, np)
    with count_calls() as hits:
        a, b, u, v, loss = fn(obj, model, joined)
    count = (labels[:, 1:] != -100).sum(-1)
    np.testing.assert_array_equal(np.concatenate([a, b]), totals if kind == "sigmoid" else totals/count)
    np.testing.assert_array_equal(np.concatenate([u, v]), x)
    assert loss == -totals[:n].sum()/count[:n].sum()
    assert calls == ["model", "score"] and hits == {"cpo_shared_nll": 1}

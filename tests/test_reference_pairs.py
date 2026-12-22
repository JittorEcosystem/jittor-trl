from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from reference_pairs import pair_batch

torch = SimpleNamespace(long=int, float32=float, tensor=lambda data, dtype: data)


def row(i):
    return dict(prompt_ids=[i], chosen_ids=[3, 4], rejected_ids=[5],
                ref_chosen_logps=-i, ref_rejected_logps=-2*i)


def test_pair_order_and_masks():
    batch = pair_batch([row(1), row(2)], 9, 3, torch)
    assert batch["input_ids"] == [[1, 3, 4], [2, 3, 4], [1, 5, 9], [2, 5, 9]]
    assert batch["attention_mask"] == [[1, 1, 1]] * 2 + [[1, 1, 0]] * 2
    assert batch["completion_mask"] == [[0, 1, 1]] * 2 + [[0, 1, 0]] * 2
    assert batch["ref_chosen_logps"] == [-1, -2]
    assert batch["ref_rejected_logps"] == [-2, -4]


def test_pair_invalid_reference_and_overflow():
    bad = row(1)
    del bad["ref_chosen_logps"]
    with pytest.raises(ValueError, match="Incomplete"):
        pair_batch([row(2), bad], 0, 4, torch)
    with pytest.raises(ValueError, match="exceeds"):
        pair_batch([row(1)], 0, 2, torch)


def test_supervised_masks_prompt_and_padding():
    from supervised_pairs import supervised
    tokenizer = SimpleNamespace(eos_token_id=9, pad_token_id=0,
                                encode=lambda x, **kw: [1,2] if x == "q" else [3])
    rows = [dict(prompt="q", chosen=" a")]
    sample, = supervised(rows, tokenizer, 5)
    assert sample == dict(input_ids=[1,2,3,9,0], attention_mask=[1,1,1,1,0],
                          labels=[-100,-100,3,9,-100])
    with pytest.raises(ValueError, match="oversized"):
        supervised(rows, tokenizer, 3)

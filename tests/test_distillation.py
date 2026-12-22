from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_distillation import distill_example


def test_distillation_truncation_and_padding():
    tok = SimpleNamespace(pad_token_id=0, encode=lambda x, **kw: list(map(int, x)))
    result = distill_example([{"content": "123"}, {"content": "456"}], tok, span=2)
    assert result == dict(input_ids=[2,3,4,5], prompts=[2,3], attention_mask=[1,1,1,1],
                          labels=[-100,-100,4,5])
    result = distill_example([{"content": "1"}, {"content": "2"}], tok, span=2)
    assert result == dict(input_ids=[0,1,2,0], prompts=[0,1], attention_mask=[0,1,1,0],
                          labels=[-100,-100,2,-100])
    with pytest.raises(ValueError, match="Empty"):
        distill_example([{"content": "1"}, {"content": ""}], tok)

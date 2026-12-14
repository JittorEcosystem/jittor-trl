import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from real_model_data import _messages, _check_text


def test_chat_content():
    row = {"prompt": [{"role": "user", "content": "Question 7"}],
           "completion": [{"role": "assistant", "content": "Answer 7"}]}
    messages = _messages("SmolVLM2-2.2B Instruct", row)
    assert messages[1]["content"] == [{"type": "text", "text": "Answer 7"}]
    assert _messages("Qwen3.5-2B", row)[0]["content"] == "Question 7"
    assert row["completion"][0]["content"] == "Answer 7"
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: ids)
    _check_text(tokenizer, "Question 7 Answer 7", row)
    with pytest.raises(ValueError, match="dropped"):
        _check_text(tokenizer, "User: Question 7 Assistant:", row)

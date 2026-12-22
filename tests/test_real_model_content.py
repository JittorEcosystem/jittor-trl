import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from real_model_data import _messages, _check_text


def test_chat_content():
    row = {"prompt": [{"role": "user", "content": "Question 7"}],
           "completion": [{"role": "assistant", "content": "Answer 7"}]}
    messages = _messages(True, row)
    assert messages[1]["content"] == [{"type": "text", "text": "Answer 7"}]
    assert _messages(False, row)[0]["content"] == "Question 7"
    assert row["completion"][0]["content"] == "Answer 7"
    tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: ids)
    _check_text(tokenizer, "Question 7 Answer 7", row)
    with pytest.raises(ValueError, match="dropped"):
        _check_text(tokenizer, "User: Question 7 Assistant:", row)


@pytest.mark.parametrize("structured", [False, True])
def test_probe_detects_rendered_content(structured):
    from real_model_data import structured_content

    def render(messages, **kwargs):
        items = [m["content"] for m in messages]
        if structured and isinstance(items[0], str):
            return "User: Assistant:"
        return " ".join(item[0]["text"] if structured else item for item in items)

    assert structured_content(SimpleNamespace(apply_chat_template=render)) is structured


def test_reject_lossy_template():
    from real_model_data import structured_content
    with pytest.raises(ValueError, match="preserve"):
        structured_content(SimpleNamespace(apply_chat_template=lambda *a, **kw: "TestUser483"))


def test_model_name_cannot_select_format():
    with pytest.raises(TypeError, match="structured_content"):
        _messages("unseen-checkpoint", {})

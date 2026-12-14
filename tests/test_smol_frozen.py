import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from smol_frozen import _replace, _frozen


def test_attention_ownership():
    old, direct, other = object(), object(), object()
    owner = SimpleNamespace(attn=old)
    with pytest.raises(ValueError):
        with _replace(owner, "attn", old, direct):
            with pytest.raises(RuntimeError, match="owner"):
                with _replace(owner, "attn", old, other):
                    pytest.fail()
            raise ValueError
    assert owner.attn is old
    with pytest.raises(RuntimeError, match="changed"):
        with _replace(owner, "attn", old, direct):
            owner.attn = other
    assert owner.attn is other


def test_trainable_nested_input_rejected():
    block = SimpleNamespace(forward=lambda **kwargs: pytest.fail())
    frozen = _frozen(block, SimpleNamespace(Tensor=SimpleNamespace))
    with pytest.raises(RuntimeError, match="trainable"):
        frozen(inputs=[SimpleNamespace(requires_grad=True)])

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from smol_reward import _combined


def test_bias_or_trainable_projection_refused():
    m = SimpleNamespace(parameters=lambda: [], gate_proj=SimpleNamespace(bias=1), up_proj=None)
    with pytest.raises(RuntimeError, match="frozen"):
        _combined(m, None)
    m.parameters=lambda: [SimpleNamespace(requires_grad=True)]
    with pytest.raises(RuntimeError, match="frozen"):
        _combined(m, None)


def test_gradient_input_bypasses_fused_path():
    proj = SimpleNamespace(bias=None, weight=SimpleNamespace(shape=(8192,2048)))
    m = SimpleNamespace(parameters=lambda: [], gate_proj=proj, up_proj=proj, forward=lambda x: x)
    x = SimpleNamespace(requires_grad=True)
    assert _combined(m, None)[2](x) is x

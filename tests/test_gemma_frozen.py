import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gemma_frozen as gemma


def test_reject_different_source(tmp_path):
    path = tmp_path / "model.py"
    path.write_bytes(b"unknown")
    with pytest.raises(RuntimeError, match="source"):
        gemma._check(None, path)


@pytest.mark.parametrize("target", ["decoder", "projection"])
def test_reject_trainable_body(tmp_path, monkeypatch, target):
    path = tmp_path / "model.py"
    path.write_bytes(b"fixture")
    monkeypatch.setattr(gemma, "_SOURCE", gemma.hashlib.sha256(path.read_bytes()).hexdigest())

    class Blocks(list):
        def parameters(self):
            yield SimpleNamespace(requires_grad=target == "decoder")

    norm = SimpleNamespace(parameters=lambda: [SimpleNamespace(requires_grad=target == "projection")])
    text = SimpleNamespace(layers=Blocks(range(35)), per_layer_projection_norm=norm)
    with pytest.raises(RuntimeError, match="frozen"):
        gemma._check(text, path)

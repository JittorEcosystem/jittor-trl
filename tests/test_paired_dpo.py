"""CPU-only ownership, rollback and scope checks for the DPO integration."""
import sys
from types import SimpleNamespace
import pytest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paired_dpo as dpo


def test_patch_and_rollback(tmp_path, monkeypatch):
    path = tmp_path / "utils.py"
    path.write_text("def selective_log_softmax(logits, index): return 'original'")
    scope = {"__name__": dpo._UTILS}
    exec(compile(path.read_text(), str(path), "exec"), scope)
    original = scope["selective_log_softmax"]
    utils = SimpleNamespace(__file__=str(path), selective_log_softmax=original)
    module = SimpleNamespace(__name__=dpo._TARGET, __file__=str(path),
                             selective_log_softmax=original,
                             torch=SimpleNamespace(is_grad_enabled=lambda: False))
    monkeypatch.setitem(sys.modules, dpo._UTILS, utils)
    digest = dpo.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(dpo, "_UTILS_SHA", digest)
    monkeypatch.setattr(dpo, "_DPO_SHAS", {digest})
    monkeypatch.setattr(dpo.metadata, "version", lambda name: "0.29.1")
    changes = []
    def replace(owner, name, value, expected):
        assert getattr(owner, name) is expected
        changes.append((owner, name, expected))
        setattr(owner, name, value)
    assert dpo.patch(module, _replace=replace)
    assert module.selective_log_softmax(None, None) == "original"
    assert not dpo.patch(module, _replace=replace)
    assert utils.selective_log_softmax is original
    assert len(changes) == 1
    setattr(*changes.pop())
    assert module.selective_log_softmax is original
    module.selective_log_softmax = lambda *args: None
    with pytest.raises(RuntimeError, match="ownership"):
        dpo.patch(module, _replace=replace)
    path.write_text("changed")
    with pytest.raises(RuntimeError, match="source"):
        dpo.patch(module, _replace=replace)
    monkeypatch.setattr(dpo.metadata, "version", lambda name: "0.30.0")
    with pytest.raises(RuntimeError, match="requires TRL"):
        dpo.patch(module, _replace=replace)
    assert not changes


@pytest.mark.parametrize("change", [
    {"requires_grad": False}, {"dtype": "bfloat16"}, {"ndim": 2},
    {"shape": (4, 10, 10)}, {"device": SimpleNamespace(type="npu")},
    {"numel": lambda: 0},
])
def test_unsupported_inputs_delegate(change):
    tensor = dict(requires_grad=True, dtype="float32", ndim=3, shape=(2, 10, 10),
                  device=SimpleNamespace(type="cpu"), numel=lambda: 200)
    tensor.update(change)
    torch = SimpleNamespace(is_grad_enabled=lambda: True, float32="float32")
    selected = dpo._adapt(lambda logits, index: "original", torch)
    assert selected(SimpleNamespace(**tensor), SimpleNamespace(shape=(2, 10))) == "original"

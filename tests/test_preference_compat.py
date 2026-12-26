"""Compatibility registration and rollback without importing a backend."""
from types import SimpleNamespace as NS
import sys

import pytest

import jittor_trl
import jittor_trl_cuda
from jittor_trl_cuda import _cuda


@pytest.mark.parametrize("task", ["kto", "bco", "cpo"])
def test_preference_compatibility(monkeypatch, task):
    callbacks = {}
    target = f"trl.experimental.{task}.{task}_trainer"
    monkeypatch.setattr(jittor_trl, "arm", lambda: None)
    monkeypatch.setitem(sys.modules, "jittor.compat.module_patcher", NS(
        install_module_patches=lambda **kw: NS(ok=True),
        register_module_patch=callbacks.__setitem__,
    ))
    assert jittor_trl_cuda.enable_score_compatibility(task=task).ok
    assert callbacks == {target: _cuda.compatibility_patch}
    torch, jt = NS(), NS()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "jittor", jt)
    monkeypatch.setitem(sys.modules, "jittor.compat.torch.publication", NS(namespace_owner=lambda t: jt))
    from pathlib import Path
    root = Path(__file__).parents[1] / "upstream/trl/trl"
    path = root / "trainer/utils.py"
    scope = {"__name__": "trl.trainer.utils"}
    exec(compile("def selective_log_softmax(x, y): return None", str(path), "exec"), scope)
    original = scope["selective_log_softmax"]
    utils = NS(__file__=str(path), __name__=scope["__name__"], selective_log_softmax=original)
    monkeypatch.setitem(sys.modules, "trl.trainer", NS(utils=utils))
    monkeypatch.setattr(_cuda, "version", lambda k: {"trl":"0.29.1", "transformers":"5.9.0"}[k])
    module = NS(__file__=str(root / f"experimental/{task}/{task}_trainer.py"),
                __name__=target, selective_log_softmax=original)
    def replace(owner, name, fn, *, expected):
        assert owner is module and name == "selective_log_softmax" and expected is original
        setattr(owner, name, fn)
    apply = callbacks[target]
    assert apply(module, _replace=replace)
    assert module.selective_log_softmax._jittor_trl_vector
    assert not apply(module, _replace=replace)
    assert utils.selective_log_softmax is original
    module.selective_log_softmax = original
    assert apply(module, _replace=replace)
    foreign = lambda *_: None
    module.selective_log_softmax = foreign
    with pytest.raises(RuntimeError, match="Unexpected scoring owner"):
        apply(module, _replace=replace)
    assert module.selective_log_softmax is foreign
    module.__file__ = str(path)
    with pytest.raises(RuntimeError, match="Unexpected TRL CUDA sources"):
        apply(module, _replace=replace)


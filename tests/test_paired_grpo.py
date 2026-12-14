import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import paired_grpo as scope


def test_scoped_grpo(tmp_path, monkeypatch):
    path = tmp_path / "utils.py"
    path.write_text("def selective_log_softmax(x, y): return x")
    env = {"__name__": "trl.trainer.utils"}
    exec(compile(path.read_text(), str(path), "exec"), env)
    original = env["selective_log_softmax"]
    utils = SimpleNamespace(__file__=str(path), selective_log_softmax=original)
    module = SimpleNamespace(**vars(utils), torch=SimpleNamespace(is_grad_enabled=lambda: False))
    digest = scope.sha256(path.read_bytes()).hexdigest()
    monkeypatch.setattr(scope, "_GRPO_SHA", digest)
    monkeypatch.setattr(scope, "_UTILS_SHA", digest)
    monkeypatch.setattr(scope.metadata, "version", lambda name: "0.29.1")
    with pytest.raises(ValueError):
        with scope._scoped(module, utils):
            assert module.selective_log_softmax is not original
            assert module.selective_log_softmax(17, None) == 17
            assert utils.selective_log_softmax is original
            with pytest.raises(RuntimeError, match="owner"):
                with scope._scoped(module, utils):
                    pytest.fail()
            raise ValueError()
    assert module.selective_log_softmax is original
    path.write_text("# modified")
    with pytest.raises(RuntimeError, match="pinned"):
        with scope._scoped(module, utils):
            pytest.fail()

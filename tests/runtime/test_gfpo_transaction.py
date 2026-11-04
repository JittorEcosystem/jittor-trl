"""Integration ownership uses the real Jittor transaction ledger."""
from types import SimpleNamespace
import pytest
from jittor.compat.transaction import TransactionConflict, release_runtime_hooks, runtime_hook
from jittor_trl import _gfpo


def target():
    class Base:
        def _generate(self):return (1,2,None,4,5,6,7)
    class Trainer(Base):
        def _generate_and_score_completions(self):return self._generate()
    return SimpleNamespace(GFPOTrainer=Trainer),Trainer


def test_hook_rollback_restores_inherited_methods(monkeypatch):
    monkeypatch.setattr(_gfpo,"_verify_source",lambda module:(None,None))
    monkeypatch.setattr(_gfpo,"_verify_methods",lambda *args:None)
    module,cls=target(); original=cls._generate_and_score_completions
    with runtime_hook("trl.gfpo.test.rollback"):
        _gfpo.patch(module)
    assert "_generate" in vars(cls)
    release_runtime_hooks("trl.gfpo.test.rollback")
    assert "_generate" not in vars(cls)
    assert cls._generate_and_score_completions is original


def test_hook_detects_external_replacement(monkeypatch):
    monkeypatch.setattr(_gfpo,"_verify_source",lambda module:(None,None))
    monkeypatch.setattr(_gfpo,"_verify_methods",lambda *args:None)
    module,cls=target()
    with runtime_hook("trl.gfpo.test.conflict"):
        _gfpo.patch(module)
    foreign=lambda self: "foreign"
    cls._generate=foreign
    with pytest.raises(TransactionConflict):
        release_runtime_hooks("trl.gfpo.test.conflict")
    assert cls._generate is foreign


def test_partial_install_is_rolled_back(monkeypatch):
    monkeypatch.setattr(_gfpo,"_verify_source",lambda module:(None,None))
    monkeypatch.setattr(_gfpo,"_verify_methods",lambda *args:None)
    def fail(_):raise RuntimeError("injected")
    monkeypatch.setattr(_gfpo,"_adapt_score",fail)
    module,cls=target(); original=cls._generate_and_score_completions
    with pytest.raises(RuntimeError,match="injected"):
        with runtime_hook("trl.gfpo.test.partial"):
            _gfpo.patch(module)
    assert "_generate" not in vars(cls)
    assert cls._generate_and_score_completions is original

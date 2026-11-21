"""Source and scope contracts for the bounded GFPO adapter."""
from types import SimpleNamespace
import pytest
from jittor_trl import _gfpo


def fixture(monkeypatch, tmp_path):
    package=tmp_path/"trl"; gfpo=package/"experimental/gfpo/gfpo_trainer.py"; grpo=package/"trainer/grpo_trainer.py"
    gfpo.parent.mkdir(parents=True);grpo.parent.mkdir(parents=True)
    gfpo.write_text("gfpo");grpo.write_text("grpo")
    monkeypatch.setattr(_gfpo, "_GFPO_SHA", _gfpo.sha256(gfpo.read_bytes()).hexdigest())
    monkeypatch.setattr(_gfpo, "_GRPO_SHA", _gfpo.sha256(grpo.read_bytes()).hexdigest())
    monkeypatch.setattr(_gfpo.metadata, "version", lambda name: "0.29.1")
    class Base:
        def _generate(self, tool_mask=None):return ("p", "c", tool_mask, "decoded", 3, "lp", {"x":1})
    class Trainer(Base):
        def _generate_and_score_completions(self, fail=False, tool_mask=None):
            if fail:raise ValueError("original failure")
            p,c,n,l,e=self._generate(tool_mask=tool_mask)
            return (p,c,n,l,e)
    Base._generate.__module__="trl.trainer.grpo_trainer"
    Base._generate.__code__=Base._generate.__code__.replace(co_filename=str(grpo))
    Trainer._generate_and_score_completions.__module__=_gfpo._TARGET
    Trainer._generate_and_score_completions.__code__=Trainer._generate_and_score_completions.__code__.replace(co_filename=str(gfpo))
    monkeypatch.setattr(_gfpo,"_verify_methods",lambda *args:None)
    module=SimpleNamespace(__name__=_gfpo._TARGET,__file__=str(gfpo),GFPOTrainer=Trainer)
    return module, Trainer


def test_adaptation_is_scoped_and_preserves_the_inherited_method(monkeypatch,tmp_path):
    module,cls=fixture(monkeypatch,tmp_path); changes=[]
    def setter(obj,name,value,expected):
        assert getattr(obj,name) is expected
        changes.append((obj,name,vars(obj).get(name)));setattr(obj,name,value)
    assert _gfpo.patch(module,_replace=setter)
    instance=cls()
    assert len(instance._generate())==7
    assert instance._generate_and_score_completions()==("p","c",3,"lp",{"x":1})
    assert len(instance._generate())==7
    assert not _gfpo.patch(module,_replace=setter)
    assert len(changes)==2


def test_scope_is_reset_after_failure_and_tools_are_rejected(monkeypatch,tmp_path):
    module,cls=fixture(monkeypatch,tmp_path)
    _gfpo.patch(module,_replace=lambda obj,name,value,expected:setattr(obj,name,value))
    instance=cls()
    with pytest.raises(ValueError,match="original failure"):instance._generate_and_score_completions(fail=True)
    assert len(instance._generate())==7
    with pytest.raises(NotImplementedError,match="tool/environment"):
        instance._generate_and_score_completions(tool_mask=[[1]])
    assert len(instance._generate())==7


def test_unknown_generation_result_is_rejected_and_scope_restored():
    class Trainer:
        @_gfpo._adapt_generate
        def generate(self):return (1,2,3)
        @_gfpo._adapt_score
        def score(self):return self.generate()
    obj=Trainer()
    with pytest.raises(RuntimeError,match="unexpected"):obj.score()
    assert obj.generate()==(1,2,3)


def test_wrong_version_or_changed_source_does_not_patch(monkeypatch,tmp_path):
    module,cls=fixture(monkeypatch,tmp_path)
    before=cls._generate_and_score_completions
    monkeypatch.setattr(_gfpo.metadata,"version",lambda name:"0.30.0")
    with pytest.raises(RuntimeError,match="requires TRL"): _gfpo.patch(module,_replace=lambda obj,name,value,expected:setattr(obj,name,value))
    monkeypatch.setattr(_gfpo.metadata,"version",lambda name:"0.29.1")
    monkeypatch.setattr(_gfpo,"_GFPO_SHA","not-the-source-hash")
    with pytest.raises(RuntimeError,match="source does not match"): _gfpo.patch(module,_replace=lambda obj,name,value,expected:setattr(obj,name,value))
    assert cls._generate_and_score_completions is before
    assert "_generate" not in vars(cls)


def test_registration_targets_only_gfpo():
    import jittor_trl
    calls=[];jittor_trl.register(lambda name,callback:calls.append((name,callback)))
    assert calls==[(_gfpo._TARGET,_gfpo.patch)]
    assert _gfpo.patch._jittor_required_patch


def test_scoring_does_not_change_another_instance():
    class Trainer:
        @_gfpo._adapt_generate
        def generate(self):return ("p","c",None,"decoded",3,None,{})
        @_gfpo._adapt_score
        def score(self,other):return self.generate(),other.generate()
    first,second=Trainer(),Trainer()
    mine,other=first.score(second)
    assert len(mine)==5 and len(other)==7


def test_foreign_method_is_not_replaced(monkeypatch,tmp_path):
    real_verify=_gfpo._verify_methods
    module,cls=fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(_gfpo,"_verify_methods",real_verify)
    foreign=lambda self: None
    cls._generate=foreign
    with pytest.raises(RuntimeError,match="another owner: _generate$"):
        _gfpo.patch(module,_replace=lambda obj,name,value,expected:setattr(obj,name,value))
    assert cls._generate is foreign
    assert not getattr(cls._generate_and_score_completions,"_jittor_trl_gfpo_adapter",False)


def test_foreign_score_is_not_replaced(monkeypatch,tmp_path):
    real_verify=_gfpo._verify_methods
    module,cls=fixture(monkeypatch,tmp_path)
    monkeypatch.setattr(_gfpo,"_verify_methods",real_verify)
    foreign=lambda self: None
    cls._generate_and_score_completions=foreign
    with pytest.raises(RuntimeError,match="another owner: _generate_and_score_completions"):
        _gfpo.patch(module,_replace=lambda obj,name,value,expected:setattr(obj,name,value))
    assert cls._generate_and_score_completions is foreign
    assert "_generate" not in vars(cls)

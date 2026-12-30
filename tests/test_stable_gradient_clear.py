from types import SimpleNamespace as NS
import sys
import pytest
from jittor_trl_cuda.training import stable_gradient_clear


class Module:
    def __init__(self):
        self.items = [NS(grad=3, requires_grad=train, device=NS(type="cuda")) for train in (False,True,True)]
        self.original_calls = []
    def parameters(self):
        return iter(self.items)
    def zero_grad(self, set_to_none=True):
        self.original_calls.append(set_to_none)
        for p in self.items:
            if p.grad is not None:
                p.grad = None if set_to_none else 0


@pytest.fixture
def model(monkeypatch):
    jt = NS()
    monkeypatch.setitem(sys.modules,"jittor",jt)
    monkeypatch.setitem(sys.modules,"torch",NS(nn=NS(Module=Module)))
    monkeypatch.setitem(sys.modules,"jittor.compat.torch.publication",NS(namespace_owner=lambda torch:jt))
    return Module()


def test_roster(model):
    with stable_gradient_clear(model,fixed_topology=True) as stats:
        model.zero_grad()
        assert all(p.grad is None for p in model.items)
        model.items[0].requires_grad=True
        model.items[0].grad=7
        model.zero_grad(False)
        assert model.items[0].grad==0
        model.zero_grad()
        assert model.items[0].grad is None
    assert model.original_calls==[False] and stats==dict(hits=2,fallback=1)
    assert "zero_grad" not in vars(model)


def test_changed_version(model):
    version=[3]
    with stable_gradient_clear(model,topology_version=lambda:version[0]) as stats:
        model.zero_grad()
        version[0]+=1
        model.items[1]=Module().items[0]
        model.zero_grad()
        assert model.items[1].grad is None
        model.zero_grad()
    assert stats==dict(hits=1,fallback=2)


def test_unsupported_and_exit(model):
    with pytest.raises(ValueError):
        with stable_gradient_clear(model):
            pass
    with pytest.raises(RuntimeError,match="roster"):
        with stable_gradient_clear(model,fixed_topology=True):
            model.items.pop()
    assert "zero_grad" not in vars(model)
    with pytest.raises(LookupError):
        with stable_gradient_clear(model,fixed_topology=True):
            raise LookupError
    assert "zero_grad" not in vars(model)
    model.zero_grad=lambda:None
    with pytest.raises(ValueError):
        with stable_gradient_clear(model,fixed_topology=True):
            pass


def test_trainer_reuses_only_static_metadata(monkeypatch, model):
    import hashlib
    from jittor_trl_cuda.training import stable_trainer
    class Mix:
        def num_parameters(self, only_trainable=False, exclude_embeddings=False):
            return sum(1 for p in self.items if not only_trainable or p.requires_grad)
    class Trainer:
        def _get_grad_norm(self, model, grad_norm=None):
            return grad_norm
    for p in model.items:
        p.shape=(1,)
    monkeypatch.setattr(Module,"num_parameters",Mix.num_parameters,raising=False)
    t=Trainer()
    t.model=model
    t.accelerator=NS(num_processes=1,distributed_type=0,
                     clip_grad_norm_=lambda ps,n:sum(p.grad or 0 for p in ps))
    monkeypatch.setitem(sys.modules,"transformers",NS(trainer=NS(Trainer=Trainer,__file__=__file__)))
    monkeypatch.setitem(sys.modules,"transformers.modeling_utils",NS(ModuleUtilsMixin=Mix))
    monkeypatch.setitem(sys.modules,"accelerate.utils",NS(DistributedType=NS(NO=0)))
    monkeypatch.setattr(hashlib,"sha256",lambda _:NS(hexdigest=lambda:"b757bdd2f1bc7cb91ea3200111057e30c3731d0ed1ec64266f1f2f078d8fca92"))
    with stable_trainer(t,fixed_topology=True) as stats:
        assert t._get_grad_norm(model)==9
        assert t._get_grad_norm(model,17)==17
        model.zero_grad()
        assert t._get_grad_norm(model)==0
        assert model.num_parameters(exclude_embeddings=True)==3
        assert model.num_parameters(True,True)==2
        model.items[0].requires_grad=True
        assert model.num_parameters(True,True)==3
        assert stats["grad_norm"]==2 and stats["parameter_count"]==1
    assert "_get_grad_norm" not in vars(t) and "num_parameters" not in vars(model)
    with pytest.raises(RuntimeError, match="shapes"):
        with stable_trainer(t,fixed_topology=True):
            model.items[0].shape=(2,)
    t.accelerator.num_processes=2
    with pytest.raises(ValueError):
        with stable_trainer(t,fixed_topology=True):
            pass


def test_walk_live_and_invalidated(model, monkeypatch):
    from jittor_trl_cuda.training import stable_module_walk
    items = [model, Module()]
    monkeypatch.setattr(Module, "modules", lambda self: list(items), raising=False)
    version = [1]
    with stable_module_walk(model, topology_version=lambda: version[0]) as s:
        model.modules().pop()
        items[1].training = True
        assert model.modules()[1].training
        items.reverse()
        version[0] += 1
        assert model.modules() == items
        version[0] -= 1
        assert model.modules() == items
    assert s == dict(hits=2, fallback=2, count=2)
    assert 'modules' not in vars(model)


def test_walk_rejects_unsafe_owners(model, monkeypatch):
    from jittor_trl_cuda.training import stable_module_walk
    items = [model]
    monkeypatch.setattr(Module, "modules", lambda self: list(items), raising=False)
    with pytest.raises(ValueError), stable_module_walk(model):
        pass
    with pytest.raises(RuntimeError, match="topology"), stable_module_walk(model, fixed_topology=True):
        with pytest.raises(ValueError), stable_module_walk(model, fixed_topology=True):
            pass
        items.append(Module())
    assert 'modules' not in vars(model)
    with pytest.raises(TypeError), stable_module_walk(model, topology_version=lambda: True):
        pass


def test_static_trainability_is_explicit(model):
    with pytest.raises(ValueError,match="frozen gradients"):
        with stable_gradient_clear(model,fixed_topology=True,fixed_trainability=True):
            pass
    model.items[0].grad=None
    with stable_gradient_clear(model,fixed_topology=True,fixed_trainability=True) as stats:
        model.zero_grad()
        assert stats["trainable"]==2 and stats["frozen"]==1
        assert all(p.grad is None for p in model.items)
        model.items[1].grad=4
        model.zero_grad(False)
        assert model.items[1].grad==0
    assert "zero_grad" not in vars(model)


@pytest.mark.parametrize("name,value",[("requires_grad",True),("grad",7)])
def test_static_trainability_exit_guard(model,name,value):
    model.items[0].grad=None
    with pytest.raises(RuntimeError,match="contract"):
        with stable_gradient_clear(model,fixed_topology=True,fixed_trainability=True):
            setattr(model.items[0],name,value)
    assert "zero_grad" not in vars(model)


def test_fixed_children_preserves_custom_train_and_shared_visits(monkeypatch):
    from jittor_trl_cuda.training import _fixed_children
    events=[]
    class Tree:
        def __init__(self,*kids):
            self.kids=list(kids)
        def children(self):
            return list(self.kids)
        def dfs(self):
            pass
        def modules(self):
            return list(dict.fromkeys([self]+[m for c in self.children() for m in c.modules()]))
        def train(self,mode=True):
            self.training=mode
            for c in self.children():
                c.train(mode)
    class Leaf(Tree):
        def train(self,mode=True):
            events.append(mode)
            super().train(mode)
    class Custom(Tree):
        def children(self):
            return super().children()
    class Dynamic(Tree):
        def dfs(self):
            pass
    monkeypatch.setitem(sys.modules,"torch",NS(nn=NS(Module=Tree)))
    leaf=Leaf()
    root=Tree(Tree(leaf),Custom(leaf),Dynamic())
    with _fixed_children(root) as stats:
        assert stats["nodes"]==3
        root.children().clear()
        assert len(root.children())==3
        root.train(False)
        root.train(True)
        assert stats["reads"]==10
    assert events==[False,False,True,True]
    assert all("children" not in vars(m) for m in root.modules())
    with pytest.raises(RuntimeError,match="Direct children"):
        with _fixed_children(root):
            root.kids.reverse()
    assert "children" not in vars(root)
    with pytest.raises(LookupError):
        with _fixed_children(root):
            raise LookupError
    assert all("children" not in vars(m) for m in root.modules())


def test_shared_roster_cli_contract():
    from argparse import ArgumentParser
    from tools.nonfla_guard import add_roster_options, validate_roster_options
    p=ArgumentParser()
    add_roster_options(p)
    p.set_defaults(backend="jittor",nonfla=True,cuda_extension=True,public_clear=False)
    empty=p.parse_args([])
    validate_roster_options(p,empty)
    assert not empty.public_roster and not empty.public_fixed_children and not empty.public_static_roster
    for flag in ("--public-fixed-children","--public-static-roster"):
        with pytest.raises(SystemExit):
            validate_roster_options(p,p.parse_args([flag]))
        for key,bad in (("backend","native"),("nonfla",False),("cuda_extension",False),("public_clear",True)):
            opts=p.parse_args(["--public-roster",flag])
            validate_roster_options(p,opts)
            setattr(opts,key,bad)
            with pytest.raises(SystemExit):
                validate_roster_options(p,opts)


def test_stable_mode_flags_and_custom_calls():
    from jittor_trl_cuda.training import _stable_mode
    calls=[]
    class Node:
        def __init__(self,*kids):
            self.kids=kids
        def modules(self):return (self,*self.kids)
        def children(self):return self.kids
        def dfs(self):pass
        def _set_training_mode(self,flag):
            calls.append(flag)
            self.is_train=flag
        def train(self,mode=True):
            self._set_training_mode(mode)
            for child in self.children():child.train(mode)
            return self
    leaf=Node()
    root=Node(leaf,leaf)
    with _stable_mode(root, Node, Node.train) as stats:
        assert root.train() is root and calls==[True]*3
        root.train()
        assert len(calls)==3
        leaf.train(False)
        root.train()
        assert leaf.is_train and len(calls)==7
        root.train(False)
        root.train(False)
        assert not leaf.is_train and stats["unchanged"]==2 and stats["transitions"]==3
    assert "train" not in vars(root)
    class Custom(Node):
        def train(self,mode=True):
            calls.append("custom")
            return super().train(mode)
    other=Node(Custom())
    with _stable_mode(other,Node,Node.train) as stats:
        other.train()
        other.train()
        assert stats["unsupported"] and calls.count("custom")==2
    branch=Node(Node(),Node())
    outer=Custom(branch)
    with _stable_mode(outer,Node,Node.train) as stats:
        outer.train()
        outer.train()
        assert calls.count("custom")==4 and stats["unchanged"]==1
        assert stats["roots"]==1 and stats["nodes"]==3
        assert "train" not in vars(outer)
    assert "train" not in vars(branch)
    class Container(Custom):
        def dfs(self):pass
        def modules(self):return (self,branch,*branch.kids)
    container=Container(branch)
    with _stable_mode(container,Node,Node.train) as stats:
        container.train(False)
        container.train(False)
        assert stats["nodes"]==3 and stats["roots"]==1
        assert stats["transitions"]==stats["unchanged"]==1
        assert "train" not in vars(container) and calls.count("custom")==6
    assert "train" not in vars(branch)
    with pytest.raises(RuntimeError):
        with _stable_mode(root,Node,Node.train):
            root.train=lambda:None


def test_public_scope_ownership_and_rollback(monkeypatch):
    from contextlib import contextmanager
    from jittor_trl_cuda.training import optimizations
    model=object()
    events=[]
    @contextmanager
    def scope(kind,owner,**kw):
        assert owner is model
        events.append((kind,kw))
        if kind=="norms":
            raise RuntimeError("setup")
        try:
            yield dict(active=True)
        finally:
            events.append(("exit",kind))
    from functools import partial
    fake=NS(frozen_gates=partial(scope,"gates"),
            linear_projections=partial(scope,"linear"),
            frozen_norms=partial(scope,"norms"))
    monkeypatch.setitem(sys.modules,"jittor_transformers_cuda",fake)
    with optimizations(model) as empty:
        assert empty=={}
    with pytest.raises(RuntimeError,match="setup"):
        with optimizations(model,gates=True,expansions=True,readout=True,formulas=("scaled",)):
            pytest.fail("setup should have failed")
    assert events[:2]==[("gates",dict(packed=True)),
                        ("linear",dict(expansions=False,readout=True))]
    assert events[-2:]==[("exit","linear"),("exit","gates")]
    events.clear()
    with pytest.raises(RuntimeError,match="body"):
        with optimizations(model,expansions=True) as stats:
            assert stats["projections"]["active"]
            raise RuntimeError("body")
    assert events==[("linear",dict(expansions=True,readout=False)),("exit","linear")]


@pytest.mark.parametrize("options",[
    dict(formulas="power"),dict(formulas=("bad",)),dict(train_scale=True),
    dict(stable_mode=True),dict(fixed_children=True),dict(fixed_trainability=True),
    dict(clear=True),dict(trainer=NS(model=None),fixed_topology=True),
    dict(blocks=1),dict(trainer=True),dict(trainer=True,clear=True,fixed_topology=True)])
def test_public_scope_rejects_conflicts(options):
    from jittor_trl_cuda.training import optimizations
    model=object()
    if options.get("trainer") is True:
        options=dict(options,trainer=NS(model=model))
    with pytest.raises((TypeError,ValueError)):
        with optimizations(model,**options):
            pytest.fail("unexpected acceptance")


def test_nested_walks_keep_state_live(model, monkeypatch):
    from jittor_trl_cuda.training import stable_module_walks
    body, layer = Module(), Module()
    graph = {model: [model, body, layer], body: [body, layer]}
    monkeypatch.setattr(Module, "modules", lambda self: list(graph[self]), raising=False)
    version = [0]
    with stable_module_walks([model, body, body], topology_version=lambda: version[0]) as stats:
        assert len(stats) == 2
        assert model.modules() == graph[model]
        body.modules().clear()
        layer._forward_hooks = {0: object()}
        assert body.modules()[1]._forward_hooks == layer._forward_hooks
        replacement = Module()
        graph[body][-1] = graph[model][-1] = replacement
        version[0] += 1
        assert body.modules()[-1] is model.modules()[-1] is replacement
    assert [(s["hits"], s["fallback"]) for s in stats] == [(1, 1), (2, 1)]
    assert all("modules" not in vars(m) for m in graph)


def test_nested_walks_rollback(model, monkeypatch):
    from jittor_trl_cuda.training import stable_module_walks
    monkeypatch.setattr(Module, "modules", lambda self: [self], raising=False)
    body = Module()
    with pytest.raises(ValueError), stable_module_walks([], fixed_topology=True):
        pass
    with pytest.raises(ValueError), stable_module_walks([model, body, object()], fixed_topology=True):
        pass
    assert all("modules" not in vars(m) for m in (model, body))
    with pytest.raises(LookupError), stable_module_walks([model, body], fixed_topology=True):
        raise LookupError
    assert all("modules" not in vars(m) for m in (model, body))


def test_combined_gates_and_remaining_projections(monkeypatch):
    import sys
    from contextlib import contextmanager
    from types import SimpleNamespace
    from jittor_trl_cuda.training import optimizations
    model = object()
    calls = []
    @contextmanager
    def combined(owner, *, readout):
        assert owner is model
        calls.append(readout)
        yield {"installed":1}, {"wide":2}
    monkeypatch.setitem(sys.modules, "jittor_transformers_cuda", SimpleNamespace(packed_expansions=combined))
    with optimizations(model, gates=True, expansions=True, readout=True) as stats:
        assert stats == {"gates":{"installed":1},"projections":{"wide":2}}
    assert calls == [True]

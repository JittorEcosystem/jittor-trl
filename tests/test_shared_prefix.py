"""Host checks for the constrained online benchmark."""
import unittest
from types import SimpleNamespace as Obj
from tools.shared_prefix import shared_prefix, identity


class Tensor:
    _version = 0
    requires_grad = False
    ndim = 2
    device = "cuda"
    dtype = "int64"
    shape = (1, 3)

    def __init__(self, data):
        self.data = data

    def numel(self):
        return len(self.data)

    def detach(self):
        return self

    cpu = numpy = detach

    def stride(self):
        return self.shape[-1], 1

    def tobytes(self):
        return self.data


class Norm:
    def __init__(self, scale):
        self.weight = Tensor(b"x")
        self.scale = scale
        self.hook = None

    def register_forward_hook(self, fn):
        self.hook = fn
        return Obj(remove=lambda: setattr(self, "hook", None))

    def __call__(self, x):
        result = x.data*self.scale
        if self.hook:
            self.hook(self, (x,), result)
        return result


class Output(dict):
    __getattr__ = dict.__getitem__


class Core:
    def __init__(self, weight, scale):
        self.body = Obj(norm=Norm(scale), config=Obj(attention_dropout=0), modules=lambda: ())
        self.weight = weight
        self.calls = 0

    def parameters(self):
        return (self.weight, self.body.norm.weight)

    def buffers(self):
        return ()

    def forward(self, input_ids, **kwargs):
        self.calls += 1
        return Output(last_hidden_state=self.body.norm(input_ids))


class SharedPrefixTest(unittest.TestCase):
    def setUp(self):
        weight = Tensor(b"w")
        self.a, self.b = Core(weight, 2), Core(weight, 3)
        self.torch = Obj(Tensor=Tensor)
        self.steps, self.stats = [0], dict(hits=0, misses=0)

    def entries(self):
        return shared_prefix(self.a,self.b,"body",self.torch,self.steps,self.stats)

    def test_boundary(self):
        (_,_,policy), (_,_,reference) = self.entries()
        self.assertEqual(policy(Tensor(b"abc")).last_hidden_state,b"abcabc")
        self.assertEqual(reference(Tensor(b"abc")).last_hidden_state,b"abcabcabc")
        self.assertEqual(self.b.calls,0)
        reference(Tensor(b"def"))
        self.steps[0] += 1
        reference(Tensor(b"def"))
        reference(Tensor(b"def"),use_cache=True)
        reference(Tensor(b"def"),attention_mask=Tensor(b"100"))
        self.assertEqual(self.b.calls,4)
        self.assertIsNone(self.b.body.norm.hook)

    def test_guards(self):
        self.b.body.config.attention_dropout = 0.1
        with self.assertRaises(ValueError):
            self.entries()
        self.b.body.config.attention_dropout = 0
        self.b.weight = Tensor(b"w")
        with self.assertRaises(ValueError):
            self.entries()
        with self.assertRaises(ValueError):
            identity(Tensor(b"abc"),self.torch,2)

    def test_bounded_interleaved_calls(self):
        def entries(size):
            return shared_prefix(self.a,self.b,"body",self.torch,self.steps,self.stats,capacity=size)
        for bad in (True,0,9):
            with self.assertRaises(ValueError):
                entries(bad)
        (_,_,policy), (_,_,reference) = entries(2)
        policy(Tensor(b"aaa"))
        policy(Tensor(b"bbb"))
        self.assertEqual(reference(Tensor(b"aaa")).last_hidden_state,b"aaa"*3)
        policy(Tensor(b"ccc"))
        reference(Tensor(b"bbb"))
        self.assertEqual(self.b.calls,1)
        self.steps[0] += 1
        reference(Tensor(b"bbb"))
        self.assertEqual(self.b.calls,2)
        self.assertEqual(self.stats,dict(hits=1,misses=5))

    def test_live_state(self):
        (_,_,policy), (_,_,reference) = self.entries()
        ids = Tensor(b"abc")
        policy(ids)
        self.a.weight._version += 1
        reference(ids)
        self.assertEqual(self.b.calls, 1)
        policy(ids)
        self.assertEqual(self.a.calls, 1)
        self.a.weight.requires_grad = True
        policy(ids)
        self.assertEqual(self.a.calls, 2)
        self.a.weight.requires_grad = False
        reference(ids)
        self.a.weight = Tensor(b"replacement")
        policy(ids)
        self.assertEqual(self.a.calls, 3)
        self.b.body.config.attention_dropout = 0.2
        reference(ids)
        self.assertEqual(self.b.calls, 3)

    def test_unpaired_generation_skips_cache(self):
        active = [False]
        (_, _, policy), (_, _, reference) = shared_prefix(
            self.a, self.b, "body", self.torch, self.steps, self.stats,
            enabled=lambda: active[0])
        ids = Tensor(b"abc")
        policy(ids)
        reference(ids)
        self.assertEqual(self.stats, dict(hits=0, misses=0))
        active[0] = True
        policy(ids)
        reference(ids)
        self.assertEqual(self.stats, dict(hits=1, misses=1))
        self.assertEqual(self.b.calls, 1)

    def test_single_policy(self):
        self.a.body.norm.weight.requires_grad = True
        (_,_,run), = shared_prefix(self.a,self.a,"body",self.torch,self.steps,self.stats)
        self.assertEqual(run(Tensor(b"abc")).last_hidden_state,b"abc"*2)
        self.a.body.norm.scale=3
        self.assertEqual(run(Tensor(b"abc")).last_hidden_state,b"abc"*3)
        self.assertEqual(self.a.calls,1)
        self.assertEqual(self.stats,dict(hits=1,misses=1))


def test_one_walk_owners():
    from shared_prefix import _owner_check

    class Node:
        def __init__(self, *items):
            self.items = list(items)
            self.nodes = [self]

        def modules(self):
            return self.nodes

        def _var_attrs(self):
            return self.items

    param, buffer = object(), object()
    core = Node(("weight", param))
    child = Node(("alias", param), ("positions", buffer))
    core.nodes.append(child)
    valid = _owner_check(core, (param,), (buffer,))
    assert valid()
    child.items[1] = ("positions", object())
    assert not valid()
    child.items[1] = ("positions", buffer)
    assert valid()
    child.items[0] = ("other", param)
    assert not valid()
    child.items[0] = ("alias", param)
    core.nodes[1] = Node(*child.items)
    assert not valid()
    core.nodes[1] = child
    child.items.append(("extra", object()))
    assert not valid()
    child.items.pop()
    assert valid()
    core.items[0] = ("weight", object())
    assert not valid()


def test_extra_tensor_requires_public_inventory_match():
    from shared_prefix import _owner_check

    class Node:
        def modules(self):
            return [self]

        def _var_attrs(self):
            return list(self.items.items())

        def parameters(self):
            return self.weights

        def buffers(self):
            return self.state

    w, b, new = object(), object(), object()
    node = Node()
    node.items = dict(weight=w, pos=b)
    node.weights, node.state = (w,), (b,)
    stats = {}
    verify = _owner_check(node, (w,), (b,), stats)
    node.items["temporary"] = new
    assert verify()
    assert stats["unregistered_slots"] == [("Node", "temporary")]
    node.state = (b, new)
    assert not verify()
    node.state = (b,)
    node.weights = (w, new)
    assert not verify()
    node.weights = (w,)
    node.items["pos"] = object()
    assert not verify()

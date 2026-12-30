from types import SimpleNamespace
import pytest
from jittor_trl_cuda._state import _plain_type, unsafe_hooks, unchanged


class Plain:
    def modules(self):
        return (self,)

    def parameters(self):
        return ()

    def buffers(self):
        return ()


def validate(m):
    return unchanged(m, (m,), (), ())


@pytest.mark.parametrize("field", [
    "_full_backward_hooks", "_backward_hooks", "_backward_pre_hooks", "_input_backward_hooks",
    "_output_backward_hooks", "_forward_pre_hooks", "_forward_hooks",
])
def test_live_hooks(field):
    class M(Plain):
        pass
    m = M()
    check = validate(m)
    assert _plain_type(M) and check()
    observer = object()
    setattr(m, field, {1: observer})
    assert unsafe_hooks([m], ()) and not check()
    assert unsafe_hooks([m], (observer,)) == (not field.startswith("_forward"))
    getattr(m, field).clear()
    assert check() and not unsafe_hooks([m], ())
    delattr(m, field)
    setattr(M, field, {2: observer})
    assert unsafe_hooks([m], ()) and not check()
    delattr(M, field)
    assert check()


def test_synthetic_and_descriptor_fields():
    class Dynamic(Plain):
        def __getattr__(self, name):
            if name == "_forward_hooks":
                return {1: object()}
            raise AttributeError(name)

    class Descriptor(Plain):
        @property
        def _backward_hooks(self):
            return {1: object()}

    class Custom(Plain):
        def __getattribute__(self, name):
            if name == "_forward_pre_hooks":
                return {1: object()}
            return super().__getattribute__(name)

    for cls in (Dynamic, Descriptor, Custom):
        m = cls()
        assert not _plain_type(cls) and unsafe_hooks([m], ()) and not validate(m)()


def test_live_dropout():
    m = Plain()
    check = validate(m)
    assert check()
    m.p = 0.25
    assert not check()
    m.p = 0
    m.config = SimpleNamespace(attention_dropout=0.1)
    assert not check()
    m.config.attention_dropout = 0
    assert check()


@pytest.mark.parametrize("name", [
    "_global_forward_hooks", "_global_forward_pre_hooks",
    "_global_backward_hooks", "_global_backward_pre_hooks",
])
def test_global_hooks_are_checked_on_every_lookup(monkeypatch, name):
    import sys
    table = {}
    registry = SimpleNamespace(**{name: table})
    monkeypatch.setitem(sys.modules, "torch.nn.modules.module", registry)
    module = Plain()
    check = validate(module)
    assert check() and not unsafe_hooks((module,), ())
    table[1] = object()
    assert not check() and unsafe_hooks((module,), ())
    table.clear()
    assert check() and not unsafe_hooks((module,), ())

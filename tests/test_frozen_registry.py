from types import SimpleNamespace as NS
import pytest
from jittor_trl_cuda._state import unchanged


@pytest.mark.parametrize("change",["unfreeze","replace","buffer","new","hook","remove","role","name","dropout","input_hook"])
def test_single_pass(change):
    t,b=NS(requires_grad=False),NS(requires_grad=False)
    entries=[("w",t,"parameter"),("b",b,"non_persistent_buffer")]
    m=NS(_var_roles=lambda:entries)
    core=NS(modules=lambda:(m,))
    check=unchanged(core,(m,),(t,),(b,))
    assert check.single_pass and check()
    if change=="unfreeze":t.requires_grad=True
    if change=="replace":entries[0]=("w",NS(requires_grad=False),"parameter")
    if change=="buffer":entries[1]=("b",NS(requires_grad=False),"non_persistent_buffer")
    if change=="new":entries.append(("alias",t,"parameter"))
    if change=="hook":m._forward_hooks={1:True}
    if change=="input_hook":m._input_backward_hooks={1:True}
    if change=="remove":entries.pop()
    if change=="role":entries[1]=("b",b,"buffer")
    if change=="name":entries[0]=("foo",t,"parameter")
    if change=="dropout":m.p=.1
    assert not check()


def test_public_view_fallback():
    t=NS(requires_grad=False)
    m=NS(_var_roles=lambda:(),parameters=lambda:[t],buffers=lambda:[])
    m.modules=lambda:[m]
    check=unchanged(m,(m,),(t,),())
    assert not check.single_pass and check()
    m.parameters=lambda:[]
    assert not check()


@pytest.mark.parametrize("change", ["remove_alias", "move", "swap", "add", "role", "replace"])
def test_streaming_registry_rejects_changes_with_identical_public_views(change):
    class Frozen:
        requires_grad = False

        def __eq__(self, other):
            raise AssertionError("Registration checks must not compare values")

    t = Frozen()
    first = [("w", t, "parameter"), ("a", t, "parameter")]
    second = [("b", t, "plain")]
    modules = (NS(_var_roles=lambda: first), NS(_var_roles=lambda: second))
    core = NS(modules=lambda: modules)
    check = unchanged(core, modules, (t,), ())
    assert check.single_pass and check()
    if change == "remove_alias":
        first.pop()
    elif change == "move":
        second.insert(0, first.pop())
    elif change == "swap":
        first.reverse()
    elif change == "add":
        second.append(("extra", t, "plain"))
    elif change == "role":
        first[1] = ("a", t, "plain")
    elif change == "replace":
        second[0] = ("b", Frozen(), "plain")
    assert not check()

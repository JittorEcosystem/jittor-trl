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

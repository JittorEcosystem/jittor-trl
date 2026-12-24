import sys
from types import SimpleNamespace
import pytest
from test_public_prefix import Model, Tensor
from jittor_trl_cuda.prefix import shared_prefix


class WithPositions(Model):
    def forward(self, input_ids, **kw):
        result = super().forward(input_ids, **kw)
        if getattr(self, "mutate", False):
            self.offsets._version += 1
        result["offsets"] = self.offsets
        return result


@pytest.fixture
def models(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(Tensor=Tensor, int32="int32", int64="int64"))
    w = Tensor(b"w")
    a, b = WithPositions(w, 2), WithPositions(w, 3)
    a.offsets, b.offsets = Tensor(b"a"), Tensor(b"a")
    return a, b


def scope(a, b, **kw):
    return shared_prefix(a, b, a.body.norm, b.body.norm, step=lambda: 0,
                         state_token=lambda m: 1, **kw)


@pytest.mark.parametrize("axes", [2, 3, 4, 7])
def test_multi_axis_owner_identity(models, axes):
    a, b = models
    x = Tensor(b"abc")
    p = Tensor(b"xyz"*axes)
    p.ndim, p.shape = 3, (axes, 1, 3)
    with scope(a, b, position_axes=axes, shared_metadata=("offsets",), verify_pair=True) as stats:
        for owner in (a, b, a, b):
            result = owner.forward(x, position_ids=p)
            assert result.offsets is owner.offsets
            assert result.last_hidden_state == x.data * owner.body.norm.scale
        assert stats["hits"] == 2 and stats["pair_checks"] == 1
        p.data = b"Z"+p.data[1:]
        a.forward(x, position_ids=p)
        assert a.calls == 2
        a.forward(x, position_ids=p, attention_mask=p)
        assert stats["bypass"] == 1


@pytest.mark.parametrize("case", ["dtype", "shape", "grad", "disabled", "count", "other"])
def test_oversize_is_local_to_positions(models, case):
    a,b = models
    x,p = Tensor(b"abc"),Tensor(b"xyz"*3)
    p.ndim,p.shape = 3,(3,1,3)
    if case=="dtype":p.dtype="float32"
    if case=="grad":p.requires_grad=True
    if case=="shape":p.shape=(3,3,1)
    axes = None if case=="disabled" else 4 if case=="count" else 3
    with scope(a,b,position_axes=axes) as stats:
        a.forward(x, **{"mask" if case=="other" else "position_ids": p})
        assert stats["bypass"] == 1


@pytest.mark.parametrize("case", ["value","replace","gradient","version","hook","write","weight"])
def test_metadata_invalidation(models, case):
    a,b = models
    x = Tensor(b"abc")
    with scope(a,b,verify_pair=True,shared_metadata=("offsets",)) as stats:
        if case=="write":b.mutate=True
        a.forward(x)
        b.forward(x)
        if case=="value":b.offsets.data=b"b"
        if case=="replace":b.offsets=Tensor(b"a")
        if case=="gradient":b.offsets.requires_grad=True
        if case=="version":b.offsets._version+=1
        if case=="weight":a.weight._version+=1
        if case=="hook":a._forward_hooks={0:object()}
        assert a.forward(x).offsets is a.offsets
        assert a.calls==2 and not stats["hits"]
        if case=="write":assert stats["pair_rejected"]==1


@pytest.mark.parametrize("options", [
    dict(position_axes=False),dict(position_axes=-1),dict(position_axes=1.5),
    dict(shared_metadata=("offsets",)),dict(shared_metadata=("last_hidden_state",),verify_pair=True),
    dict(shared_metadata=("x","x"),verify_pair=True),dict(shared_metadata=["x"],verify_pair=True),
    dict(shared_metadata=("_private",),verify_pair=True)])
def test_invalid_options(models,options):
    with pytest.raises(ValueError):
        with scope(*models,**options):
            pass


@pytest.mark.parametrize("change", ["declared", "other", "nested", "buffer",
                                    "non_persistent_buffer", "parameter", "alias", "weight"])
def test_late_metadata_in_single_pass_registry(models, change):
    a, b = models
    x = Tensor(b"abc")

    def roles(module):
        yield "weight", module.weight, "parameter"
        for name in ("offsets", "other"):
            value = getattr(module, name, None)
            if value is not None:
                yield name, value, getattr(module, "role", "plain")
        if hasattr(module, "alias"):
            yield "offsets", module.alias, "plain"

    for owner in (a, b):
        owner.offsets = None
        owner._var_roles = lambda m=owner: roles(m)
        owner.body.norm._var_roles = lambda m=owner.body.norm: roles(m)

    with scope(a, b, verify_pair=True, shared_metadata=("offsets",)) as stats:
        a.offsets, b.offsets = Tensor(b"a"), Tensor(b"a")
        a.forward(x)
        b.forward(x)
        if change == "other":
            a.other = Tensor(b"a")
        elif change == "nested":
            a.body.norm.offsets = Tensor(b"a")
        elif change == "alias":
            a.alias = Tensor(b"a")
        elif change == "weight":
            a.weight = Tensor(b"w")
        elif change != "declared":
            a.role = change
        assert a.forward(x).offsets is a.offsets
        assert stats["hits"] == int(change == "declared")
        assert stats["bypass"] == int(change != "declared")

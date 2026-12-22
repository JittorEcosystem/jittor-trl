from pathlib import Path
import sys
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from frozen_attention import eligible


def inputs():
    dev = NS(type="cuda")
    def t(shape):
        return NS(device=dev, dtype="float", requires_grad=False, shape=shape)
    return [t((3, 6, 13, 80)), t((3, 2, 13, 80)), t((3, 2, 13, 80)),
            3, 0.125, t((3, 1, 13, 13)), NS(float32="float")]


@pytest.mark.parametrize("arg,attr,val", [
    (0, "requires_grad", True), (1, "dtype", "half"), (2, "device", NS(type="cpu")),
    (1, "shape", (3, 1, 13, 80)), (0, "shape", (3, 6, 13, 81)),
    (5, "shape", (3, 2, 13, 13)), (5, "requires_grad", True), (5, "dtype", "bool")])
def test_attention_scope(arg, attr, val):
    args = inputs()
    assert eligible(*args)
    setattr(args[arg], attr, val)
    assert not eligible(*args)


@pytest.mark.parametrize("groups,scale", [(0, 1.), (4, 1.), (3, None), (3, float("nan"))])
def test_attention_scaling(groups, scale):
    args = inputs()
    args[3:5] = [groups, scale]
    assert not eligible(*args)

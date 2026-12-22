import sys
from pathlib import Path
from types import SimpleNamespace as NS
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from decode_norm import _eligible


@pytest.mark.parametrize("mode", ["ok","cpu","replacement","train","param","input","width","batch","size","dtype"])
def test_decode_route(mode):
    torch = NS(float32="float")
    dev = NS(type="cpu" if mode=="cpu" else "cuda")
    w = NS(dtype="float",device=dev,requires_grad=mode=="param")
    module = NS(training=mode=="train",weight=w if mode!="replacement" else object())
    x = NS(dtype="half" if mode=="dtype" else "float",device=dev,requires_grad=mode=="input",
           ndim=3,shape=(1 if mode=="batch" else 2,1,256 if mode=="width" else 2048),
           numel=lambda: (66 if mode=="size" else 2)*2048)
    assert _eligible(x,w,module,2048,torch)==(mode in ("ok", "batch"))

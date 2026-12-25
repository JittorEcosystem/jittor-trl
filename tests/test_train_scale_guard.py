import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nonfla_guard import validate_scale_options, verify_scale_backward


@pytest.mark.parametrize("key,value", [
    ("public_scaled", False), ("nonfla", False),
    ("cuda_extension", False), ("backend", "native"),
])
def test_scale_requires_isolated_candidate(key, value):
    args = SimpleNamespace(public_scaled=True, nonfla=True, public_train_scale=True,
                           cuda_extension=True, backend="jittor")
    parser = argparse.ArgumentParser()
    validate_scale_options(parser, args)
    setattr(args, key, value)
    with pytest.raises(SystemExit):
        validate_scale_options(parser, args)
    args.public_train_scale = False
    validate_scale_options(parser, args)


@pytest.mark.parametrize("missing", ["scale_gradient", "scale_dot", "scale_sum"])
def test_scale_requires_actual_backward(missing):
    counters = dict(scale_gradient=15, scale_dot=15, scale_sum=0)
    verify_scale_backward(dict(norms=counters))
    counters[missing] = int(missing == "scale_sum")
    with pytest.raises(RuntimeError):
        verify_scale_backward(dict(norms=counters))
    del counters[missing]
    with pytest.raises(RuntimeError):
        verify_scale_backward(dict(norms=counters))

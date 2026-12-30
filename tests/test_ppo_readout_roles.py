"""Validate independent policy and frozen-reference projection ownership."""
import argparse
from types import SimpleNamespace

import pytest

from tools.benchmark_ppo import _readout_roles


def roles(**changes):
    args = dict(backend="jittor", cuda_extension=True, nonfla=True,
                public_readout=False, public_reference_readout=False,
                public_response_backward=False)
    args.update(changes)
    return _readout_roles(argparse.ArgumentParser(), SimpleNamespace(**args))


def test_readout_roles():
    assert roles() == (False, False)
    assert roles(public_readout=True) == (True, True)
    assert roles(public_reference_readout=True) == (False, True)
    assert roles(public_reference_readout=True, public_response_backward=True) == (False, True)


@pytest.mark.parametrize("change", [
    dict(backend="native"), dict(nonfla=False), dict(cuda_extension=False),
    dict(public_readout=True),
])
def test_reference_only_rejects_invalid_combinations(change):
    with pytest.raises(SystemExit):
        roles(public_reference_readout=True, **change)


def test_policy_head_must_remain_unmodified_for_response_backward():
    with pytest.raises(SystemExit):
        roles(public_readout=True, public_response_backward=True)

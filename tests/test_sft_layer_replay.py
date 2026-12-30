import argparse
from types import SimpleNamespace

import pytest

from tools.benchmark_preferences import _validate_replay


def validate(**changes):
    options = dict(public_replay_min_ms=5.0, task="sft", backend="jittor", nonfla=True,
                   cuda_extension=True, public_blocks=False, public_training_groups=0)
    _validate_replay(argparse.ArgumentParser(), SimpleNamespace(**{**options, **changes}))


def test_optional_replay():
    validate()
    validate(public_replay_min_ms=None, backend="native", cuda_extension=False)


@pytest.mark.parametrize("changes", [
    {"public_replay_min_ms": value} for value in (0, -1, float("nan"), float("inf"))
] + [
    {"task": "dpo"}, {"backend": "native"}, {"nonfla": False}, {"cuda_extension": False},
    {"public_blocks": True}, {"public_training_groups": 5},
])
def test_reject_unsafe_scope(changes):
    with pytest.raises(SystemExit) as error:
        validate(**changes)
    assert error.value.code == 2

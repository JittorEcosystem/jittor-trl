from pathlib import Path
import sys
from hashlib import sha256
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import online_pair


def training_step(cr_logprobs_sum, batch_size):
    return torch.split(cr_logprobs_sum, batch_size)


def test_fail_closed_on_different_source():
    with pytest.raises(RuntimeError, match="Unexpected Online DPO source"):
        online_pair._slices(training_step)


def test_policy_pair_order(monkeypatch):
    monkeypatch.setattr(online_pair, "_SOURCE", sha256(Path(__file__).read_bytes()).hexdigest())
    fn = online_pair._slices(training_step)
    for n in (1, 2, 7):
        chosen, rejected = fn(list(range(n * 2)), n)
        assert chosen == list(range(n))
        assert rejected == list(range(n, n * 2))

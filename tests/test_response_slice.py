import pytest


def test_ppo_slice_isolated_and_single_use():
    from jittor_trl_cuda.ppo_rows import _IndependentSlice

    class Scores:
        ndim = 3
        shape = (3, 9, 17)

        def __getitem__(self, key):
            assert key == (slice(None), slice(5, -1))
            return self

        def clone(self):
            return "copy"

    counts = {"slices": 0}
    obj = _IndependentSlice(Scores(), counts)
    for key in ((slice(None), slice(None)), (0, slice(5, -1)),
                (slice(None), slice(8, -1)), (slice(None), slice(1, -1, 2))):
        with pytest.raises(RuntimeError):
            obj[key]
    assert obj[:, 5:-1] == "copy"
    with pytest.raises(RuntimeError):
        obj[:, 5:-1]
    assert counts == {"slices": 1}

def test_ppo_reporting_is_local():
    from jittor_trl_cuda.ppo_rows import _entropy_loop

    class Loop:
        def train(self):
            logits = self.sample
            prob_dist = torch.nn.functional.softmax(logits, dim=-1)
            entropy = torch.logsumexp(logits, dim=-1) - torch.sum(prob_dist * logits, dim=-1)
            self.report = entropy
            del prob_dist, entropy
            return logits

    obj = Loop()
    obj.sample = object()
    original = Loop.train
    fn = _entropy_loop(obj.train, lambda x: (x, 7))
    assert fn(obj) is obj.sample
    assert obj.report == (obj.sample, 7)
    assert Loop.train is original
    assert "_report_entropy" not in original.__globals__


def test_reject_different_entropy_calculation():
    from jittor_trl_cuda.ppo_rows import _entropy_loop

    class Other:
        def train(self):
            return 1

    with pytest.raises(ValueError):
        _entropy_loop(Other().train, lambda x: 2)

from types import SimpleNamespace
import pytest

from jittor_trl_cuda.online_memory import _ppo_policy_scores
from jittor_trl_cuda.training import _override


class Policy:
    def __init__(self):
        self.config = SimpleNamespace(use_cache=False)

    def forward(self, input_ids, *, use_cache=None, **kwargs):
        return input_ids, use_cache, kwargs


@pytest.mark.parametrize("case", ["score", "no_grad", "past", "requested", "positional", "missing", "vision", "configured"])
def test_policy_score_cache(case):
    policy = Policy()
    torch = SimpleNamespace(is_grad_enabled=lambda: case != "no_grad")
    counts = dict(disabled=0, unchanged=0)
    args = ()
    kw = dict(input_ids=1, attention_mask=2, position_ids=3, return_dict=True, output_hidden_states=True)
    if case == "past":
        kw["past_key_values"] = object()
    if case == "requested":
        kw["use_cache"] = True
    if case == "positional":
        args = (kw.pop("input_ids"),)
    if case == "missing":
        kw.pop("position_ids")
    if case == "vision":
        kw["pixel_values"] = object()
    if case == "configured":
        policy.config.use_cache = True
    expected = policy.forward(*args, **kw)
    with _override(policy, "forward", _ppo_policy_scores(policy, torch, counts)):
        got = policy.forward(*args, **kw)
    assert "forward" not in vars(policy)
    assert got == ((1, False, expected[2]) if case == "score" else expected)
    assert counts == dict(disabled=int(case == "score"), unchanged=int(case != "score"))


def test_policy_without_cache_parameter():
    with pytest.raises(ValueError):
        _ppo_policy_scores(SimpleNamespace(forward=lambda **kw: None), None, {})

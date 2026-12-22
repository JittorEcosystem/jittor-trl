from types import SimpleNamespace as NS

import pytest
from jittor_trl_cuda._grpo import unused, wrappers


def trainer():
    return NS(args=NS(steps_per_generation=1, gradient_accumulation_steps=1,
                      gradient_checkpointing=False), model=object(), use_vllm=False,
              beta=0., num_iterations=1, accelerator=NS(num_processes=1))


@pytest.mark.parametrize("change", ["vllm", "reference", "accumulation", "distributed", "checkpoint"])
def test_no_forward_only(change):
    t = trainer()
    assert unused(t)
    if change == "vllm":
        t.use_vllm = True
    elif change == "reference":
        t.beta = 0.1
    elif change == "accumulation":
        t.num_iterations = 2
    elif change == "distributed":
        t.accelerator.num_processes = 2
    else:
        t.args.gradient_checkpointing = True
    assert not unused(t)


def test_nested_scopes_and_exception():
    t = trainer()
    other = trainer()
    def original(model, kw=None):
        return "original"
    def score(self, nested):
        assert scoped(self.model) != "original"
        if nested:
            assert scoped(other.model) == "original"
            run(other, False)
            assert scoped(self.model) != "original"
            self.beta = 1.
            assert scoped(self.model) == "original"
            raise ValueError()
    run, scoped = wrappers(NS, score, original)
    with pytest.raises(ValueError):
        run(t, True)
    assert scoped(other.model) == scoped(t.model) == "original"

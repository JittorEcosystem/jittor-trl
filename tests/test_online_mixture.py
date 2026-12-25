from types import SimpleNamespace

import pytest

from jittor_trl_cuda.online_memory import _last_row_mixture, _last_row_generation


def counters():
    return dict(mixture_last=0, mixture_full=0, mixture_rows_saved=0)


def test_sampler_scope_and_full_input_hooks():
    torch = pytest.importorskip("torch")
    calls = []
    class Wrapper:
        mixture_coef = 0.25

        def model(self):
            calls.append("policy")
            return SimpleNamespace(logits=torch.arange(24).float().reshape(2, 3, 4))

        def ref_model(self):
            calls.append("reference")
            return SimpleNamespace(logits=torch.ones(2, 3, 4))

        def forward(self):
            return "normal"

        def _sample(self):
            return self.forward().logits

    counts = counters()
    m = _last_row_mixture(Wrapper, counts)()
    assert m.forward() == "normal"
    result = m._sample()
    assert calls == ["policy", "reference"]
    expected = torch.nn.functional.log_softmax(
        0.25 * m.ref_model().logits + 0.75 * m.model().logits, dim=-1)
    torch.testing.assert_close(result, expected[:, -1:, :])
    assert counts == dict(mixture_last=1, mixture_full=0, mixture_rows_saved=4)
    assert m.forward() == "normal" and "forward" not in vars(m)


def test_sampler_restored_after_failure():
    pytest.importorskip("torch")
    class Broken:
        def forward(self):
            return "normal"

        def _sample(self):
            raise RuntimeError("sampling failed")

    m = _last_row_mixture(Broken, counters())()
    with pytest.raises(RuntimeError, match="sampling failed"):
        m._sample()
    assert m.forward() == "normal" and "forward" not in vars(m)


def test_original_trainer_and_module_are_unchanged():
    pytest.importorskip("trl")
    from trl.experimental.nash_md import nash_md_trainer as module
    wrapper = module.GeometricMixtureWrapper
    method = module.NashMDTrainer._generate_completions
    owner = object()
    bound = method.__get__(owner)
    counts = {}
    from transformers import __version__ as transformers_version
    if transformers_version == "5.9.0":
        private = _last_row_generation(bound, module, counts)
        assert private.__self__ is owner and counts == counters()
        assert private.__func__.__globals__["GeometricMixtureWrapper"] is not wrapper
    else:
        with pytest.raises(ValueError, match=r"Transformers 5\.9\.0 sampler"):
            _last_row_generation(bound, module, counts)
        assert counts == {}
    assert module.NashMDTrainer._generate_completions is method
    assert method.__globals__["GeometricMixtureWrapper"] is wrapper
    assert module.GeometricMixtureWrapper is wrapper

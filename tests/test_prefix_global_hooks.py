"""Real CPU tensors, including framework-wide hook registration after a hit."""
import pytest
import torch

from jittor_trl_cuda.prefix import frozen_features


class Output(dict):
    def __init__(self, last_hidden_state):
        super().__init__(last_hidden_state=last_hidden_state)
        self.last_hidden_state = last_hidden_state


class Body(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(7, 4)
        self.embedding.weight.requires_grad_(False)
        self.norm = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.embedding.weight.copy_(torch.arange(28).reshape(7, 4).float())
            self.norm.weight.copy_(torch.eye(4))

    def forward(self, input_ids):
        return Output(self.norm(self.embedding(input_ids)))


@pytest.mark.parametrize("before", [False, True])
def test_global_hook_added_after_cache_hit(before):
    model = Body()
    ids = torch.tensor([[0, 1, 2]])
    calls = []

    def pre(child, args):
        if child is model.embedding:
            calls.append(1)
            return (args[0] + 1,)

    def post(child, args, output):
        if child is model.embedding:
            calls.append(1)
            return output + 4

    hooks = torch.nn.modules.module
    with frozen_features(model, model.norm, deterministic=True, state_token=lambda _: 0) as stats:
        initial = model(ids).last_hidden_state.detach()
        assert torch.equal(initial, model(ids).last_hidden_state)
        assert stats["hits"] == 1
        handle = (hooks.register_module_forward_pre_hook(pre) if before
                  else hooks.register_module_forward_hook(post))
        try:
            changed = model(ids).last_hidden_state
            assert calls == [1]
            assert torch.equal(changed, initial + 4)
            changed.sum().backward()
            assert torch.equal(model.norm.weight.grad, (initial + 4).sum((0, 1)).repeat(4, 1))
        finally:
            handle.remove()
        assert torch.equal(model(ids).last_hidden_state, initial)
        assert stats["hits"] == 1
        assert stats["bypass"] == 1
    assert "forward" not in vars(model)

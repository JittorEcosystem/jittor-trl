"""Single-GPU smoke test under the Jittor torch shim. No checkpoint required."""
from pathlib import Path
import sys

import numpy as np


def main():
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dpo_scores import _operation as dpo
    from preference_scores import _operation as causal
    from sft_entropy import _operation as entropy

    assert namespace_owner(torch) is jt and torch.cuda.device_count() == 1
    rng = np.random.default_rng(103)

    def check(name, actual, reference):
        assert actual.device.type == 'cuda'
        values = actual.detach().cpu().numpy()
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values, reference, atol=1e-5, rtol=1e-4,
                                   equal_nan=False, err_msg=name)

    def unexpected(*args):
        raise AssertionError("Unexpected entropy fallback")

    with jt.runtime.scope(use_cuda=1, backend_fallback='error'):
        initial = jt.core.backend_fallback_count()
        score = dpo(torch, jt)
        sequence = causal(torch, jt)
        row_entropy = entropy(torch, jt, unexpected)
        for width, gap in [(513, None), (8193, 0), (151936, 17), (248320, 18)]:
            data = rng.standard_normal((2, 4, width), dtype=np.float32)
            if gap is not None:
                data.fill(-gap)
                data[:, :, 0] = 0.
            logits = torch.tensor(data, device='cuda', requires_grad=True)
            idx = np.array([[0, 1, 2, width-1], [0, 0, 0, 0]], dtype=np.int64)
            x = data.astype(np.float64)
            x -= x.max(axis=-1, keepdims=True)
            logp = x - np.log(np.exp(x).sum(axis=-1, keepdims=True))
            probs = np.exp(logp)
            with torch.no_grad():
                check('entropy', row_entropy(logits), -(probs * logp).sum(-1))
            for shifted in (False, True):
                labels = idx.copy()
                if shifted:
                    labels[0, 2] = -100
                ids = torch.tensor(labels, device='cuda')
                result = (sequence if shifted else score)(logits, ids)
                expected = np.zeros(idx.shape)
                derivative = np.zeros_like(logp)
                for b, row in enumerate(labels):
                    for i, token in enumerate(row[int(shifted):]):
                        if token != -100:
                            expected[b, i] = logp[b, i, token]
                            derivative[b, i] = -probs[b, i]
                            derivative[b, i, token] += 1.
                if shifted:
                    expected = expected.sum(-1)
                check('log probabilities', result, expected)
                grad = torch.autograd.grad(result, logits, torch.ones_like(result))[0]
                check('input gradient', grad, derivative)
            print('passed', width, gap, flush=True)
        assert jt.core.backend_fallback_count() == initial


if __name__ == '__main__':
    main()

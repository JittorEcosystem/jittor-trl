"""Execution contracts for explicit frozen layer replay under Jittor torch."""
import unittest
import os

from jittor_trl_cuda import count_calls
from jittor_trl_cuda.training import frozen_replay


class FrozenReplayTest(unittest.TestCase):
    def setUp(self):
        if os.environ.get("JITTOR_TORCH_SHIM") != "1":
            self.skipTest("Only run inside a dedicated Jittor torch process")
        try:
            import torch
            import jittor as jt
            from jittor.compat.torch.publication import namespace_owner
        except ImportError:
            self.skipTest("Requires Jittor torch")
        if namespace_owner(torch) is not jt:
            self.skipTest("Requires Jittor torch")
        self.torch = torch
        self.layer = torch.nn.Linear(3, 3, bias=False).eval().requires_grad_(False)

    def scope(self, *layers, **kwargs):
        return frozen_replay(layers or (self.layer,), deterministic=True, state_token=lambda _: 0, **kwargs)

    def test_version_and_gradients(self):
        torch = self.torch
        samples = [torch.ones(2, 3) * i for i in range(5)]
        expected = [self.layer(x).detach().cpu().numpy().copy() for x in samples]
        import numpy as np
        with count_calls() as calls, self.scope(capacity=1) as stats:
            for x, y in zip(samples, expected):
                np.testing.assert_allclose(self.layer(x).detach().cpu().numpy(), y, atol=1e-5, rtol=1e-4)
            self.assertGreater(stats["replayed"], 0)
            self.assertEqual(calls["frozen_layer_replay"], stats["replayed"])
            self.layer(torch.ones(3,3))
            self.assertEqual(stats["full"], 1)
            x = torch.ones(2,3, requires_grad=True)
            self.layer(x).sum().backward()
            self.assertIsNotNone(x.grad)
            self.assertEqual(stats["fallback"], 1)
            self.assertEqual(stats["rejected"], {"input_gradient": 1})
            with torch.no_grad():
                self.layer.weight.add_(0.2)
            got = self.layer(samples[-1]).detach().cpu().numpy().copy()
            self.assertEqual(stats["invalidated"], 1)
            self.assertEqual(sum(stats["rejected"].values()), stats["fallback"])
        self.assertNotIn("forward", vars(self.layer))
        np.testing.assert_array_equal(got, self.layer(samples[-1]).detach().cpu().numpy())

    def test_live_output_recorders(self):
        from transformers.utils.output_capturing import install_output_capuring_hook, _active_collector
        import numpy as np
        layer = self.torch.nn.Sequential(self.layer).eval()
        samples = [self.torch.ones(2,3)*i for i in range(8)]
        expected = [layer(x).detach().cpu().numpy().copy() for x in samples]
        with self.scope(layer) as stats:
            layer(samples[0])
            install_output_capuring_hook(layer, "hidden_states", 0, False)
            install_output_capuring_hook(self.layer, "attentions", 0, False)
            for i in range(1,7):
                data = {"hidden_states": []}
                token = _active_collector.set(data)
                try:
                    layer(samples[i])
                    self.assertEqual(len(data["hidden_states"]), 1)
                    np.testing.assert_allclose(data["hidden_states"][0].detach().cpu().numpy(),
                                               expected[i], atol=1e-5, rtol=1e-4)
                finally:
                    _active_collector.reset(token)
            self.assertGreater(stats["replayed"], 0)
            self.assertEqual(stats["fallback"], 0)
            data = {"attentions": []}
            token = _active_collector.set(data)
            try:
                layer(samples[-1])
                self.assertEqual(len(data["attentions"]), 1)
                self.assertEqual(stats["fallback"], 1)
            finally:
                _active_collector.reset(token)
            seen = []
            hook = layer.register_forward_hook(lambda m,a,y: seen.append(1))
            try:
                layer(samples[0])
                self.assertEqual(seen, [1])
                self.assertEqual(stats["fallback"], 2)
            finally:
                hook.remove()

    def test_single_stall_does_not_enable_replay(self):
        import sys
        from unittest.mock import patch
        from types import SimpleNamespace
        for timestamps in ((0.,1.,2.,2.001),(0.,0.001,2.,3.)):
            clock = SimpleNamespace(perf_counter=iter(timestamps).__next__)
            with patch.dict(sys.modules, {"time": clock}), self.scope(min_ms=5) as stats:
                for i in range(6):
                    self.layer(self.torch.ones(2,3)*i).detach().cpu().numpy()
                self.assertEqual(stats["replayed"],0)
                self.assertEqual(stats["skipped"],4)
                self.assertEqual(stats["captured"],0)

    def test_executor_replay(self):
        import numpy as np
        samples = [self.torch.ones(2,3) * i for i in range(7)]
        expected = [self.layer(x).detach().cpu().numpy().copy() for x in samples]
        with self.scope(record_cuda=False, min_ms=1e-10) as stats:
            for x, y in zip(samples, expected):
                np.testing.assert_allclose(self.layer(x).detach().cpu().numpy(), y, rtol=1e-4, atol=1e-5)
            self.assertEqual(stats["graph"], 0)
            self.assertGreater(stats["replayed"], 0)
        with self.assertRaises(ValueError):
            with self.scope(record_cuda=1):
                self.fail()

    def test_threshold(self):
        for value in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                with self.scope(min_ms=value):
                    self.fail("Invalid time floor")
        for value, expect in ((1e-10, True), (1e10, False)):
            with self.scope(min_ms=value) as stats:
                for i in range(6):
                    x=self.torch.ones(2,3)*i
                    self.layer(x).detach().cpu().numpy()
                self.assertEqual(len(stats["sampled_ms"]),1)
                self.assertEqual(stats["warmup"],1)
                self.assertEqual(len(stats["warmup_ms"]),1)
                self.assertEqual(stats["replayed"]>0,expect)
                self.assertEqual(stats["skipped"],0 if expect else 4)

    def test_ownership_and_rollback(self):
        for layers in ((self.layer, self.layer), (self.layer, self.torch.nn.Linear(3,3))):
            with self.assertRaises(ValueError):
                with self.scope(*layers):
                    self.fail("Expected unsupported ownership or trainability")
            self.assertNotIn("forward", vars(self.layer))
        with self.assertRaisesRegex(RuntimeError, "stop"):
            with self.scope():
                raise RuntimeError("stop")
        self.assertNotIn("forward", vars(self.layer))


if __name__ == "__main__":
    unittest.main()

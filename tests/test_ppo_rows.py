"""PPO full projection reference and single-use score slice."""
import unittest
import os
from types import SimpleNamespace as NS
from unittest.mock import patch
from jittor_trl_cuda.ppo_rows import _PolicyRows, _intercept


class RowsTest(unittest.TestCase):
    def test_reject_unexpected_slice(self):
        proxy = _PolicyRows(NS(shape=(1,5,7)), None, None, None, {})
        for key in ((slice(None),slice(2,None)), (slice(None),slice(-1,-1)), (0,slice(2,-1))):
            with self.assertRaises(RuntimeError):
                proxy[key]

    def test_rollback(self):
        class Head:
            def forward(self, x):
                return x
        h=Head()
        h.weight=NS(_version=0)
        policy=NS(get_output_embeddings=lambda:h)
        model=NS(policy=policy)
        trainer=NS(policy_model=policy,model=model)
        counts=dict(fallback=0)
        torch=NS(is_grad_enabled=lambda:True,is_autocast_enabled=lambda:False)
        def fail(net):
            self.assertIn("forward", vars(h))
            raise RuntimeError("test")
        with patch("jittor_trl_cuda.ppo_rows._eligible", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "test"):
                _intercept(fail, trainer, torch, counts)(model)
            self.assertNotIn("forward", vars(h))
            self.assertIs(_intercept(lambda net: net, trainer, torch, counts)(model),model)
            self.assertEqual(counts["fallback"],1)

    def test_gradient(self):
        if not (os.environ.get("JITTOR_TORCH_SHIM")=="1" or os.environ.get("TEST_NATIVE_ROWS")=="1"):
            self.skipTest("Needs dedicated tensor runtime")
        import numpy as np
        import torch
        for b,n,v,r in ((1,31,513,1),(3,63,129,5),(5,17,35,16),(2,256,31,2)):
            rng=np.random.default_rng(824)
            x0=rng.normal(size=(b,n,8)).astype("float32")
            w=rng.normal(size=(v,8)).astype("float32")
            g=rng.normal(size=(b,r,v)).astype("float32")
            start=n-r-1
            x=torch.tensor(x0,requires_grad=True)
            weight=torch.tensor(w)
            scores=torch.nn.functional.linear(x,weight)
            counts=dict(rows=0,total=0)
            proxy=_PolicyRows(x,weight,scores,torch,counts)
            piece=proxy[:,start:-1]
            with self.assertRaises(RuntimeError):
                proxy[:,start:-1]
            piece /= 1.3
            np.testing.assert_allclose(piece.detach().cpu().numpy(),(x0@w.T)[:,start:-1]/1.3,
                                       atol=1e-5,rtol=1e-4)
            (piece*torch.tensor(g)).sum().backward()
            grad=np.zeros_like(x0)
            grad[:,start:-1]=(g/1.3)@w
            np.testing.assert_allclose(x.grad.detach().cpu().numpy(),grad,atol=1e-5,rtol=1e-4)
            self.assertEqual(counts,dict(rows=b*r,total=b*n))


    def test_normalized_scores(self):
        if not (os.environ.get("JITTOR_TORCH_SHIM")=="1" or os.environ.get("TEST_NATIVE_ROWS")=="1"):
            self.skipTest("Needs dedicated tensor runtime")
        import numpy as np
        import torch
        rng=np.random.default_rng(254)
        x0=rng.normal(size=(3,31,16)).astype("float32")
        w=rng.normal(size=(513,16)).astype("float32")
        g=rng.normal(size=(3,5)).astype("float32")
        x=torch.tensor(x0,requires_grad=True)
        weight=torch.tensor(w)
        scores=torch.nn.functional.linear(x,weight)
        proxy=_PolicyRows(x,weight,scores,torch,dict(rows=0,total=0))
        logits=proxy[:,25:-1]
        logits/=0.7000001
        from jittor_trl_cuda._cuda import _fp32_logp
        ids=torch.full((3,5),7,dtype=torch.long)
        with patch("jittor_trl_cuda._cuda._count_compat") as compat:
            loss=(_fp32_logp(logits,ids,torch)*torch.tensor(g)).sum()
            compat.assert_not_called()
        loss.backward()
        z=(x0[:,25:-1]@w.T)/0.7000001
        e=np.exp(z-z.max(axis=-1,keepdims=True))
        d=-e/e.sum(axis=-1,keepdims=True)
        d[:,:,7]+=1
        grad=np.zeros_like(x0)
        grad[:,25:-1]=((d*g[:,:,None])/0.7000001)@w
        np.testing.assert_allclose(x.grad.detach().cpu().numpy(),grad,atol=1e-5,rtol=1e-4)


if __name__=="__main__":
    unittest.main()

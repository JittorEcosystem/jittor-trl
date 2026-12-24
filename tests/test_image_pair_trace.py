import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from image_pair_trace import Trace, compare_trace, effective_logits


def test_effective_predictions_include_first_supervised_token():
    values = np.arange(72, dtype="f").reshape(2,6,6)
    mask = np.array([[0,0,0,1,1,0],[0,0,0,0,1,1]])
    expected = np.concatenate([values[0,2:4],values[1,3:5]])
    for start in (0,1,2):
        np.testing.assert_array_equal(effective_logits(values[:,start:],mask),expected)
    with pytest.raises(ValueError, match="missing"):
        effective_logits(values[:,3:],mask)


def test_optimizer_steps_and_corruptions(tmp_path):
    class Model:
        def register_forward_hook(self, hook):
            self.hook = hook
            return NS(remove=lambda: delattr(self,"hook"))

    class Trainer:
        model = Model()
        def compute_loss(self):
            self.model.hook(self.model, (), NS(logits=np.ones((2,4,8),dtype="f")))
            return np.array(1,dtype="f")

    class Parameter:
        grad = np.ones((2,2),dtype="f")

    for arm in ("native","base","jittor"):
        out = tmp_path/arm
        out.mkdir()
        trace = Trace(tmp_path,out,np.array([[0,0,1,1]]*2),None)
        t = Trainer()
        p = Parameter()
        p.data = np.zeros_like(p.grad)
        trace.host = lambda x: (x.data if x is p else x).copy()
        opt = NS(param_groups=[dict(lr=.001)],state={p:dict(momentum_buffer=p.grad.copy())})
        with trace.observe(t):
            for i in range(15):
                t.compute_loss()
                trace.pre(i,p,opt)
                p.data -= .001*p.grad
                if i==12 and arm=="base":
                    opt.state[p]["momentum_buffer"][1,0] += 1
                trace.post(i,p,opt)
                opt.state[p]["momentum_buffer"] = p.grad.copy()
        assert "compute_loss" not in vars(t) and not hasattr(t.model,"hook")
    assert compare_trace(tmp_path) == {"base":{"12_momentum":1},"jittor":{}}
    f = tmp_path/"base"/"trajectory.json"
    records = json.loads(f.read_text())
    records["14_before"]["reference"] = "wrong"
    f.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="14_before"):
        compare_trace(tmp_path)
    del records["14_before"]
    f.write_text(json.dumps(records))
    with pytest.raises(ValueError, match="incomplete"):
        compare_trace(tmp_path)

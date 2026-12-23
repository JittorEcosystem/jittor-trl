from types import SimpleNamespace as NS
import numpy as np
import pytest
from jittor_trl_cuda.paired import _eligible, _averages


def test_arbitrary_pairs():
    a = np.array([[1,3,1,1],[0,0,0,0],[3,5,0,1],[2,2,0,1],[4,2,1,1],[0,0,0,0]],dtype='f')
    assert _averages(a)=={'entropy':2.5,'logits/chosen':4,'logits/rejected':2,'mean_token_accuracy':.5}
    b = _averages(a*0)
    assert np.isnan(b["entropy"]) and b["mean_token_accuracy"]==0


def test_scope_eligibility():
    torch = NS(float32='f',int64='i')
    dev = NS(type='cuda')
    m = NS(training=True)
    o = NS(model=m,precompute_ref_logps=True,use_liger_kernel=False,use_weighting=False,
           ld_alpha=None,accelerator=NS(num_processes=1),f_divergence_type="reverse_kl",
           loss_types=['sigmoid'],loss_weights=[.6])
    args = {k:NS(dtype='i',ndim=2,device=dev,shape=(10,31),numel=lambda:310)
            for k in ('input_ids','completion_mask','attention_mask')}
    for k in ('ref_chosen_logps','ref_rejected_logps'):
        args[k] = NS(dtype='f',device=dev,shape=(5,),requires_grad=False)
    assert _eligible(o,m,args,torch)
    for owner,key,value in [(o,'use_weighting',True),(o,'ld_alpha',.2),(o,'loss_types',['sigmoid','sft']),
                            (m,'training',False),(o,'precompute_ref_logps',False),
                            (o.accelerator,'num_processes',2),(args['input_ids'],'shape',(3,31)),
                            (args['completion_mask'],'dtype','f'),(args['ref_rejected_logps'],'requires_grad',True)]:
        old=getattr(owner,key)
        setattr(owner,key,value)
        assert not _eligible(o,m,args,torch)
        setattr(owner,key,old)


@pytest.mark.parametrize("batch,length", [(2, 2), (6, 31), (10, 257)])
def test_predictor_alignment_and_score_backward(monkeypatch, batch, length):
    from jittor_trl_cuda import paired, _cuda_ops
    calls = []
    class Array(np.ndarray):
        def contiguous(self):
            return self.copy()
        def detach(self):
            return self
    class Function:
        @classmethod
        def apply(cls, *args):
            ctx = NS()
            ctx.save_for_backward = lambda *vals: setattr(ctx, 'saved_tensors', vals)
            calls.append((cls, ctx))
            return cls.forward(ctx, *args)
    torch = NS(autograd=NS(Function=Function))
    labels = np.arange(batch*length).reshape(batch, length).view(Array)
    labels[::2, -1] = -100
    x = object()
    invalid = np.zeros((batch, length-1), dtype=np.int32)
    def fake_rows(jt, logits, ids):
        assert logits is x
        np.testing.assert_array_equal(ids, labels[:, 1:])
        return np.maximum(ids, 0), ids+7, invalid, ids
    monkeypatch.setattr(paired, "_rows", fake_rows)
    def backward(t, jt, logits, ids, norm, maxima, grad, causal, log_softmax):
        assert logits is x and causal and not log_softmax and norm is maxima
        np.testing.assert_array_equal(norm, labels[:, 1:] + 7)
        np.testing.assert_array_equal(ids, labels[:, 1:])
        return grad
    monkeypatch.setattr(_cuda_ops, "_selected_backward", backward)
    score = paired._paired_score(torch, None)
    values, rows = score(x, labels)
    np.testing.assert_array_equal(values, np.maximum(labels[:, 1:], 0).sum(-1))
    np.testing.assert_array_equal(rows, labels[:, 1:])
    cls, ctx = calls[0]
    assert cls.backward(ctx, "gradient") == ("gradient", None, None, None)
    invalid[-1,-1] = 1
    with pytest.raises(IndexError, match="outside vocabulary"):
        score(x, labels)
    assert len(calls) == 1


def test_reference_mode_forwards_only_detached_logits():
    from contextlib import contextmanager
    from jittor_trl_cuda.paired import _reference_call
    state = [True]
    @contextmanager
    def mode(on):
        state.append(on)
        try:
            yield
        finally:
            state.pop()
    torch = NS(is_grad_enabled=lambda: state[-1], enable_grad=lambda: mode(True))

    class Ref:
        training = False
        def modules(self):
            return (self,)
        def __call__(self, **kwargs):
            assert state[-1] and kwargs == {"input_ids": 4}
            return NS(logits=NS(detach=lambda: "detached"))

    class Owner:
        model = object()
        ref_model = Ref()
        accelerator = NS(num_processes=1)
        use_liger_kernel = False
        def compute(self, inputs):
            if isinstance(self, Owner):
                return "fallback"
            with mode(False):
                result = self.ref_model(**inputs)
                assert not state[-1]
                return result.logits
    owner = Owner()
    stats = dict(calls=0,fallback=0)
    run = _reference_call(owner, owner.compute, torch, stats)
    assert run({"input_ids":4}) == "detached"
    assert state==[True]
    for obj, key, value in [(owner.ref_model, "training", True),
                            (owner.accelerator, "num_processes", 2),
                            (owner, "use_liger_kernel", True),
                            (owner, "ref_model", owner.model),
                            (owner, "ref_model", None)]:
        old = getattr(obj,key)
        setattr(obj,key,value)
        assert run({}) == "fallback"
        setattr(obj,key,old)
    with mode(False):
        assert run({}) == "fallback"
    owner.ref_model._forward_hooks = {1:object()}
    assert run({}) == "fallback"
    assert stats == dict(calls=1,fallback=7)


def test_reference_mode_changed_model_fails():
    from jittor_trl_cuda.paired import _ReferenceView
    owner = NS(ref_model=object())
    view = _ReferenceView(owner,owner.ref_model,None,{})
    owner.ref_model = None
    with pytest.raises(RuntimeError,match="changed"):
        view.ref_model(input_ids=1)


@pytest.mark.parametrize("kl", [True, False])
def test_shared_precompute(kl):
    from contextlib import contextmanager
    from jittor_trl_cuda.paired import _unpaired_call
    state = [True]
    @contextmanager
    def mode(on):
        state.append(on)
        try:
            yield
        finally:
            state.pop()
    torch = NS(is_grad_enabled=lambda: state[-1], enable_grad=lambda: mode(True))

    def observer():
        pass

    class Model:
        _forward_hooks = {1: observer}
        def modules(self):
            return (self,)
        def __call__(self, x, attention_mask):
            assert state[-1] and attention_mask == 4
            return NS(logits=NS(detach=lambda: x))

    class Trainer:
        model, ref_model = Model(), None
        is_peft_model, ref_adapter_name = False, None
        accelerator = NS(num_processes=1)
        precompute_ref_log_probs = True
        def compute(self, padded_batch):
            if isinstance(self, Trainer):
                return "fallback"
            with mode(False):
                out = [self.model(x, attention_mask=4).logits for x in padded_batch]
                assert not state[-1]
            return out
    owner = Trainer()
    stats = dict(calls=0, fallback=0)
    run = _unpaired_call(owner, owner.compute, torch, stats, (observer,))
    batch = [1, 2] if kl else [1]
    assert run(padded_batch=batch) == batch and state == [True]
    for key, value in (("ref_model", object()), ("ref_adapter_name", "ref"), ("is_peft_model", True),
                       ("precompute_ref_log_probs", False), ("model", Model())):
        old = getattr(owner, key)
        setattr(owner, key, value)
        assert run(batch) == "fallback"
        setattr(owner, key, old)
    with mode(False):
        assert run(batch) == "fallback"
    owner.model._forward_hooks = {2: object()}
    assert run(batch) == "fallback"
    assert stats == dict(calls=len(batch), fallback=7)


def test_kto_kl_scope_shared_training_only():
    from contextlib import nullcontext
    from jittor_trl_cuda.paired import _kl_call
    torch = NS(is_grad_enabled=lambda: True, enable_grad=nullcontext)
    class Net:
        training = True
        def modules(self):
            return (self,)
        def __call__(self, input_ids):
            return NS(logits=NS(detach=lambda: input_ids))
    owner = NS(model=Net(), is_peft_model=False, ref_model=None, ref_adapter_name=None,
               calculate_KL=True, accelerator=NS(num_processes=1), precompute_ref_log_probs=True)
    def orig(model, batch):
        return "ordinary" if isinstance(model, Net) else model(input_ids=batch).logits
    stats = dict(calls=0, fallback=0)
    run = _kl_call(owner, orig, torch, stats, ())
    assert run(owner.model, 9) == 9
    assert run(Net(), 9) == "ordinary"
    owner.calculate_KL = False
    assert run(owner.model, 9) == "ordinary"
    owner.calculate_KL = True
    owner.model.training = False
    assert run(owner.model, 9) == "ordinary"
    assert stats == dict(calls=1, fallback=3)


def test_rollout_scope_isolation_and_failure_restore():
    from contextlib import contextmanager
    from jittor_trl_cuda.paired import _rollout_calls
    modes = [True]
    @contextmanager
    def mode(on):
        modes.append(on)
        try:
            yield
        finally:
            modes.pop()
    torch = NS(is_grad_enabled=lambda: modes[-1], enable_grad=lambda: mode(True))

    class Network:
        training = True
        def modules(self):
            return (self,)
        def __call__(self, x):
            assert modes[-1]
            return NS(logits=NS(detach=lambda: x))
    net = Network()
    owner = NS(model=net, ref_model=None, beta=0., use_vllm=False, args=NS(gradient_checkpointing=False),
               accelerator=NS(num_processes=1))
    def score(model, x):
        return "normal" if model is net else model(x).logits
    def rollout(x):
        with mode(False):
            if x is None:
                raise RuntimeError("interrupted")
            y = compute(net, x)
            assert not modes[-1]
            return y
    stats = dict(calls=0, fallback=0)
    generate, compute = _rollout_calls(owner, rollout, score, torch, (), stats)
    assert generate(9) == 9
    with pytest.raises(RuntimeError, match="interrupted"):
        generate(None)
    with mode(False):
        assert compute(net, 9) == generate(9) == "normal"
    owner.beta = .1
    assert generate(9) == "normal"
    assert stats == dict(calls=1, fallback=1)


def test_score_window_skips_generation_and_restores_on_error():
    from contextlib import contextmanager
    from jittor_trl_cuda.paired import _rollout_calls, _ScoreWindow
    busy = []
    mode = [True]

    @contextmanager
    def scope():
        busy.append(True)
        try:
            yield
        finally:
            busy.pop()

    net = NS(training=True, modules=lambda: ())
    owner = NS(model=net, ref_model=None, beta=0., use_vllm=False,
               args=NS(gradient_checkpointing=False), accelerator=NS(num_processes=1))

    def score(model, fail):
        assert busy
        if fail:
            raise ValueError("score")
        return 3

    def rollout(fail):
        assert not busy
        mode[0] = False
        try:
            return compute(net, fail)
        finally:
            mode[0] = True

    window = _ScoreWindow(scope)
    generate, compute = _rollout_calls(owner, rollout, score, NS(is_grad_enabled=lambda: mode[0]),
                                       (), dict(calls=0, fallback=0), window)
    for _ in range(2):
        assert generate(False) == 3 and busy
        assert compute(net, False) == 3 and not busy
    with pytest.raises(ValueError):
        generate(True)
    assert not busy
    generate(False)
    with pytest.raises(ValueError):
        compute(net, True)
    assert not busy
    generate(False)
    generate(False)
    window.close()
    assert not busy


def test_simple_reference_gate():
    from jittor_trl_cuda.paired import _simple_reference
    from types import SimpleNamespace as Obj
    t=Obj(int64="i64")
    owner=Obj(ld_alpha=None)
    for shape,eligible in [((2,257),True),((6,19),True),((3,31),False),((2,1),False)]:
        x=Obj(ndim=2,shape=shape,numel=lambda:shape[0]*shape[1],device=Obj(type="cuda"),dtype="i64")
        batch=dict(input_ids=x,attention_mask=x,completion_mask=x)
        assert _simple_reference(owner,batch,t)==eligible
        assert not _simple_reference(owner,dict(input_ids=x),t)
        owner.ld_alpha=0.25
        assert not _simple_reference(owner,batch,t)
        owner.ld_alpha=None
        x.dtype="f32"
        assert not _simple_reference(owner,batch,t)

"""Offline contracts for the explicitly enabled package-level CUDA paths."""
from types import SimpleNamespace as NS
import pytest

import jittor_trl
from jittor_trl_cuda import _cuda
from jittor_trl._gfpo import _TARGET


def test_opt_in():
    callbacks = {}
    jittor_trl.register(callbacks.__setitem__)
    assert set(callbacks) == {_TARGET}
    assert set(_cuda.TARGETS) == {
        "trl.trainer.rloo_trainer",
        "trl.experimental.online_dpo.online_dpo_trainer",
        "trl.experimental.xpo.xpo_trainer",
        "trl.experimental.nash_md.nash_md_trainer",
        "trl.trainer.sft_trainer", "trl.trainer.dpo_trainer", "trl.trainer.grpo_trainer",
        "trl.experimental.kto.kto_trainer", "trl.experimental.bco.bco_trainer",
        "trl.experimental.cpo.cpo_trainer", "trl.experimental.orpo.orpo_trainer",
    }
    from jittor_trl._gfpo import _GRPO_SHA
    assert _cuda.TARGETS["trl.trainer.grpo_trainer"] == _GRPO_SHA
    assert _TARGET not in _cuda.TARGETS


@pytest.mark.parametrize("b,n,v", [(1,1,1), (3,17,23), (5,73,49153),
                                    (17,4097,513), (1,65536,8), (4097,3,31)])
@pytest.mark.parametrize("dtype", ["float", "half", "bf"])
def test_dynamic_routing(b, n, v, dtype):
    torch = NS(float32="float", float16="half", bfloat16="bf", int64="long")
    gpu = NS(type="cuda")
    x = NS(ndim=3, device=gpu, dtype=dtype, shape=(b,n,v), numel=lambda:b*n*v)
    ids = NS(device=gpu, dtype="long", shape=(b,n))
    assert _cuda._eligible(x, ids, torch)
    for obj, key, value in [(x,"dtype","double"),(x,"device",NS(type="cpu")),
                            (x,"shape",(b,0,v)),(x,"numel",lambda:2**31),
                            (ids,"shape",(b,n,2)),(ids,"dtype","int32")]:
        old = getattr(obj, key)
        setattr(obj, key, value)
        assert not _cuda._eligible(x, ids, torch)
        setattr(obj, key, old)


def test_ownership_and_restore(monkeypatch):
    import sys
    from pathlib import Path
    from hashlib import sha256

    torch = NS()
    jt = NS()
    module = NS(__file__=__file__, __name__=__name__)
    utils = NS(__file__=__file__, __name__=__name__)

    def selective_log_softmax(logits, index):
        return logits

    def entropy_from_logits(logits, chunk_size=128):
        return logits

    utils.selective_log_softmax = module.selective_log_softmax = selective_log_softmax
    utils.entropy_from_logits = module.entropy_from_logits = entropy_from_logits
    for k, v in {"jittor":jt, "torch":torch, "trl.trainer":NS(utils=utils),
                 "jittor.compat.torch.publication":NS(namespace_owner=lambda t:jt)}.items():
        monkeypatch.setitem(sys.modules, k, v)
    from jittor_trl_cuda import _cuda_ops
    monkeypatch.setattr(_cuda_ops, "operation", lambda t,j,**kw: object())
    digest = sha256(Path(__file__).read_bytes()).hexdigest()
    monkeypatch.setattr(_cuda, "_UTILS", digest)
    monkeypatch.setattr(_cuda, "version", lambda k:"0.29.1" if k=="trl" else "5.9.0")
    changes = []

    def replace(m, name, new, expected):
        assert getattr(m, name) is expected
        changes.append((m, name, expected))
        setattr(m, name, new)

    with pytest.raises(RuntimeError, match="sources"):
        _cuda.patch(module, _replace=replace)
    monkeypatch.setitem(_cuda.TARGETS, __name__, digest)
    module.entropy_from_logits = lambda *args:None
    with pytest.raises(RuntimeError, match="owner"):
        _cuda.patch(module, _replace=replace)
    assert not changes
    module.entropy_from_logits = entropy_from_logits
    assert _cuda.patch(module, _replace=replace)
    assert not _cuda.patch(module, _replace=replace)
    assert len(changes)==2
    for m, name, old in reversed(changes):
        setattr(m, name, old)
    assert module.entropy_from_logits is entropy_from_logits
    assert module.selective_log_softmax is selective_log_softmax


def test_sft_scope():
    from jittor_trl_cuda._sft import _eligible
    torch = NS(int64="long")
    trainer = NS(model=NS(training=True), args=NS(use_liger_kernel=False),
                 accelerator=NS(num_processes=1), num_virtual_tokens=0, aux_loss_enabled=False)
    ids = NS(dtype="long", device=NS(type="cuda"), shape=(3,11), ndim=2, numel=lambda:33)
    batch = dict(labels=ids, attention_mask=ids)
    assert _eligible(trainer, batch, torch)
    assert not _eligible(trainer, dict(batch, shift_labels=ids), torch)
    assert not _eligible(trainer, dict(labels=ids), torch)
    for obj, field, value in [(trainer, "num_virtual_tokens", 1),
                              (trainer.model, "training", False),
                              (trainer.args, "use_liger_kernel", True),
                              (trainer.accelerator, "num_processes", 2),
                              (trainer, "aux_loss_enabled", True)]:
        old = getattr(obj, field)
        setattr(obj, field, value)
        assert not _eligible(trainer, batch, torch)
        setattr(obj, field, old)


@pytest.mark.parametrize("kto", [False, True])
def test_causal_calling_convention(monkeypatch, kto):
    import numpy as np
    x = np.zeros((2, 4, 7))
    y = np.array([[0, 1, -100, 4], [5, 0, 2, 1]])
    total = np.array([4., 9.])
    fn = _cuda._causal_scores(lambda *args: len(args), lambda a,b: total, None, kto=kto)
    monkeypatch.setattr(_cuda, "_eligible", lambda *args: True)
    assert fn(x, y) is total
    assert np.array_equal(fn(x, y, True), [2., 3.])
    if kto:
        with pytest.raises(TypeError):
            fn(x, y, False, True)
    else:
        assert fn(x, y, False, True) == 4
    assert fn(x[:, :1], y[:, :1]) == (3 if kto else 4)
    monkeypatch.setattr(_cuda, "_eligible", lambda *args: False)
    assert fn(x, y) == (3 if kto else 4)


def test_compatibility_vector_score():
    import numpy as np
    class Tensor(np.ndarray):
        device = NS(type="cuda")
        def numel(self):
            return self.size
        def unsqueeze(self, axis):
            return np.expand_dims(self, axis)
    torch = NS(float32=np.float32, float16=np.float16, bfloat16=object(), int64=np.int64,
               gather=lambda x,d,i: np.take_along_axis(x,i,axis=d),
               logsumexp=lambda x,d: np.logaddexp.reduce(x,axis=d))
    x = np.arange(60,dtype="f").reshape(3,4,5).view(Tensor)
    i = np.ones((3,4),dtype="int64").view(Tensor)
    fn = _cuda._vector_score(lambda *_: None,torch)
    assert fn(x.astype("d"),i) is None and fn(x,i[:2]) is None
    np.testing.assert_allclose(fn(x,i),x[:,:,1]-np.log(np.exp(x).sum(-1)),atol=1e-5)


@pytest.mark.parametrize("flag", ["subclass", "encoder", "aux", "distributed", "override"])
def test_orpo_forward_preserves_unsupported_calls(flag):
    class Trainer:
        is_encoder_decoder = flag == "encoder"
        aux_loss_enabled = flag == "aux"
        accelerator = NS(num_processes=2 if flag == "distributed" else 1)
    class Other(Trainer):
        pass
    obj = Other() if flag == "subclass" else Trainer()
    score = object()
    obj.get_batch_logps = None if flag == "override" else score
    wrapped = _cuda._orpo_forward(Trainer, lambda *args: args, score,
                                  NS(autograd=NS(Function=type("F", (), {"apply": None}))), None)
    assert wrapped(obj, "model", "batch") == (obj, "model", "batch")


@pytest.mark.parametrize("limit,remaining", [(12,5),(6,3),(3,0),(1,0)])
def test_online_causal_offset_and_vision(monkeypatch,limit,remaining):
    import numpy as np

    class Matrix(np.ndarray):
        device = NS(type="cuda")
        def size(self, dim):
            return self.shape[dim]

    prompt = np.arange(10, dtype="int64").reshape(2,5).view(Matrix)
    comp = np.arange(6, dtype="int64").reshape(2,3).view(Matrix)
    torch = NS(int64=np.int64, cat=lambda parts,dim: np.concatenate(
        [np.asarray(x) for x in parts], axis=dim).view(Matrix))
    vision = {k:object() for k in ("pixel_values","pixel_attention_mask","image_sizes","image_grid_thw")}
    def model(x,**kw):
        assert tuple(x.shape) == (2,remaining+3)
        assert np.array_equal(np.asarray(x),np.asarray(kw.pop("attention_mask")))
        assert kw == vision
        return NS(logits=np.arange(x.shape[1])[None,:,None])
    monkeypatch.setattr(_cuda,"_eligible",lambda *args: True)
    route = _cuda._online_forward(lambda *args: None,lambda x,i:x,torch)
    score = route(NS(max_length=limit),model,prompt,prompt,comp,comp,dict(vision,unknown=1))
    assert score.ravel().tolist() == [max(remaining-1,0)+i for i in range(3)]


def test_online_dispatch_cpu_passthrough():
    route = _cuda._online_forward(lambda *args: "original",None,None)
    assert route(None,None,None,None,NS(device=NS(type="cpu")),None) == "original"


def test_reference_score_bounds(monkeypatch):
    import numpy as np
    calls = []
    class Tensor(np.ndarray):
        device = NS(type="cuda")
        requires_grad = False
        def numel(self): return self.size
        def is_contiguous(self): return self.flags.c_contiguous
        def unsqueeze(self, axis): return np.expand_dims(self, axis)
        def sync(self): calls.append(self.shape)
    torch = NS(float32=np.float32, float16=np.float16, bfloat16=None, int64=np.int64,
               gather=lambda x,d,i: np.take_along_axis(x,i,axis=d),
               cat=lambda xs,dim:np.concatenate(xs,axis=dim),
               logsumexp=lambda x,d: np.logaddexp.reduce(x,axis=d))
    torch.arange=lambda n,device,dtype:np.arange(n,dtype=dtype)
    torch.index_select=lambda x,dim,ids:np.take(x,ids,axis=dim)
    monkeypatch.setattr(_cuda, "_REFERENCE_ELEMENTS", 21)
    x = np.arange(70,dtype="f").reshape(2,5,7).view(Tensor)
    i = (np.arange(10,dtype="int64")%7).reshape(2,5).view(Tensor)
    expected=np.take_along_axis(x,i[:,:,None],-1)[:,:,0]-np.logaddexp.reduce(x,-1)
    fn=_cuda._vector_score(lambda *_:None,torch)
    np.testing.assert_array_equal(fn(x,i),expected)
    assert calls==[(2,5,7),(3,),(3,),(3,),(1,)]
    calls.clear()
    x.requires_grad=True
    np.testing.assert_array_equal(fn(x,i),expected)
    assert not calls
    for bad in (-1,7):
        invalid=i.copy()
        invalid[0,1]=bad
        with pytest.raises(IndexError):
            fn(x,invalid)
    short = x[:1, 2:4]
    short.requires_grad = True
    target = i[:1, 2:4]
    indexed = _cuda._vector_score(lambda *_:None, torch, index_views=True)
    np.testing.assert_array_equal(indexed(short, target), expected[:1, 2:4])
    for bad in (-1,7):
        invalid = target.copy()
        invalid[0,0] = bad
        with pytest.raises(IndexError):
            indexed(short, invalid)
    np.testing.assert_array_equal(indexed(x[:,::2],i[:,::2]),expected[:,::2])
    fn(x[:,::2],i[:,::2])
    assert not calls


def test_compat_entropy_keeps_formula_and_bounds(monkeypatch):
    import numpy as np
    sizes, materialized = [], []
    class Tensor(np.ndarray):
        device = NS(type="cuda")
        requires_grad = False
        def numel(self): return self.size
        def is_contiguous(self): return self.flags.c_contiguous
        def sync(self): materialized.append(self.size)
    def entropy(x,chunk_size):
        sizes.append(chunk_size)
        y=x-np.logaddexp.reduce(x,axis=-1,keepdims=True)
        return -(np.exp(y)*y).sum(-1)
    torch=NS(float32=np.float32,cat=lambda xs,dim:np.concatenate(xs,axis=dim))
    monkeypatch.setattr(_cuda,"_REFERENCE_ELEMENTS",4*2*7)
    x=np.arange(105,dtype="f").reshape(3,5,7).view(Tensor)
    fn=_cuda._bounded_entropy(entropy,torch)
    result=fn(x,chunk_size=8)
    assert sizes==[2]*8 and materialized==[2]*7+[1]
    np.testing.assert_array_equal(result,entropy(x,8))
    x.requires_grad=True
    fn(x)
    assert sizes[-1]==128


@pytest.mark.parametrize("batch,prompt,answer,limit", [
    (1, 5, 1, 6), (3, 31, 7, 23), (5, 257, 3, 260),
    (2, 9, 2, 3), (1, 3, 5, 4), (3, 0, 5, 5),
])
def test_online_suffix_routing(monkeypatch, batch, prompt, answer, limit):
    import numpy as np
    from jittor_trl_cuda.online_memory import _tail_scope

    class Matrix(np.ndarray):
        device = NS(type="cuda")

        def size(self, dim):
            return self.shape[dim]

    def ids(n):
        return np.arange(batch*n, dtype="int64").reshape(batch,n).view(Matrix)

    class Decoder:
        def forward(self, x, *, attention_mask, logits_to_keep=0):
            assert np.array_equal(np.asarray(x), np.asarray(attention_mask))
            self.kept = logits_to_keep
            return NS(logits=np.asarray(x)[:, -logits_to_keep:, None])

        __call__ = forward

    torch = NS(int64=np.int64, cat=lambda parts,dim: np.concatenate(
        [np.asarray(x) for x in parts], axis=dim).view(Matrix))
    monkeypatch.setattr(_cuda, "_eligible", lambda *args: True)
    route = _cuda._online_forward(lambda *args: None, lambda x,i:x, torch)
    owner = NS(model=Decoder(), ref_model=Decoder(), max_length=limit)
    args = ids(prompt), ids(prompt), ids(answer), ids(answer)
    expected = route(owner, owner.model, *args)
    live = min(prompt, max(0,limit-answer))
    counts = dict(calls=0, fallback=0, skipped_rows=0)
    token = _tail_scope.set((owner, owner.model, owner.ref_model, counts))
    try:
        for model in (owner.model,owner.ref_model):
            actual = route(owner,model,*args)
            np.testing.assert_array_equal(actual,expected)
            assert model.kept == (answer+1 if live>1 else 0)
        assert counts["skipped_rows"] == 2*batch*max(0,live-1)
        route(owner,owner.model,*args,vision_inputs={})
        assert owner.model.kept == 0
        owner.model = Decoder()
        route(owner,owner.model,*args)
        assert owner.model.kept == 0
    finally:
        _tail_scope.reset(token)
    route(owner,owner.ref_model,*args)
    assert owner.ref_model.kept == 0


def test_online_tail_requires_explicit_forward_keyword():
    from jittor_trl_cuda.online_memory import _tail_request, _tail_scope
    model = NS(forward=lambda x,**kw: x)
    owner = NS(model=model, ref_model=object())
    stats = dict(fallback=0)
    token = _tail_scope.set((owner, model, owner.ref_model, stats))
    try:
        assert _tail_request(owner,model,7,3,None) is None
        assert stats["fallback"] == 1
    finally:
        _tail_scope.reset(token)


def test_low_precision_score_avoids_tensor_iteration():
    import numpy as np

    class Tensor(np.ndarray):
        device = NS(type="cuda")
        def __iter__(self):
            raise AssertionError("iteration calls unbind")
        def numel(self):
            return self.size
        def unsqueeze(self, axis):
            return np.expand_dims(self, axis)
        def gather(self, dim, index):
            return np.take_along_axis(self, index, axis=dim)

    def log_softmax(x, dim):
        assert x.ndim == 2
        return x - np.logaddexp.reduce(x, axis=dim, keepdims=True)

    torch = NS(float32=np.float32, float16=np.float16, bfloat16=None,
               int64=np.int64, nn=NS(functional=NS(log_softmax=log_softmax)),
               stack=np.stack)
    fn = _cuda._vector_score(lambda *_: None, torch)
    x = np.arange(60, dtype=np.float16).reshape(3, 4, 5).view(Tensor)
    ids = (np.arange(12).reshape(3, 4) % 5).astype(np.int64).view(Tensor)
    assert fn(x, ids[:2]) is None
    ref = np.take_along_axis(np.asarray(x), np.asarray(ids)[..., None], -1)[..., 0]
    np.testing.assert_array_equal(fn(x, ids), ref - np.logaddexp.reduce(np.asarray(x), -1))

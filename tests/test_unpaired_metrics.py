from types import SimpleNamespace as NS
import numpy as np
import pytest
from jittor_trl_cuda.metrics import _indices,_eligible,_collect


@pytest.mark.parametrize("labels",[[True],[False],[True,False,False],[False,True,False,True,False]])
def test_split(labels):
    x=np.arange(len(labels))
    a,b=_indices(labels)
    np.testing.assert_array_equal(x[a],x[np.asarray(labels)])
    np.testing.assert_array_equal(x[b],x[~np.asarray(labels)])


@pytest.mark.parametrize("labels",[[],None,[True,1],["true"],[0,1],np.ones(2)])
def test_reject_ambiguous_labels(labels):
    assert _indices(labels) is None


@pytest.mark.parametrize("kto",[False,True])
def test_single_device_precomputed_only(kto):
    model=object()
    t=NS(model=model,accelerator=NS(num_processes=1),is_encoder_decoder=False,
         aux_loss_enabled=False,args=NS(),calculate_KL=True)
    ref=NS(shape=(3,),dtype="fp32",requires_grad=False)
    batch=dict(label=[True,False,True],reference_logps=ref,reference_KL_logps=ref)
    def allowed():
        return _eligible(t,model,batch,kto,NS(Tensor=NS,float32="fp32"))
    assert allowed() is not None
    for obj,key,changed in [(t,"aux_loss_enabled",True),(t,"is_encoder_decoder",True),
                            (t.accelerator,"num_processes",2),(ref,"shape",(2,)),
                            (ref,"requires_grad",True),(ref,"dtype","half")]:
        old=getattr(obj,key)
        setattr(obj,key,changed)
        assert allowed() is None
        setattr(obj,key,old)
    batch.pop("reference_logps")
    assert allowed() is None


def test_collect_once_with_nan_and_empty_class():
    transfers=[]
    class Value(np.ndarray):
        device="cuda"
        def detach(self):return self
        def nansum(self):return np.asarray(np.nansum(np.asarray(self))).view(Value)
        def cpu(self):
            transfers.append(self.size)
            return self
        def numpy(self):return np.asarray(self)
    def tensor(x):return np.asarray(x,dtype="f").view(Value)
    api=NS(bfloat16="bf16",stack=lambda values:tensor(values))
    result=_collect(api,"kl",tensor(.25),(tensor([1.,2.]),tensor([3.,np.nan]),tensor([[4.],[5.]])),
                    (tensor([]),tensor([]),tensor([])))
    assert result=={"kl":.25,"count/chosen":2.,"rewards/chosen_sum":3.,"logps/chosen_sum":3.,"logits/chosen_sum":9.}
    assert transfers==[4]


@pytest.mark.parametrize("labels",[[True],[False],[True,True,False],[False,True,True,True]])
def test_bco_slice_matches_indexing(labels):
    from jittor_trl_cuda.metrics import _sliced_bco
    x=np.arange(len(labels)*12).reshape(len(labels),3,4)
    data=dict(label=labels,completion_input_ids=x,completion_attention_mask=1,completion_labels=x)
    def score(logits,targets,average_log_prob,is_encoder_decoder):
        assert not average_log_prob and not is_encoder_decoder and targets is x
        return logits.sum((1,2))
    model=lambda ids,attention_mask:NS(logits=ids*attention_mask)
    parts=_indices(labels)
    a,b,c,d=_sliced_bco(NS(get_batch_logps=score),model,data,parts)
    for lp,y,mask in [(a,c,np.array(labels)),(b,d,~np.array(labels))]:
        np.testing.assert_array_equal(y,x[mask])
        np.testing.assert_array_equal(lp,x[mask].sum((1,2)))


@pytest.mark.parametrize("labels",[[True],[False],[True,True,False],[False,True,True,True]])
def test_kto_contiguous_order_and_views(labels):
    from jittor_trl_cuda.metrics import _sliced_kto
    x=np.arange(len(labels)*12).reshape(len(labels),3,4)
    data=dict(label=labels,completion_input_ids=x,completion_attention_mask=1,completion_labels=x)
    kl=np.arange(len(labels))
    events=[]
    def compute(m,d):
        assert m is model and d is data
        events.append("kl")
        return kl
    def model(ids,attention_mask):
        assert attention_mask==1
        events.append("model")
        return NS(logits=ids)
    def score(logits,targets,average_log_prob):
        assert not average_log_prob and targets is x
        events.append("score")
        return logits.sum((1,2))
    trainer=NS(get_batch_logps=score,_compute_kl_logps=compute)
    a,b,c,d,result=_sliced_kto(trainer,model,data,_indices(labels))
    assert result is kl and events==["kl","model","score"]
    for lp,y,mask in [(a,c,np.array(labels)),(b,d,~np.array(labels))]:
        np.testing.assert_array_equal(y,x[mask])
        np.testing.assert_array_equal(lp,x[mask].sum((1,2)))
        if y.size:
            assert np.shares_memory(y,x)


def test_kto_interleaved_uses_trainer_forward(monkeypatch):
    from jittor_trl_cuda import metrics
    class Trainer:
        accelerator=NS(device="cuda")
        get_batch_loss_metrics=None
        def forward(self,model,batch):
            raise RuntimeError("original forward")
    trainer=Trainer()
    monkeypatch.setattr(metrics,"_eligible",lambda *a:_indices([False,True,False]))
    with pytest.raises(RuntimeError,match="original forward"):
        metrics._make(trainer,NS(Tensor=np.ndarray),True,Trainer.forward)(None,{})

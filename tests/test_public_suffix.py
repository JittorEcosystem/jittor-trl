from types import SimpleNamespace as NS
import numpy as np
import pytest
from jittor_trl_cuda.suffix import _loss


class Mask(np.ndarray):
    def long(self):
        return self.astype(np.int64)

    def argmax(self,dim):
        return super().argmax(axis=dim)


class Model:
    training=True
    def forward(self,input_ids,attention_mask,logits_to_keep=0,**kwargs):
        self.last=(input_ids,attention_mask,logits_to_keep,kwargs)
        return NS(logits=input_ids.cumsum(axis=1)[:,-logits_to_keep:,None])
    __call__=forward


class Trainer:
    precompute_ref_logps=True
    use_weighting=use_liger_kernel=False
    ld_alpha=None
    accelerator=NS(num_processes=1)
    loss_types=["sigmoid","bco_pair","sft"]
    count=0
    def _truncate_inputs(self,ids,mask,labels):
        return ids[:,:-1],mask[:,:-1],labels[:,:-1]
    def original(self,model,inputs,return_outputs):
        ids,mask,labels=self._truncate_inputs(inputs['input_ids'],inputs['attention_mask'],inputs['completion_mask'])
        out=model(input_ids=ids,attention_mask=mask,pixel_values=inputs['pixel_values'])
        self.count+=1
        return out.logits[:,:-1,0][labels[:,1:].astype(bool)]


@pytest.mark.parametrize("rows",[2,4,10])
@pytest.mark.parametrize("change",["none","full","empty","early","weighted","unknown","eval","refs","ld"])
def test_projection(rows,change):
    model=Model()
    t=Trainer()
    t.model=model
    ids=np.arange(rows*11).reshape(rows,11)
    labels=np.zeros_like(ids).view(Mask)
    labels[:,6:]=1
    labels[-1,4]=1
    data=dict(input_ids=ids,attention_mask=np.ones_like(ids),completion_mask=labels,
              pixel_values=object(),ref_chosen_logps=1,ref_rejected_logps=2)
    if change=="empty":labels[0,:]=0
    if change=="early":labels[0,1]=1
    if change=="weighted":t.use_weighting=True
    if change=="unknown":t.loss_types=["hinge"]
    if change=="eval":model.training=False
    if change=="refs":t.precompute_ref_logps=False
    if change=="ld":t.ld_alpha=0.5
    stats=dict(calls=0,fallback=0,skipped_rows=0)
    expected=t.original(model,data,False)
    actual=_loss(t,t.original,stats)(model,data,change=="full")
    assert t.count==2
    np.testing.assert_array_equal(actual,expected)
    assert model.last[0].shape==model.last[1].shape==(rows,10)
    assert model.last[3]["pixel_values"] is data["pixel_values"]
    assert model.last[2]==(7 if change=="none" else 0)
    assert stats["calls"]==int(change=="none")
    assert stats["skipped_rows"]==(3*rows if change=="none" else 0)

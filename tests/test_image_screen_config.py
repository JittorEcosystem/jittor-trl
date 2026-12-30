import pytest
from benchmark_image_pair import training_config


@pytest.mark.parametrize("task",["dpo","mpo"])
def test_image_config(task,tmp_path):
    args,lr=training_config(dict,task,tmp_path)
    assert args["loss_type"]==(["sigmoid"] if task=="dpo" else ["sigmoid","bco_pair","sft"])
    assert args["learning_rate"]==lr==.001
    assert args["precompute_ref_log_probs"] and args["max_steps"]==15


def test_position_source_scoped_to_dpo():
    from jittor_trl_cuda._cuda import TARGETS, _DPO_POSITIONS, _score_source
    for name,digest in TARGETS.items():
        assert _score_source(name,digest)
        assert _score_source(name,_DPO_POSITIONS)==(name=='trl.trainer.dpo_trainer')
        assert not _score_source(name,'0'*64)
    assert not _score_source('other',_DPO_POSITIONS)
    assert not _score_source('other',None)


@pytest.mark.parametrize('h,w',[(96,144),(144,96),(96,96)])
def test_position_grid(h,w):
    import numpy as np
    from benchmark_image_pair import validate_positions
    coords=np.full((2,630,2),-1,dtype=np.int64)
    valid=[(x,y) for y in range(h//16) for x in range(w//16)]
    coords[:,:len(valid)]=valid
    ids=np.ones((2,30),dtype=np.int64)
    d=dict(image_position_ids=coords,pixel_values=np.zeros((2,630,768),np.float32),
           mm_token_type_ids=ids,input_ids=ids)
    validate_positions(d,h,w)
    for index in [(1,0,0),(0,629,1)]:
        coords[index]+=1
        with pytest.raises(ValueError):
            validate_positions(d,h,w)
        coords[index]-=1
    coords[:]=coords[:,:,::-1].copy()
    with pytest.raises(ValueError,match='coordinate order'):
        validate_positions(d,h,w)

import pytest
from benchmark_image_pair import training_config


@pytest.mark.parametrize("task",["dpo","mpo"])
def test_image_config(task,tmp_path):
    args,lr=training_config(dict,task,tmp_path)
    assert args["loss_type"]==(["sigmoid"] if task=="dpo" else ["sigmoid","bco_pair","sft"])
    assert args["learning_rate"]==lr==.001
    assert args["precompute_ref_log_probs"] and args["max_steps"]==15

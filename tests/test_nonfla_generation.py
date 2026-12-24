import json
import pytest
from tools.check_nonfla_generation import compare


def sample(root):
    data=root/"rows.json"
    data.write_text(json.dumps(dict(rows=[dict(pair=dict(chosen=[dict(content="a")]))]*30)))
    for i,name in enumerate(("native","base","jittor")):
        d=root/name
        d.mkdir()
        step=3-i
        row=dict(status="generation_only",task="evaluation",model="qwen",scope="test",
                 hardware="same",inputs=[dict(input_ids=[[1]*256]*2,attention_mask=[[1]*256]*2)]*15,
                 answers=[dict(ids=[[1],[2]],text=["a","b"])]*15,prompts=["a"]*30,
                 checkpoint="qwen",backend="native" if not i else "jittor",nonfla=True,
                 cuda_extension=i==2,delta=dict(used=0,original=1,recurrent=2),
                 static_generation=False,grouped_hits=None,norm_calls=None,fallback_before=0,
                 fallback_after=0,iterations=10,warmup=5,peak_allocated_bytes=23,dtype="float32",
                 stages_s=[[1,step,1,step+2]]*10,step_seconds=[step]*10,median_step_seconds=step)
        (d/"result.json").write_text(json.dumps(row))
    return data


@pytest.mark.parametrize("key,value",[("fallback_after",1),("step_seconds",[1]*9),("grouped_hits",[1]),
     ("stages_s",[[1,1,1,4]]*10),("delta",dict(original=1,used=0,recurrent=0)),("inputs",[])])
def test_reject(tmp_path,key,value):
    data=sample(tmp_path)
    path=tmp_path/"jittor"/"result.json"
    row=json.loads(path.read_text())
    row[key]=value
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        compare(tmp_path,data)


def test_hidden_token_difference(tmp_path):
    data=sample(tmp_path)
    r=compare(tmp_path,data)
    assert r["generated_match"] and r["judge_pending"] and r["A_over_C"]==3 and r["B_over_C"]==2
    path=tmp_path/"base"/"result.json"
    row=json.loads(path.read_text())
    row["answers"][13]["ids"][0]=[2]
    path.write_text(json.dumps(row))
    r=compare(tmp_path,data)
    assert not r["generated_match"] and r["different_batches"]=={"base":[13],"jittor":[]}


@pytest.mark.parametrize("arm,hits,fallback,ok", [
    ("native", 2, 0, False), ("base", 2, 0, False), ("jittor", 0, 0, False),
    ("jittor", True, 0, False), ("jittor", 2, 1, False), ("jittor", 2, 0, True),
])
def test_fixed_evaluation_walk(tmp_path, arm, hits, fallback, ok):
    data = sample(tmp_path)
    path = tmp_path / arm / "result.json"
    row = json.loads(path.read_text())
    row["delta"]["generation_walk"] = dict(hits=hits, fallback=fallback, count=12)
    path.write_text(json.dumps(row))
    if ok:
        assert compare(tmp_path, data)["generated_match"]
    else:
        with pytest.raises(ValueError, match="traversal"):
            compare(tmp_path, data)

import json
import pytest
from tools.check_nonfla import compare


def sample(root):
    import numpy as np
    for i, arm in enumerate(("native", "base", "jittor")):
        d = root / arm
        d.mkdir()
        row = dict(nonfla=True, backend="jittor" if i else "native",
                   cuda_extension=i == 2, task="sft", checkpoint="qwen", inputs=[1],
                   dtype="float32", hardware="test", lr=.1, delta=dict(used=0, original=1),
                   fallback_before=0, fallback_after=0, warmup=5, step_seconds=[3-i]*10,
                   peak_allocated_bytes=10, training_loss=.5)
        (d/"result.json").write_text(json.dumps(row))
        (d/"state.json").write_text('{"weight":"abc"}')
        for key in ("initial", "final", "first_grad"):
            np.save(d/(key+".npy"), np.ones(2))
        for step in range(3):
            for key in ("gradient","momentum","updated","pre","lr","loss"):
                np.save(d/f"{step}_{key}.npy", np.ones(2))
            (d/f"{step}_logits.json").write_text(json.dumps(
                dict(shape=[1,1,2],sha256="x", reference="x",outside=0,atol=1e-5,rtol=1e-4,max_abs=0)))


@pytest.mark.parametrize("field,value", [
    ("fallback_after",1), ("inputs",[2]), ("delta",dict(used=1, original=1)),
    ("delta",dict(used=0,original=0)), ("cuda_extension",False),
    ("step_seconds",[1]*9), ("nonfla",False)])
def test_reject_contamination(tmp_path, field, value):
    sample(tmp_path)
    p = tmp_path/"jittor/result.json"
    row = json.loads(p.read_text())
    row[field] = value
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        compare(tmp_path)


def test_independent_speed_and_missing_logits(tmp_path):
    sample(tmp_path)
    result = compare(tmp_path)
    assert (result["A_over_C"], result["B_over_C"]) == (3,2)
    (tmp_path/"native/0_logits.json").unlink()
    with pytest.raises(ValueError):
        compare(tmp_path)


def test_public_counters_scoped():
    from jittor_trl_cuda import count_calls, _count
    _count("ignored")
    with count_calls() as outer:
        _count("logp")
        with count_calls() as inner:
            _count("entropy")
        _count("logp")
    _count("ignored")
    assert outer == {"logp": 2}
    assert inner == {"entropy": 1}


@pytest.mark.parametrize("name", ["first_grad.npy","1_gradient.npy","0_momentum.npy","2_updated.npy"])
def test_missing_everywhere(tmp_path, name):
    sample(tmp_path)
    for arm in tmp_path.iterdir():
        (arm/name).unlink()
    with pytest.raises(ValueError):
        compare(tmp_path)


def test_unattributed_and_contaminated(tmp_path):
    sample(tmp_path)
    assert not compare(tmp_path)["attribution_ready"]
    for arm in ("jittor","base"):
        p = tmp_path/arm/"result.json"
        row = json.loads(p.read_text())
        row["delta"]["public_calls"] = {"selected": 8}
        p.write_text(json.dumps(row))
        if arm == "jittor":
            assert compare(tmp_path)["attribution_ready"]
    with pytest.raises(ValueError):
        compare(tmp_path)


def test_no_relaxed_tolerance(tmp_path):
    sample(tmp_path)
    p = tmp_path/"jittor"/"0_logits.json"
    row = json.loads(p.read_text())
    row["atol"] = .1
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        compare(tmp_path)


def test_full_recording_is_never_a_speed_measurement(tmp_path):
    import shutil
    sample(tmp_path)
    for arm in ("native","base","jittor"):
        d=tmp_path/arm
        p=d/"result.json"
        row=json.loads(p.read_text())
        row["status"]="trajectory_only"
        p.write_text(json.dumps(row))
        for i in range(3,15):
            for src in d.glob("0_*"):
                shutil.copyfile(src,d/(str(i)+src.name[1:]))
    result=compare(tmp_path)
    assert result["numerical_pass"] and "A_over_C" not in result
    for arm in ("native","base","jittor"):
        (tmp_path/arm/"14_logits.json").unlink()
    with pytest.raises(ValueError,match="logit trace"):
        compare(tmp_path)


@pytest.mark.parametrize("bad",["status","auxiliary"])
def test_reject_mixed_modes_and_hidden_delta(tmp_path,bad):
    sample(tmp_path)
    p=tmp_path/"base"/"result.json"
    row=json.loads(p.read_text())
    if bad=="status":
        row["status"]="trajectory_only"
    else:
        row["delta"]["auxiliary"]={"used":1,"original":1}
    p.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        compare(tmp_path)


@pytest.mark.parametrize("task",["dpo","mpo","rloo"])
def test_plain_preference_scoring_is_only_a_baseline(task):
    from tools.check_nonfla import check_roles
    baseline=dict(vector_logp=12)
    check_roles(1,task,baseline)
    for arm in [0,2]:
        with pytest.raises(ValueError):
            check_roles(arm,task,baseline)
    with pytest.raises(ValueError):
        check_roles(1,task,dict(**baseline,logp=1))
    with pytest.raises(ValueError):
        check_roles(1,"sft",baseline)


def test_xpo_scoring_stays_in_compatibility_process():
    from tools.check_nonfla import check_roles
    valid = dict(vector_logp=60, indexed_completion=30)
    check_roles(1, "xpo", valid)
    check_roles(1, "xpo", dict(vector_logp=60))
    for arm, task, counts in [
        (0, "xpo", valid), (2, "xpo", valid), (1, "grpo", valid),
        (2, "xpo", dict(indexed_completion=1)), (1, "xpo", dict(valid, logp=1)),
        (1, "xpo", dict(valid, vector_logp=59)), (1, "xpo", dict(valid, indexed_completion=31)),
    ]:
        with pytest.raises(ValueError):
            check_roles(arm, task, counts)


def test_nash_md_scores_one_completion_per_owner():
    from tools.check_nonfla import check_roles
    valid = dict(vector_logp=30, indexed_completion=15)
    check_roles(1, "nash_md", valid)
    for arm, counts in [(1, dict(valid, vector_logp=60)), (1, dict(valid, indexed_completion=16)),
                        (2, valid), (0, valid), (1, dict(valid, logp=1))]:
        with pytest.raises(ValueError):
            check_roles(arm, "nash_md", counts)

@pytest.mark.parametrize("task",["kto","bco","orpo","cpo","ppo"])
def test_vector_compatibility_needs_trainer_evidence(task):
    from tools.check_nonfla import check_roles
    name=f"trl.experimental.{task}.{task}_trainer"
    calls={"kto":60,"bco":30,"ppo":45,"orpo":15,"cpo":15}[task]
    counts={"vector_logp":calls}
    check_roles(1,task,counts,vector_module=name,pair_batch=2)
    if task in ("cpo", "orpo"):
        check_roles(1,task,{"vector_logp":30},vector_module=name,pair_batch=1)
        with pytest.raises(ValueError):
            check_roles(1,task,counts,vector_module=name,pair_batch=1)
    for arm, other, observed, owner in (
        (0,task,counts,name),(2,task,counts,name),(1,task,counts,None),
        (1,task,counts,"trl.trainer.utils"),(1,"sft",counts,name),
        (1,task,{},name),(1,task,{"vector_logp":calls-1},name),(1,task,{"vector_logp":calls+1},name),
        (1,task,{"vector_logp":15.0},name),
        (1,task,dict(counts,logp=1),name),
        (1,task,dict(counts,logp_backward=1),name),
        (1,task,dict(counts,paired_rows=1),name),
    ):
        with pytest.raises(ValueError):
            check_roles(arm,other,observed,vector_module=owner,pair_batch=2)

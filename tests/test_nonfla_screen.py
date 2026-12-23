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
        for key in ("initial", "final"):
            np.save(d/(key+".npy"), np.ones(2))
        for step in range(3):
            (d/f"{step}_logits.json").write_text(json.dumps(
                dict(shape=[1,1,2],sha256="x", reference="x",outside=0)))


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

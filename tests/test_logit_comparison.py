import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from logit_comparison import record_logits


def test_compare_tail_and_reference_identity(tmp_path):
    data = np.zeros((1, 1, 1048577), dtype=np.float32)
    ref, out = tmp_path/'ref', tmp_path/'out'
    ref.mkdir()
    out.mkdir()
    record_logits(data, tmp_path, ref, 0, "native")
    with pytest.raises(FileExistsError):
        record_logits(data, tmp_path, ref, 0, "native")
    data[0, 0, -1] = .5
    record_logits(data, tmp_path, out, 0, "jittor")
    audit = json.loads((out/"0_logits.json").read_text())
    assert audit["outside"] == 1 and audit["max_abs"] == .5
    assert audit["reference"] == json.loads((ref/"0_logits.json").read_text())["sha256"]


def test_compare_invalid(tmp_path):
    data = np.zeros((2, 5, 7), dtype=np.float32)
    record_logits(data, tmp_path, tmp_path, 0, "native")
    for invalid in (data[:1], data.astype("float16"), data+np.nan):
        with pytest.raises(ValueError):
            record_logits(invalid, tmp_path, tmp_path, 0, "jittor")


def test_all_arm_orders_match_streaming(tmp_path, monkeypatch):
    from itertools import permutations
    from logit_comparison import finalize_logits
    data = np.arange(24, dtype=np.float32).reshape(2,3,4)
    arms = {"native": data, "base": data + .002, "jittor": data + .00001}
    expected = None
    for i, order in enumerate([tuple(arms), *permutations(arms)]):
        monkeypatch.setenv("TRL_BENCH_DEFER_LOGITS", str(int(i > 0)))
        root = tmp_path / str(i)
        scratch = root / "scratch"
        scratch.mkdir(parents=True)
        for arm in order:
            (root / arm).mkdir()
            for step in (0, "last"):
                record_logits(arms[arm], scratch, root / arm, step,
                              "native" if arm == "native" else "jittor")
        if i:
            finalize_logits(scratch,root)
        summary = {(k, p.name): p.read_bytes() for k in arms for p in (root/k).glob("*.json")}
        assert len(summary) == 6
        if i == 0:
            expected = summary
        assert summary == expected


def test_missing_deferred_observation(tmp_path,monkeypatch):
    from logit_comparison import finalize_logits
    monkeypatch.setenv("TRL_BENCH_DEFER_LOGITS","1")
    y = np.ones((1,1,3),np.float32)
    for name in ("native","base","jittor"):
        record_logits(y,tmp_path,tmp_path/name,0 if name!="base" else 1,
                      "native" if name=="native" else "jittor")
    with pytest.raises(ValueError,match="Missing"):
        finalize_logits(tmp_path,tmp_path)

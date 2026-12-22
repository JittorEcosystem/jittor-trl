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

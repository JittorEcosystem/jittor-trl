from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from benchmark_reward import check_prm_batch, prm_samples


def test_prm_padding_and_labels():
    ids = np.array([[0, 1, 2], [1, 3, 0]])
    mask = np.array([[0, 1, 1], [1, 1, 0]])
    labels = np.array([[-100, -100, 1], [-100, 0, -100]])
    samples = [dict(input_ids=[1, 2], labels=[-100, 1]),
               dict(input_ids=[1, 3], labels=[-100, 0])]
    check_prm_batch(ids, mask, labels, samples)
    with pytest.raises(ValueError):
        check_prm_batch(ids, mask, labels, samples[::-1])
    with pytest.raises(ValueError):
        check_prm_batch(ids, mask, labels[:1], samples)
    labels[1, -1] = 0
    with pytest.raises(ValueError, match="Padding"):
        check_prm_batch(ids, mask, labels, samples)


def test_wrong_prm_source(tmp_path):
    f = tmp_path/"other.json"
    f.write_text("{}")
    with pytest.raises(ValueError, match="fixture"):
        prm_samples(f, None, None, None)

import ast
import json
from pathlib import Path

import pytest

from tools.check_nonfla import PPO_METRICS, compare_ppo_metrics, ppo_metrics


def history():
    return [dict(dict.fromkeys(PPO_METRICS, 1.0), step=i, episode=2*i, eps=i)
            for i in range(1, 16)]


def test_metric_inventory():
    path = Path(__file__).resolve().parents[1] / "upstream/trl/trl/experimental/ppo/ppo_trainer.py"
    names = {n.slice.value for n in ast.walk(ast.parse(path.read_text()))
             if isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store)
             and isinstance(n.value, ast.Name) and n.value.id == "metrics"
             and isinstance(n.slice, ast.Constant)}
    assert names == set(PPO_METRICS) | {"eps"}


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
def test_matching_invalid_statistics_still_fail(bad):
    rows = history()
    for row in rows:
        row["val/ratio_var"] = float(bad)
    saved = json.loads(json.dumps(ppo_metrics(rows), allow_nan=False))
    assert saved[0]["val/ratio_var"] == bad
    failures = compare_ppo_metrics(saved, saved)
    assert failures == {f"{i}_nonfinite_val/ratio_var": 1 for i in range(1, 16)}


def test_original_precision():
    ref = ppo_metrics(history())
    rows = history()
    rows[0]["eps"] = 123
    rows[0]["policy/entropy_avg"] = 1.000109
    assert not compare_ppo_metrics(ref, ppo_metrics(rows))
    rows[0]["policy/entropy_avg"] = 1.000111
    assert compare_ppo_metrics(ref, ppo_metrics(rows)) == {"1_metric_policy/entropy_avg": 1}


def test_missing_or_reordered_records():
    ref = ppo_metrics(history())
    for bad in [ref[:-1], ref[::-1], [{}] + ref[1:]]:
        with pytest.raises(ValueError):
            compare_ppo_metrics(ref, bad)
    with pytest.raises(ValueError):
        ppo_metrics(history()[::-1])
    with pytest.raises(ValueError):
        ppo_metrics(history()[:-1])

"""Evidence contracts for the real Gemma image-preference comparator."""
from argparse import Namespace
from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import real_model_vision_trajectory as vision


def capture(path, backend, mutation=None):
    path.mkdir()
    required_metrics, required_inputs = vision.required_observations()
    inputs = {key: "same bytes" for key in required_inputs}
    metrics = {key: np.array([0.5], dtype=np.float32) for key in required_metrics}
    identity = {
        "backend": backend, "versions": {"trl": "0.29.1"}, "hardware": "test fixture", "task": "dpo",
        "trl_source_commit": "test source", "steps": 3, "checkpoint_config_sha256": "test checkpoint",
        "dpo_source_sha256": "test DPO", "trainer_class": "trl.DPOTrainer", "allocation": "1234",
        "physical_checks": 31, "fallback_before": 0, "fallback_after": 0,
    }
    initial = {"parameter.projection": "same weights"}
    if mutation == "allocation":
        identity["allocation"] = "5678"
    elif mutation == "missing_pixels":
        inputs.pop("policy.1.pixel_values")
    elif mutation == "missing_momentum":
        metrics.pop("policy.1.momentum")
    elif mutation == "fallback":
        identity["fallback_after"] = 1
    elif mutation == "wrong_dtype":
        metrics["policy.1.loss"] = np.array([0.5], dtype=np.float64)
    elif mutation == "initial":
        initial["parameter.projection"] = "different weights"
    elif mutation == "outside":
        metrics["policy.1.logits"] += np.float32(0.001)
    elif mutation == "pixel_hash":
        inputs["policy.1.pixel_values"] = "different bytes"
    np.savez(path / "trajectory.npz", **metrics)
    vision.write_json(path / "initial.json", initial)
    vision.write_json(path / "result.json", {
        **identity, "inputs": inputs,
        "trajectory_sha256": vision.sha256(path / "trajectory.npz"),
    })
    return path


@pytest.mark.parametrize("mutation,error", [
    ("allocation", "profile differs"),
    ("missing_pixels", "input observations"),
    ("missing_momentum", "inventory"),
    ("fallback", "zero-fallback"),
    ("wrong_dtype", "invalid tensor"),
])
def test_invalid_trajectory_reports(tmp_path, mutation, error):
    args = Namespace(reference=capture(tmp_path / "native", "native"),
                     candidate=capture(tmp_path / "jittor", "jittor", mutation),
                     output=tmp_path / "result.json")
    with pytest.raises(RuntimeError, match=error):
        vision.compare(args)


@pytest.mark.parametrize("mutation", [None, "initial", "outside", "pixel_hash"])
def test_same_state_inputs_and_original_tolerance_are_required(tmp_path, mutation):
    args = Namespace(reference=capture(tmp_path / "native", "native"),
                     candidate=capture(tmp_path / "jittor", "jittor", mutation),
                     output=tmp_path / "result.json")
    assert vision.compare(args) == int(mutation is not None)
    report = json.loads(args.output.read_text())
    assert report["status"] == ("passed" if mutation is None else "failed")
    assert report["atol"] == 1e-5 and report["rtol"] == 1e-4

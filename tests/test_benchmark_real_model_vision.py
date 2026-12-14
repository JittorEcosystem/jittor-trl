from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import benchmark_real_model_vision as benchmark


def test_summary_uses_synchronized_step_samples():
    result = benchmark.summarize([2.0, 1.0, 3.0])
    assert result["median_step_seconds"] == 2.0
    assert result["p95_step_seconds"] == 3.0
    assert result["steps_per_second"] == 0.5
    assert result["preference_sequences_per_second"] == 1.0


@pytest.mark.parametrize("values", [[], [0.0], [-1.0]])
def test_summary_rejects_invalid_samples(values):
    with pytest.raises(ValueError, match="positive"):
        benchmark.summarize(values)


def record(path, backend, median=2.0, **changes):
    payload = {
        "status": "completed", "backend": backend, "task": "dpo",
        "execution_mode": "eager",
        "warmup_steps": 1, "measured_steps": 3, "precision": "FP32; TF32 disabled",
        "scope": "same", "measurement": {
            "median_step_seconds": median,
            "measured_memory": {"peak_allocated_bytes": 100},
        },
        "identity": {"hardware": "GPU"},
    }
    if backend == "jittor":
        payload.update(fallback_before=0, fallback_after=0)
    payload.update(changes)
    path.mkdir()
    (path / "result.json").write_text(json.dumps(payload))
    return path


def test_compare_reports_speed_and_memory(tmp_path):
    output = tmp_path / "comparison.json"
    args = Namespace(
        reference=record(tmp_path / "native", "native", 2.0),
        candidate=record(tmp_path / "jittor", "jittor", 1.0), output=output,
    )
    benchmark.compare(args)
    result = json.loads(output.read_text())
    assert result["candidate_speedup"] == 2.0
    assert result["candidate_latency_change_percent"] == -50.0
    assert result["reference_execution_mode"] == "eager"
    assert result["candidate_execution_mode"] == "eager"
    assert result["acceptance"]["passed"] is True


def test_compare_applies_predeclared_l4_thresholds(tmp_path):
    output = tmp_path / "comparison.json"
    args = Namespace(
        reference=record(tmp_path / "native", "native", 1.0),
        candidate=record(
            tmp_path / "jittor", "jittor", 1.11,
            measurement={
                "median_step_seconds": 1.11,
                "measured_memory": {"peak_allocated_bytes": 106},
            },
        ),
        output=output,
    )
    benchmark.compare(args)
    acceptance = json.loads(output.read_text())["acceptance"]
    assert acceptance["max_latency_ratio"] == 1.10
    assert acceptance["max_peak_allocated_ratio"] == 1.05
    assert acceptance["latency_passed"] is False
    assert acceptance["memory_passed"] is False
    assert acceptance["passed"] is False


def test_compare_rejects_different_profiles(tmp_path):
    args = Namespace(
        reference=record(tmp_path / "native", "native"),
        candidate=record(tmp_path / "jittor", "jittor", task="mpo"),
        output=tmp_path / "comparison.json",
    )
    with pytest.raises(RuntimeError, match="configuration differs"):
        benchmark.compare(args)


def test_profile_payload_sorts_hot_operators():
    class Row:
        def __init__(self, name, device_ns):
            self.name = name
            self.device_ns = device_ns
            self.host_ns = 3
            self.wait_ns = 2
            self.calls = 1
            self.kernels = 1
            self.out_bytes = 4
            self.top_site = "site.py:1"

    class Result:
        wall_ns = 100
        host = {"python_and_graph_build": 10}
        device = {"busy": 70, "utilization": 0.7}
        device_note = None
        bound = ("device-bound", "device busy")
        truncated = False
        dropped_device_records = 0

        def op_stats(self):
            return [Row("cold", 1), Row("hot", 9)]

        def kernel_stats(self):
            return [("kernel", 2, 8, ["hot"])]

    payload = benchmark.profile_payload(Result())
    assert payload["top_operators"][0]["name"] == "hot"
    assert payload["top_kernels"][0]["device_ns"] == 8


def test_plain_training_inputs_normalizes_dict_subclass():
    class BatchFeature(dict):
        pass

    original = BatchFeature(input_ids=[1, 2])
    normalized = benchmark.plain_training_inputs(original)
    assert type(normalized) is dict
    assert normalized == original


def test_plain_training_inputs_preserves_plain_dict_and_rejects_non_mapping():
    original = {"input_ids": [1, 2]}
    assert benchmark.plain_training_inputs(original) is original
    with pytest.raises(TypeError, match="mapping"):
        benchmark.plain_training_inputs([("input_ids", [1, 2])])


def test_add_execution_mode_replaces_eager_and_composes():
    record = {"execution_mode": "eager"}
    benchmark.add_execution_mode(record, "adapter")
    assert record["execution_mode"] == "adapter"
    benchmark.add_execution_mode(record, "other")
    assert record["execution_mode"] == "adapter+other"


def test_gemma_fp32_rms_norm_fastpath_is_strictly_scoped():
    calls = []

    class Tensor:
        def __init__(self, dtype, shape=(2, 8)):
            self.dtype = dtype
            self.shape = shape

    class Functional:
        @staticmethod
        def rms_norm(value, shape, weight, eps):
            calls.append((value, shape, weight, eps))
            return "fused"

    class Torch:
        float32 = "float32"

        class nn:
            functional = Functional

    class RMSNorm:
        def forward(self, value):
            return ("original", value)

    class Modeling:
        Gemma4RMSNorm = RMSNorm

    metadata = benchmark.install_gemma_fp32_rms_norm_fastpath(Torch, Modeling)
    module = RMSNorm()
    module.with_scale = True
    module.weight = Tensor("float32", (8,))
    module.eps = 1e-6
    fp32 = Tensor("float32")
    assert module.forward(fp32) == "fused"
    assert calls == [(fp32, (8,), module.weight, 1e-6)]
    assert module.forward(Tensor("bfloat16"))[0] == "original"
    assert metadata["condition"] == "FP32 input and FP32-or-absent weight"


def test_unbounded_gemma_linear_clips_are_disabled_but_finite_ones_remain():
    class Scalar:
        def __init__(self, value):
            self.value = value

        def item(self):
            return self.value

    class Linear:
        def __init__(self, bounds):
            self.use_clipped_linears = True
            (self.input_min, self.input_max,
             self.output_min, self.output_max) = map(Scalar, bounds)

    class Modeling:
        Gemma4ClippableLinear = Linear

    unbounded = Linear((-float("inf"), float("inf"), -float("inf"), float("inf")))
    calibrated = Linear((-2.0, 2.0, -3.0, 3.0))

    class Model:
        def modules(self):
            return [self, unbounded, calibrated]

    metadata = benchmark.disable_unbounded_gemma_linear_clips(Model(), Modeling)
    assert unbounded.use_clipped_linears is False
    assert calibrated.use_clipped_linears is True
    assert metadata["disabled_modules"] == 1

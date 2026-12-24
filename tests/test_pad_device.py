"""Placement evidence must reflect actual TestPad input/output devices."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from tools._pad_device import PadDeviceObserver, validate_selection


class Tensor:
    def __init__(self, device):
        self.device = SimpleNamespace(type=device)


def make_case(device="cuda", output_device=None):
    torch = SimpleNamespace(Tensor=Tensor, tensor=lambda value: Tensor(device))
    module = SimpleNamespace(pad=lambda values: Tensor(output_device or device))
    item = SimpleNamespace(nodeid="tests/test_utils.py::TestPad::test_example", module=module)
    return torch, item


def finish(generator):
    with pytest.raises(StopIteration):
        next(generator)


def test_selection_rejects_unobserved_trainers_and_empty_selection():
    validate_selection(["tests/test_utils.py::TestPad"])
    validate_selection(["tests/test_utils.py::TestPad::test_pad_1_dim_left"])
    for nodes in ([], ["tests/test_sft_trainer.py"], ["tests/test_utils.py"]):
        with pytest.raises(ValueError, match="restricted"):
            validate_selection(nodes)


def test_pad_observer_records_actual_tensors_and_restores_functions():
    torch, item = make_case()
    original_tensor, original_pad = torch.tensor, item.module.pad
    observer = PadDeviceObserver(torch, "cuda")
    hook = observer.pytest_runtest_call(item)
    next(hook)
    x, y = torch.tensor(1), torch.tensor(2)
    result = item.module.pad([x, y])
    torch.tensor(3)
    finish(hook)
    assert result.device.type == "cuda"
    assert observer.node_devices == {item.nodeid: "cuda"}
    assert [event["kind"] for event in observer.observations[item.nodeid]] == [
        "tensor", "tensor", "pad_input", "pad_input", "pad_output", "tensor"
    ]
    assert torch.tensor is original_tensor and item.module.pad is original_pad


def test_wrong_device_cannot_produce_a_pass_and_hooks_are_restored():
    torch, item = make_case(output_device="cpu")
    original_tensor, original_pad = torch.tensor, item.module.pad
    observer = PadDeviceObserver(torch, "cuda")
    hook = observer.pytest_runtest_call(item)
    next(hook)
    x = torch.tensor(1)
    with pytest.raises(AssertionError, match="pad_output device cpu"):
        item.module.pad([x])
    hook.close()
    assert observer.node_devices == {}
    assert torch.tensor is original_tensor and item.module.pad is original_pad


def test_logical_cuda_does_not_hide_cpu_physical_storage(monkeypatch):
    class JittorTensor(Tensor):
        def sync(self):
            pass

        def location(self):
            return "cpu"

    fake_jittor = SimpleNamespace(Var=JittorTensor, core=SimpleNamespace(dispatch_context=lambda values: ("cuda",)))
    monkeypatch.setitem(sys.modules, "jittor", fake_jittor)
    torch = SimpleNamespace(Tensor=JittorTensor, tensor=lambda value: JittorTensor("cuda"))
    observer = PadDeviceObserver(torch, "cuda")
    with pytest.raises(AssertionError, match="physical location cpu"):
        observer._check(torch.tensor(1), "tensor", [])
    assert observer.node_devices == {}


def test_unobserved_pad_does_not_create_device_evidence():
    torch, item = make_case()
    observer = PadDeviceObserver(torch, "cuda")
    hook = observer.pytest_runtest_call(item)
    next(hook)
    torch.tensor(1)
    finish(hook)
    assert observer.node_devices == {}


def test_observer_runs_as_a_real_pytest_plugin(tmp_path, monkeypatch):
    torch, item = make_case()
    module = ModuleType("_pad_device_fake_backend")
    module.torch = torch
    module.pad = item.module.pad
    monkeypatch.setitem(__import__("sys").modules, module.__name__, module)
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_utils.py").write_text(
        "from _pad_device_fake_backend import torch, pad\n"
        "class TestPad:\n"
        "    def test_pad(self):\n"
        "        assert pad([torch.tensor(1)]).device.type == 'cuda'\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    observer = PadDeviceObserver(torch, "cuda")
    code = pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider", "tests/test_utils.py"], plugins=[observer])
    assert code == 0
    assert observer.node_devices == {"tests/test_utils.py::TestPad::test_pad": "cuda"}


@pytest.mark.parametrize("observed", [False, True])
def test_runner_requires_every_node_and_restores_default_device(tmp_path, monkeypatch, observed):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import run_upstream_tests as runner

    snapshot = tmp_path / "upstream" / "trl" / "tests"
    snapshot.mkdir(parents=True)
    (snapshot / "test_utils.py").write_text("# pinned source\n")
    evidence_path = tmp_path / "evidence.json"
    node = "tests/test_utils.py::TestPad::test_pad_1_dim_left"
    device_state = {"current": "cpu"}
    torch = SimpleNamespace(
        Tensor=Tensor,
        get_default_device=lambda: device_state["current"],
        set_default_device=lambda value: device_state.update(current=value),
    )

    @contextmanager
    def context(backend, device):
        yield torch, device, {"backend": backend, "device": device, "placement_scope": "parent probe only"}

    def fake_pytest(args, plugins):
        assert device_state["current"] == "cuda"
        recorder, observer = plugins
        recorder.collected = [node]
        recorder.reports = [{"nodeid": node, "when": "call", "outcome": "passed", "wasxfail": None}]
        if observed:
            observer.node_devices[node] = "cuda"
            observer.observations[node] = [{"kind": "pad_output", "device": "cuda"}]
        return 0

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "check", lambda: ({"commit": "revision", "snapshot": "trl"}, {}))
    monkeypatch.setattr(runner, "select_nodes", lambda *args: ["tests/test_utils.py::TestPad"])
    monkeypatch.setattr(runner, "outside_output", lambda path: evidence_path)
    monkeypatch.setattr(runner, "runtime_context", context)
    monkeypatch.setattr(pytest, "main", fake_pytest)
    monkeypatch.setattr(sys, "argv", ["runner", "--backend", "torch", "--device", "cuda", "--suite", "smoke", "--verify-pad-device", "--evidence", str(evidence_path)])
    assert runner.main() == (0 if observed else 1)
    record = json.loads(evidence_path.read_text())
    assert record["exit_code"] == (0 if observed else 1)
    assert "TestPad tensor factories" in record["placement_scope"]
    assert device_state["current"] == "cpu"

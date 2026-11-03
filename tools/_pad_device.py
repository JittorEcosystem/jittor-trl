"""Bounded device observation for the unmodified official TRL TestPad nodes."""
import pytest

NODE_PREFIX = "tests/test_utils.py::TestPad::"
TEST_CLASS = "tests/test_utils.py::TestPad"


def validate_selection(nodes):
    if not nodes or any(node != TEST_CLASS and not node.startswith(NODE_PREFIX) for node in nodes):
        raise ValueError("device observation is restricted to official TestPad")


class PadDeviceObserver:
    """Observe tensor construction and pad inputs/outputs for each test call.

    TestPad has no training workers. This observer is intentionally unavailable
    to any other test; it does not attest to other operations or trainer runs.
    """

    def __init__(self, torch, device):
        if device not in ("cpu", "cuda"):
            raise ValueError("TestPad observer supports only cpu and cuda")
        self.torch = torch
        self.device = device
        self.node_devices = {}
        self.observations = {}

    def _check(self, tensor, kind, events):
        if not isinstance(tensor, self.torch.Tensor):
            raise TypeError(kind + " is not a tensor of the active backend")
        actual = getattr(getattr(tensor, "device", None), "type", None)
        if actual != self.device:
            raise AssertionError("{} device {} != {}".format(kind, actual, self.device))
        events.append({"kind": kind, "device": actual})
        return tensor

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self, item):
        if not item.nodeid.startswith(NODE_PREFIX):
            raise ValueError("device observation is restricted to official TestPad")
        module = item.module
        original_pad = module.pad
        original_tensor = self.torch.tensor
        events = []

        def tensor(*args, **kwargs):
            return self._check(original_tensor(*args, **kwargs), "tensor", events)

        def pad(values, *args, **kwargs):
            if not isinstance(values, (list, tuple)) or not values:
                raise AssertionError("pad must receive a nonempty tensor sequence")
            for value in values:
                self._check(value, "pad_input", events)
            return self._check(original_pad(values, *args, **kwargs), "pad_output", events)

        self.torch.tensor = tensor
        module.pad = pad
        try:
            yield
        finally:
            module.pad = original_pad
            self.torch.tensor = original_tensor
        kinds = {event["kind"] for event in events}
        if {"tensor", "pad_input", "pad_output"}.issubset(kinds):
            self.node_devices[item.nodeid] = self.device
            self.observations[item.nodeid] = events

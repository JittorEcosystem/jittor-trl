"""Synchronous adapter state with explicit lifetime and task confinement."""
import asyncio
from contextvars import ContextVar
from threading import current_thread


def _task():
    try:
        return asyncio.current_task()
    except RuntimeError:  # No running asyncio loop.
        return None


class _Binding:
    __slots__ = ("thread", "task", "value")

    def __init__(self, value):
        self.thread = current_thread()
        self.task = _task()
        self.value = value


class CallScope:
    """Copied contexts may outlive a call or be scheduled on another task."""

    def __init__(self, name, *, default):
        self._slot = ContextVar(name, default=None)
        self._default = default

    def get(self):
        binding = self._slot.get()
        if (binding is None or binding.thread is not current_thread()
                or binding.task is not _task()):
            return self._default
        return binding.value

    def set(self, value):
        binding = _Binding(value)
        return self._slot.set(binding), binding

    def reset(self, token):
        handle, binding = token
        self._slot.reset(handle)
        # Invalidate all copies and release cached tensors and their owner.
        binding.value = binding.task = binding.thread = None

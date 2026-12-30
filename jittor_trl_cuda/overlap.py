"""Overlap one independent request with training.

For single-owner callers with a periodic prompt sequence, deterministic
tool choices and a separate frozen rollout policy only. Never prefetch results
from a live policy. Each step consumes a fresh response. No future crosses
the warmup boundary. Close this scope before shutting down the environment.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter
from threading import Lock
from math import copysign


from . import _active_counts, _count


def _same_request(left, right):
    """Compare nested request fields without Python numeric type coercion."""
    if type(left) is not type(right):
        return False
    if type(left) in (list, tuple):
        return len(left) == len(right) and all(
            _same_request(a, b) for a, b in zip(left, right)
        )
    if type(left) is dict:
        # Preserve key order too. A serialized tool definition can be part
        # of the prompt, so even equal mappings need not produce equal text.
        return len(left) == len(right) and all(
            _same_request(k, other) and _same_request(left[k], right[other])
            for k, other in zip(left, right)
        )
    if type(left) is float and left == right == 0:
        return copysign(1, left) == copysign(1, right)
    return left == right


class FixedRolloutOverlap:
    def __init__(self, bindings, key, records, *, frozen_policy, fixed_requests, warmup, steps, period, state_token):
        if frozen_policy is not True or fixed_requests is not True:
            raise ValueError("Only an independent frozen policy with fixed requests is supported")
        if type(warmup) is not int or type(steps) is not int or not 0 <= warmup < steps:
            raise ValueError("Invalid warmup or step count")
        if type(period) is not int or not 1 <= period <= warmup + 1:
            raise ValueError("The full request cycle must be observed before prefetch")
        self._specs = [None] * period
        if type(bindings) is not dict or not callable(bindings.get(key)) or not callable(state_token):
            raise ValueError("Provide an isolated binding and state reader")
        self._ns = bindings
        self._records = records
        self._token = state_token
        self.warmup = warmup
        self.steps = steps
        self.times = []
        self._pending = self._pool = None
        self._key = key
        self._busy = Lock()
        self._active = False

    def __enter__(self):
        if self._pool is not None or self._records:
            raise RuntimeError("Expected a new rollout environment")
        self._initial = deepcopy(self._token())
        self._request = self._ns[self._key]
        if getattr(self._request, "__self__", None) is not None:
            raise RuntimeError("Unexpected request owner")
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._handler = self._consume
        self._ns[self._key] = self._handler
        # The consumer may be a separate asyncio task. Collect only a scalar
        # here and publish from the owning context after successful closure.
        self._consumed = 0
        self._owner_counts = _active_counts.get()
        self._active = True
        return self

    def _check_owner(self):
        if not self._active:
            raise RuntimeError("Rollout handler is inactive")
        if self._ns.get(self._key) is not self._handler:
            raise RuntimeError("Request handler changed during training")

    async def _consume(self, *args, **kwargs):
        self._check_owner()
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("Rollout request already in progress")
        try:
            return await self._consume_one(*args, **kwargs)
        finally:
            self._busy.release()

    async def _consume_one(self, *args, **kwargs):
        if not _same_request(self._token(), self._initial):
            raise RuntimeError("Rollout state changed")
        index = len(self._records)
        if index != len(self.times) or index >= self.steps:
            raise RuntimeError("Unexpected request order")
        slot = index % len(self._specs)
        if self._specs[slot] is None:
            self._specs[slot] = deepcopy((args, kwargs))
        if not _same_request(self._specs[slot], (args, kwargs)):
            raise ValueError("Request changed during a fixed rollout")
        start = perf_counter()
        if index <= self.warmup:
            # NeMo fills nested generation options in place. Isolate the
            # request exactly as in the worker, keeping the caller's data live.
            local_args, local_kwargs = deepcopy(self._specs[slot])
            result = await self._request(*local_args, **local_kwargs)
            elapsed = perf_counter() - start
        else:
            if self._pending is None:
                raise RuntimeError("Missing request for the current step")
            result, elapsed = await asyncio.wrap_future(self._pending)
        # Revalidate synchronous warmup responses as well as prefetched ones.
        self._check_owner()
        if not _same_request(self._token(), self._initial):
            raise RuntimeError("Rollout state changed")
        if len(self._records) != index or not _same_request(self._specs[slot], (args, kwargs)):
            raise RuntimeError("Rollout input or record changed while waiting")
        if index > self.warmup:
            self._consumed += 1
            self._pending = None
        self.times.append((index, elapsed, perf_counter() - start))
        return result

    def _fetch(self, index):
        if index != len(self._records):
            raise RuntimeError("Unexpected environment record index")
        args, kwargs = deepcopy(self._specs[index % len(self._specs)])
        start = perf_counter()
        # The state may change while queued and revert before consumption.
        if not _same_request(self._token(), self._initial):
            raise RuntimeError("Rollout state changed")
        response = asyncio.run(self._request(*args, **kwargs))
        if not _same_request(self._token(), self._initial):
            raise RuntimeError("Rollout state changed")
        return response, perf_counter() - start

    def after_record(self, step):
        """Call immediately after the synchronous rollout appended a record."""
        self._check_owner()
        if (self._pending is not None or self._pool is None or step < 0
                or len(self._records) != step + 1 or len(self.times) != step + 1):
            raise RuntimeError("Unexpected rollout step")
        if self.warmup <= step < self.steps - 1:
            if not _same_request(self._token(), self._initial):
                raise RuntimeError("Rollout state changed")
            self._pending = self._pool.submit(self._fetch, step + 1)

    def __exit__(self, exc_type, exc, tb):
        owner_counts, self._owner_counts = self._owner_counts, None
        self._active = False
        self._pool.shutdown(wait=True)
        if self._ns.get(self._key) is not self._handler:
            raise RuntimeError("Request handler changed during training")
        self._ns[self._key] = self._request
        if exc_type is None and (self._pending is not None or len(self.times) != self.steps
                                 or len(self._records) != self.steps):
            raise RuntimeError("Incomplete fixed rollout")
        if exc_type is None and owner_counts is not None and _active_counts.get() is owner_counts:
            for _ in range(self._consumed):
                _count("rollout_prefetched")

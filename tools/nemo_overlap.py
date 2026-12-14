"""Overlap one fixed, independent NeMo Gym request with training.

For standalone single-process benchmarks with a periodic prompt sequence, deterministic
tool choices and a separate frozen rollout policy only. Never prefetch results
from a live policy. Each step consumes a fresh response. No future crosses
the warmup boundary. Close this scope before shutting down the environment.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from time import perf_counter


class FixedRolloutOverlap:
    def __init__(self, environment, *, frozen_policy, fixed_requests, warmup=5, steps=15, period=1):
        if frozen_policy is not True or fixed_requests is not True:
            raise ValueError("Only an independent frozen policy with fixed requests is supported")
        if type(warmup) is not int or type(steps) is not int or not 0 <= warmup < steps:
            raise ValueError("Invalid warmup or step count")
        if type(period) is not int or not 1 <= period <= warmup + 1:
            raise ValueError("The full request cycle must be observed before prefetch")
        self._specs = [None] * period
        self.env = environment
        self.warmup = warmup
        self.steps = steps
        self.times = []
        self._pending = self._pool = None
        self._key = "call_nemo_gym_agents"

    def __enter__(self):
        if self._pool is not None or self.env.records:
            raise RuntimeError("Expected a new rollout environment")
        # NemoGymRollout loads a private namespace per environment with runpy.
        self._ns = self.env.functions["nemo_gym_rollout_func"].__globals__
        self._request = self._ns[self._key]
        if getattr(self._request, "__self__", None) is not None:
            raise RuntimeError("Unexpected request owner")
        self._pool = ThreadPoolExecutor(max_workers=1)
        self._handler = self._consume
        self._ns[self._key] = self._handler
        return self

    async def _consume(self, *args, **kwargs):
        index = len(self.env.records)
        if index != len(self.times) or index >= self.steps:
            raise RuntimeError("Unexpected request order")
        slot = index % len(self._specs)
        if self._specs[slot] is None:
            self._specs[slot] = deepcopy((args, kwargs))
        if self._specs[slot] != (args, kwargs):
            raise ValueError("Request changed during a fixed rollout")
        start = perf_counter()
        if index <= self.warmup:
            result = await self._request(*args, **kwargs)
            elapsed = perf_counter() - start
        else:
            if self._pending is None:
                raise RuntimeError("Missing request for the current step")
            result, elapsed = self._pending.result()
            self._pending = None
        self.times.append((index, elapsed, perf_counter() - start))
        return result

    def _fetch(self, index):
        if index != len(self.env.records):
            raise RuntimeError("Unexpected environment record index")
        args, kwargs = deepcopy(self._specs[index % len(self._specs)])
        start = perf_counter()
        response = asyncio.run(self._request(*args, **kwargs))
        return response, perf_counter() - start

    def after_record(self, step):
        """Call immediately after the synchronous rollout appended a record."""
        if (self._pending is not None or self._pool is None or step < 0
                or len(self.env.records) != step + 1 or len(self.times) != step + 1):
            raise RuntimeError("Unexpected rollout step")
        if self.warmup <= step < self.steps - 1:
            self._pending = self._pool.submit(self._fetch, step + 1)

    def __exit__(self, exc_type, exc, tb):
        self._pool.shutdown(wait=True)
        if self._ns.get(self._key) is not self._handler:
            raise RuntimeError("Request handler changed during training")
        self._ns[self._key] = self._request
        if exc_type is None and (self._pending is not None or len(self.times) != self.steps
                                 or len(self.env.records) != self.steps):
            raise RuntimeError("Incomplete fixed rollout")

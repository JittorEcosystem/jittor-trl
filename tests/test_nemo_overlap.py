import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from nemo_overlap import FixedRolloutOverlap


def fixture():
    calls = []

    async def call(prompts):
        calls.append(prompts.copy())
        return len(calls)

    ns = {"call_nemo_gym_agents": call}
    env = SimpleNamespace(records=[], functions={"nemo_gym_rollout_func": SimpleNamespace(__globals__=ns)})
    return env, ns, calls, call


def test_order_and_boundary():
    env, ns, calls, fn = fixture()
    with FixedRolloutOverlap(env, frozen_policy=True, fixed_requests=True) as pipeline:
        for i in range(15):
            result = asyncio.run(ns["call_nemo_gym_agents"]([1, 2]))
            env.records.append(result)
            pipeline.after_record(i)
            if i < 5:
                assert len(calls) == i + 1
    assert len(pipeline.times) == len(calls) == 15
    assert env.records == list(range(1, 16))
    assert ns["call_nemo_gym_agents"] is fn


def test_three_prompt_cycle():
    env, ns, calls, fn = fixture()
    with pytest.raises(ValueError):
        FixedRolloutOverlap(env, frozen_policy=True, fixed_requests=True, period=7)
    with FixedRolloutOverlap(env, frozen_policy=True, fixed_requests=True, period=3) as pipeline:
        for i in range(15):
            env.records.append(asyncio.run(ns["call_nemo_gym_agents"]([i % 3])))
            pipeline.after_record(i)
    assert calls == [[0], [1], [2]] * 5
    assert env.records == list(range(1, 16))
    assert ns["call_nemo_gym_agents"] is fn


def test_no_live_policy_and_reject_changed_requests():
    env, ns, _, fn = fixture()
    for frozen, fixed in [(False, True), (True, False)]:
        with pytest.raises(ValueError):
            FixedRolloutOverlap(env, frozen_policy=frozen, fixed_requests=fixed)
    with pytest.raises(ValueError, match="changed"):
        with FixedRolloutOverlap(env, frozen_policy=True, fixed_requests=True, warmup=0) as p:
            env.records.append(asyncio.run(ns["call_nemo_gym_agents"]([1])))
            p.after_record(0)
            asyncio.run(ns["call_nemo_gym_agents"]([2]))
    assert ns["call_nemo_gym_agents"] is fn


def test_cleanup_on_incomplete_run_and_wrong_order():
    env, ns, _, fn = fixture()
    with pytest.raises(RuntimeError, match="Incomplete"):
        with FixedRolloutOverlap(env, frozen_policy=True, fixed_requests=True) as p:
            with pytest.raises(RuntimeError, match="Unexpected"):
                p.after_record(1)
    assert ns["call_nemo_gym_agents"] is fn

import asyncio
import pytest
from jittor_trl_cuda.overlap import FixedRolloutOverlap


def setup(**changes):
    calls=[]
    records=[]
    state=[1]
    async def request(data):
        calls.append(data)
        return len(calls),data
    ns={"request":request}
    options=dict(warmup=3,period=2,steps=9,frozen_policy=True,fixed_requests=True,state_token=lambda:state)
    options.update(changes)
    scope=FixedRolloutOverlap(ns,"request",records,**options)
    return scope,state,ns,records,calls,request


def test_fresh_ordered_responses():
    scope,state,ns,records,calls,request=setup()
    with scope:
        for i in range(9):
            result=asyncio.run(ns["request"]([i%2]))
            assert result==(i+1,[i%2])
            records.append(result)
            scope.after_record(i)
            if i<3:
                assert len(calls)==i+1
    assert ns["request"] is request
    assert len(calls)==len(scope.times)==9


@pytest.mark.parametrize("change",["token","input","step"])
def test_invalidate(change):
    scope,state,ns,records,calls,request=setup(warmup=0,period=1)
    with pytest.raises((ValueError,RuntimeError)):
        with scope:
            records.append(asyncio.run(ns["request"]([1])))
            scope.after_record(0 if change!="step" else 1)
            if change=="token":
                state[0]+=1
            asyncio.run(ns["request"]([2 if change=="input" else 1]))
    assert ns["request"] is request


@pytest.mark.parametrize("invalid",[dict(frozen_policy=False),dict(fixed_requests=False),
                                    dict(period=5),dict(state_token=None)])
def test_no_dynamic_prefetch(invalid):
    with pytest.raises(ValueError):
        setup(**invalid)


@pytest.mark.parametrize("warmup", [0, 1, 3])
def test_request_state_change_before_return(warmup):
    scope, state, ns, records, calls, _ = setup(warmup=warmup, period=1, steps=5)
    async def change(value):
        state[0] += 1
        return value
    ns["request"] = change
    with pytest.raises(RuntimeError, match="state changed"):
        with scope:
            records.append(asyncio.run(ns["request"]([3])))
            scope.after_record(0)
    assert not records and not scope.times and ns["request"] is change


def test_stale_request_after_exit():
    scope, state, ns, records, calls, request = setup(steps=2, warmup=0, period=1)
    with pytest.raises(LookupError):
        with scope:
            handler = ns["request"]
            raise LookupError
    with pytest.raises(RuntimeError, match="inactive"):
        asyncio.run(handler([0]))
    assert not calls and ns["request"] is request


def test_concurrent_requests_are_rejected_before_io():
    scope, state, ns, records, calls, _ = setup(steps=1, warmup=0, period=1)
    async def main():
        entered, resume = asyncio.Event(), asyncio.Event()
        async def wait(value):
            calls.append(value)
            entered.set()
            await resume.wait()
            return value
        ns["request"] = wait
        with scope:
            first = asyncio.create_task(ns["request"]([0]))
            await entered.wait()
            try:
                with pytest.raises(RuntimeError, match="in progress"):
                    await asyncio.wait_for(ns["request"]([0]), 0.5)
            finally:
                resume.set()
                records.append(await first)
            scope.after_record(0)
        assert calls == records == [[0]] and ns["request"] is wait
    asyncio.run(main())


@pytest.mark.parametrize("mutation", ["request", "records", "binding"])
def test_mutation_during_request(mutation):
    scope, state, ns, records, calls, _ = setup(steps=1, warmup=0, period=1)
    caller_input = [0]
    async def other(value):
        return value
    async def change(value):
        if mutation == "request":
            caller_input.append(1)
        elif mutation == "records":
            records.append(1)
        else:
            ns["request"] = other
        return value
    ns["request"] = change
    with pytest.raises(RuntimeError, match="changed"):
        with scope:
            records.append(asyncio.run(ns["request"](caller_input)))
    assert not scope.times
    assert ns["request"] is (other if mutation == "binding" else change)


def test_exception_from_prefetch_restores_handler():
    scope, state, ns, records, calls, _ = setup(steps=2, warmup=0, period=1)
    async def request(value):
        calls.append(value)
        if len(calls) > 1:
            raise LookupError("service error")
        return value
    ns["request"] = request
    with pytest.raises(LookupError, match="service error"):
        with scope:
            records.append(asyncio.run(ns["request"]([2])))
            scope.after_record(0)
            asyncio.run(ns["request"]([2]))
    assert ns["request"] is request and len(scope.times) == 1
    assert len(calls) == 2 and records == [[2]]


def test_nested_request_defaults_do_not_leak_across_warmup():
    scope, state, ns, records, calls, _ = setup(steps=6, warmup=2, period=2)
    async def request(item, *, options):
        body = item.copy()
        params = body["responses_create_params"]
        assert "temperature" not in params
        params.setdefault("max_output_tokens", 8)
        params["temperature"] = options["temperature"]
        calls.append(body)
        return len(calls), body
    ns["request"] = request
    items = [{"responses_create_params": {"input": [i]}} for i in (0,1)]
    with scope:
        for i in range(6):
            result = asyncio.run(ns["request"](items[i%2], options={"temperature": 0.1}))
            records.append(result)
            scope.after_record(i)
    assert items == [{"responses_create_params": {"input": [i]}} for i in (0,1)]
    assert [i for i,_ in records] == list(range(1,7))
    assert [v["responses_create_params"]["input"] for _,v in records] == [[0],[1]]*3
    assert all(v["responses_create_params"]["temperature"] == 0.1 for _,v in records)
    assert all(elapsed >= 0 and wait >= 0 for _,elapsed,wait in scope.times)


@pytest.mark.parametrize("before,after", [
    (1, True), (False, 0), (1, 1.0), (0.0, -0.0),
    ({1: "x"}, {True: "x"}), ({"a": 1, "b": 2}, {"b": 2, "a": 1}),
])
def test_prefetch_rejects_changed_wire_values(before, after):
    scope, _, ns, records, _, original = setup(warmup=0, steps=2, period=1)
    with pytest.raises(ValueError, match="Request changed"):
        with scope:
            records.append(asyncio.run(ns["request"]([{"tool": before}])))
            scope.after_record(0)
            asyncio.run(ns["request"]([{"tool": after}]))
    assert len(records) == len(scope.times) == 1
    assert ns["request"] is original


def test_prefetch_rejects_state_token_type_change():
    scope, state, ns, records, _, original = setup(warmup=0, steps=2, period=1)
    with pytest.raises(RuntimeError, match="Rollout state changed"):
        with scope:
            records.append(asyncio.run(ns["request"]("same")))
            scope.after_record(0)
            state[0] = True
            asyncio.run(ns["request"]("same"))
    assert len(records) == len(scope.times) == 1
    assert ns["request"] is original


def test_prefetch_accounted_by_owner_only():
    from jittor_trl_cuda import count_calls
    scope, _, ns, records, _, _ = setup()
    async def consume(i):
        with count_calls() as child:
            answer = await ns["request"]([i % 2])
        assert not child
        return answer
    with count_calls() as counts:
        with scope:
            for i in range(9):
                records.append(asyncio.run(consume(i)))
                scope.after_record(i)
        assert counts == {"rollout_prefetched": 5}


def test_prefetch_not_counted_if_pending_when_aborted():
    from jittor_trl_cuda import count_calls
    scope, _, ns, records, _, _ = setup(warmup=0, period=1)
    with count_calls() as counts:
        with pytest.raises(RuntimeError, match="stop"):
            with scope:
                records.append(asyncio.run(ns["request"]([0])))
                scope.after_record(0)
                raise RuntimeError("stop")
        assert not counts


def test_prefetch_after_owner_exits_is_not_attributed_to_child():
    from jittor_trl_cuda import count_calls
    scope, _, ns, records, _, _ = setup(steps=2, period=1, warmup=0)
    with scope:
        for i in range(2):
            with count_calls() as inner:
                records.append(asyncio.run(ns["request"]([0])))
                scope.after_record(i)
            assert not inner


def test_sync_collector_with_async_consumption():
    from jittor_trl_cuda import count_calls
    scope, _, ns, records, _, _ = setup(warmup=5, period=3, steps=15)
    with count_calls() as owner:
        with scope:
            for i in range(15):
                records.append(asyncio.run(ns["request"]([i % 3])))
                scope.after_record(i)
        assert owner == {"rollout_prefetched": 9}
    assert len(records) == len(scope.times) == 15


@pytest.mark.parametrize("when", ["queued", "in_flight"])
def test_worker_rejects_transient_rollout_state(when):
    from concurrent.futures import wait
    from threading import Event

    scope, state, ns, records, calls, original = setup(steps=2, period=1, warmup=0)
    release = Event()

    async def request(data):
        result = await original(data)
        if when == "in_flight" and len(calls) == 2:
            state[0] = 2
        return result

    ns["request"] = request
    with pytest.raises(RuntimeError, match="Rollout state changed"):
        with scope:
            records.append(asyncio.run(ns["request"]([0])))
            if when == "queued":
                scope._pool.submit(release.wait, 5)
            try:
                scope.after_record(0)
                if when == "queued":
                    state[0] = 2
            finally:
                release.set()
            assert not wait([scope._pending], timeout=5).not_done
            state[0] = 1
            asyncio.run(ns["request"]([0]))
    assert ns["request"] is request
    assert len(calls) == (1 if when == "queued" else 2)
    assert len(records) == len(scope.times) == 1
    assert scope._consumed == 0

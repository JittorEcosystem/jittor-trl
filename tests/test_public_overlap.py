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

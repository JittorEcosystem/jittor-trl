"""Synchronized warmup and latency accounting; no backend imports."""
import statistics
import time

def measure(step, sync, warmup, iterations):
    if warmup<0 or iterations<1:
        raise ValueError('warmup >= 0 and iterations >= 1 are required')
    for _ in range(warmup):
        result=step()
        sync()
        del result
    times=[]
    for _ in range(iterations):
        sync()
        start=time.perf_counter()
        result=step()
        sync()
        del result
        times.append(time.perf_counter()-start)
    ordered=sorted(times)
    return dict(iterations=iterations,warmup=warmup,latency_seconds=times,
                median_seconds=statistics.median(times),p95_seconds=ordered[min(len(ordered)-1,int(.95*len(ordered)))],
                total_seconds=sum(times))

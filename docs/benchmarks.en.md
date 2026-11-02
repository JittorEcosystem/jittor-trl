# Benchmarks

[中文](benchmarks.md)

Measure original TRL utilities: log-probs (selective_log_softmax), entropy (entropy_from_logits), and pad (batch padding). Algorithms are not replaced. These are not SFT/DPO/GRPO training throughput measurements.

```bash
python tools/benchmark.py --backend jittor --device cpu --task log-probs \
  --batch-size 2 --sequence-length 128 --vocab-size 4096 \
  --warmup 3 --iterations 10 --output "$STATE/log-probs-candidate.json"
```

Use an independent native reference environment with --backend torch and a new output path. Results record versions, installed sources, device/hardware, seed, shapes, warmup, individual latencies and positions/s. Loading, input creation, cold start, backward and peak memory are excluded. Jittor CPU also synchronizes; outputs stay alive through synchronization. Device/fallback failures cannot produce successful timing results. FP32 is used; only CPU/CUDA execution is implemented, without silent fallback.

Raw JSON stays outside the checkout and does not automatically promote [support](support.en.md).

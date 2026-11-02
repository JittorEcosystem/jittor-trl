# 测速

[English](benchmarks.en.md)

测量 TRL 原始常用算子的执行时延：`log-probs`（selective_log_softmax）、`entropy`（entropy_from_logits）、`pad`（批次padding）。

```bash
python tools/benchmark.py --backend jittor --device cpu --task log-probs \
  --batch-size 2 --sequence-length 128 --vocab-size 4096 \
  --warmup 3 --iterations 10 --output "$STATE/log-probs-candidate.json"
```

原生参考使用独立环境、`--backend torch` 和新输出路径。记录版本、安装源码、设备/硬件、seed、尺寸、预热、逐次时延与 positions/s；不测加载、输入创建、冷启动、反向或峰值显存。CPU Jittor 也同步，输出保持存活到同步完成；可用执行器采用 FP32，设备为 CPU 或 CUDA。

原始 JSON 写入仓库外的输出目录。

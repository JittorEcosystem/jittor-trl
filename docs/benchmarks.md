# 测速

[English](benchmarks.en.md)

选择 TRL 原始常用算子：`log-probs`（selective_log_softmax）、`entropy`（entropy_from_logits）、`pad`（批次padding）。不替换算法，不称为 SFT/DPO/GRPO 训练吞吐。

```bash
python tools/benchmark.py --backend jittor --device cpu --task log-probs \
  --batch-size 2 --sequence-length 128 --vocab-size 4096 \
  --warmup 3 --iterations 10 --output "$STATE/log-probs-candidate.json"
```

原生参考使用独立环境、`--backend torch` 和新输出路径。记录版本、安装源码、设备/硬件、seed、尺寸、预热、逐次时延与 positions/s；不测加载、输入创建、冷启动、反向或峰值显存。CPU Jittor 也同步，输出保持存活到同步完成；设备或回退检查失败不产出成功时延。默认 FP32；只支持 CPU/CUDA 执行，不静默降级。

原始 JSON 写仓外，结果不自动提升[支持状态](support.md)。

# Ascend 真实模型 L3 验收

[English](ascend-real-model-l3.en.md)

在昇腾 910B3 和 CANN 9.1.0 上，三个公开 checkpoint 各有 19 个代表训练配置完成 L3 三步验收。每组由原生 PyTorch 和 Jittor 在同一物理卡上分别执行。训练使用 TRL 0.29.1、FP32、`atol=1e-5` 和 `rtol=1e-4`。

| Checkpoint | 三步训练通过 | 保留的基线 | 总覆盖 |
|---|---:|---:|---:|
| Qwen3.5-2B | 19/19 | 3 | 22/22 |
| Gemma 4 E2B Instruct | 19/19 | 3 | 22/22 |
| SmolVLM2 2.2B Instruct | 19/19 | 3 | 22/22 |

57 个训练配置对照首步梯度和三步的 loss、输出、参数、SGD 动量及用例适用的指标，候选端均为零回退。OpenEnv 使用真实 Catch 回合。NeMo Gym 使用真实天气工具与奖励验证器，由冻结的 Qwen3-0.6B 服务提供工具和非工具轨迹。两类环境均核对了两端的轨迹哈希。每个模型另外沿用单测、数据准备、配对评审推理三个 [L2 基线](ascend-real-model-validation.md)。

## 运行条件

结果来自多版隔离候选。部分配置使用显式 ACL 转置的 Linear 权重梯度计算，或为 FP32 确定性路径对齐派生缓冲区。PPO 固定 NumPy minibatch 顺序。Gemma 的显存适配包括按配置暂存冻结参考和 SGD 动量、对同一个 loss 分组求梯度，以及 PPO 将大参数的 SGD 更新切成最多 64 MiB 的块。适用的候选和同卡基准见[逐项记录](../support/ascend-real-model-l3.json)。

证据范围为固定或受约束的文本小批次和上游 Trainer API。矩阵聚合了已通过的独立运行。全量数据训练收敛、吞吐、多模态输入、随机采样、默认依赖组合及 checkpoint 保存和恢复均无本轮验收记录。配套候选与源报告在仓库外供审阅，详细的设备身份和运行参数需要在标准 harness 重跑时补录后再导入生成支持表。

# TRL 0.29.1 真实模型实验验证

[English](real-model-validation.en.md)

昇腾 910B3 和 CANN 9.1.0 的实测见 [Ascend L2 验收](ascend-real-model-validation.md)。

本验证配置使用 Transformers **5.9.0**、原生 PyTorch **2.8.0+cu128** 和 RTX 4090 上的 Jittor Torch 兼容前端。项目默认的 [compatibility.json](../compatibility.json) 固定 Transformers 4.56.2。通用 CUDA 和 Torch 算子修复归属 [Jittor 配套 PR](https://github.com/Jittor/jittor/pull/18125) 或相应算子改动。部分实验还依赖隔离的 Jittor 或 Transformers 适配器候选。

## 验证覆盖

2026 年 11 月 16 日，三模型代表配置通过 **66/66**。其中 57 格为真实模型单步训练，9 格为单测、数据准备或输出评估工作流。P 表示在本轮记录的配置下通过，W 表示工作流通过，单测证据由三模型共享。

| 任务 | Qwen3.5-2B | Gemma 4 E2B Instruct | SmolVLM2-2.2B Instruct |
|---|---|---|---|
| 单测 | W | W | W |
| 监督微调 SFT | P | P | P |
| DPO | P | P | P |
| GRPO | P | P | P |
| 奖励模型训练 | P | P | P |
| PPO | P | P | P |
| GKD | P | P | P |
| 训练数据准备 | W | W | W |
| KTO | P | P | P |
| RLOO | P | P | P |
| 在线 DPO | P | P | P |
| GSPO | P | P | P |
| PRM | P | P | P |
| BCO | P | P | P |
| CPO | P | P | P |
| ORPO | P | P | P |
| MPO | P | P | P |
| Nash-MD | P | P | P |
| XPO | P | P | P |
| 模型输出评估 | W | W | W |
| OpenEnv | P | P | P |
| NeMo Gym | P | P | P |

对照固定同一模型权重、实际输入和物理 GPU。训练使用 FP32，禁用 TF32，容差为 `atol=1e-5, rtol=1e-4`。收尾六项的结果和配置见下表。部分作业在验证脚本里启用了隔离候选。项目正式支持表仍登记正式采集器接收的结果。

| 用例 | Slurm 作业 | 每节点 GPU | 对照结果 |
|---|---:|---:|---|
| Gemma image SFT | 186973 | 1 | [gemma-sft.json](evidence/trl-l2-20261116/gemma-sft.json) |
| Qwen OpenEnv | 186986 | 1 | [qwen-openenv.json](evidence/trl-l2-20261116/qwen-openenv.json) |
| Qwen image DPO | 186989 | 1 | [qwen-dpo.json](evidence/trl-l2-20261116/qwen-dpo.json) |
| Qwen image MPO | 186989 | 1 | [qwen-mpo.json](evidence/trl-l2-20261116/qwen-mpo.json) |
| Gemma NeMo Gym | 187001 | 2 | [gemma-nemo.json](evidence/trl-l2-20261116/gemma-nemo.json) |
| Qwen NeMo Gym | 187004 | 2 | [qwen-nemo.json](evidence/trl-l2-20261116/qwen-nemo.json) |

这轮测试使用的 Jittor 核心工作树已有一个可审查的提交。该提交保留验证工作树中的通用修改。Qwen 的投影与分段累计候选，以及 Gemma 的显存运行方案，仍需接入可复现的入口。默认依赖保持原有固定版本。 [Jittor 核心快照](https://github.com/osiaex/jittor/commit/da5686d27c19dd609a233b9a5153ceda5ba928b9)

## 复现随附用例

准备相互独立的原生和 Jittor 环境，使用上述实验版本、仓库锁定的 TRL 0.29.1 源码以及本地模型目录。在候选环境中启用 Torch 兼容前端，安装适配该实验运行时的 Jittor Transformers 适配器，并让此工作树可作为 `jittor_trl` 导入。CUDA 对照两端顺序使用同一物理卡。

CPU 入口使用 20 条合成记录验证官方 UltraFeedback 转换和三个 tokenizer。CUDA 入口复现 SmolVLM2 的文本奖励训练和过程奖励训练，只更新分类头，对照初始张量、输入、logits、loss 和梯度。其余表中 GPU 结果使用各自的实验采集器或隔离候选。

```bash
# Select the interpreters of the two prepared environments.
TORCH_PY=/path/to/native/bin/python
JITTOR_PY=/path/to/candidate/bin/python
QWEN=/path/to/Qwen3.5-2B
GEMMA=/path/to/gemma-4-E2B-it
SMOL=/path/to/SmolVLM2-2.2B-Instruct
OUT=$(mktemp -d)

"$TORCH_PY" -B tools/real_model_data.py native "$QWEN" "$GEMMA" "$SMOL" "$OUT/data-native.json"
"$JITTOR_PY" -B tools/real_model_data.py jittor "$QWEN" "$GEMMA" "$SMOL" "$OUT/data-jittor.json"
"$TORCH_PY" -B tools/real_model_data.py compare "$OUT/data-native.json" "$OUT/data-jittor.json"

for task in reward prm; do
    mkdir -p "$OUT/$task/native" "$OUT/$task/jittor"
    CUDA_VISIBLE_DEVICES=0 "$TORCH_PY" -B tools/real_model_classification.py native "$task" "$SMOL" "$OUT/$task/native/step.npz"
    CUDA_VISIBLE_DEVICES=0 "$JITTOR_PY" -B tools/real_model_classification.py jittor "$task" "$SMOL" "$OUT/$task/jittor/step.npz"
    "$TORCH_PY" -B tools/real_model_classification.py compare "$task" "$OUT/$task/native/step.npz" "$OUT/$task/jittor/step.npz"
done
```

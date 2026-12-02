# TRL 0.29.1 真实模型实验验证

[English](real-model-validation.en.md)

昇腾 910B3 和 CANN 9.1.0 的实测见 [Ascend L2 验收](ascend-real-model-validation.md)及 [Ascend L3 训练验收](ascend-real-model-l3.md)。

本验证配置使用 Transformers **5.9.0**、原生 PyTorch **2.8.0+cu128** 和 RTX 4090 上的 Jittor Torch 兼容前端。项目默认的 [compatibility.json](../compatibility.json) 固定 Transformers 4.56.2。通用 CUDA 和 Torch 算子修复归属 [Jittor 配套 PR](https://github.com/Jittor/jittor/pull/18125) 或相应算子改动。部分实验还依赖隔离的 Jittor 或 Transformers 适配器候选。

## 当前覆盖

- **B**：代表训练配置在实验基线上达到 FP32 单步数值门槛。
- **C**：代表配置依靠隔离运行时候选达到同一门槛。
- **W**：代表工作流通过。单测证据由三个模型共享。
- **—**：选定配置仍有未通过的检查。

| 任务 | Qwen3.5-2B | Gemma 4 E2B Instruct | SmolVLM2-2.2B Instruct |
|---|---|---|---|
| 单测 | W | W | W |
| 监督微调 SFT | — | — | — |
| DPO | — | — | — |
| GRPO | — | B | C |
| 奖励模型训练 | C | — | B |
| PPO | — | C | C |
| GKD | — | — | C |
| 训练数据准备 | W | W | W |
| KTO | — | — | C |
| RLOO | B | C | C |
| 在线 DPO | B | B | C |
| GSPO | — | C | C |
| PRM | B | B | B |
| BCO | — | — | C |
| CPO | — | — | C |
| ORPO | — | — | C |
| MPO | — | — | — |
| Nash-MD | B | — | C |
| XPO | B | — | C |
| 模型输出评估 | W | W | W |
| OpenEnv | — | — | C |
| NeMo Gym | — | — | C |

共 37 格达到本轮门槛，29 格待完成。28 个训练组合中，10 个使用实验基线，18 个使用隔离候选。上述结果单独记录在这里，正式状态见项目生成的[支持矩阵](support.md)。多步训练轨迹、性能和其他设备另行验收。

训练对照使用相同的固定样本和同一物理 GPU，FP32 下关闭 TF32，容差为 `atol=1e-5`、`rtol=1e-4`。样本包括简单算术偏好对、合成色块图片、固定奖励或受限生成，以及实际 Catch 和天气工具交互。修正 K 矩阵布局后，SmolVLM2 PPO 的生成、策略和参考 logits 逐位一致。SmolVLM2 OpenEnv 和 NeMo Gym 的交互轨迹及训练对照也通过。SmolVLM2 的图文 SFT、DPO 和 MPO 仍待完成。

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

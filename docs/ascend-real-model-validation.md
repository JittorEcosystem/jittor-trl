# Ascend 真实模型 L2 验收

[English](ascend-real-model-validation.en.md)

选定配置在 **华为昇腾 910B3 和 CANN 9.1.0** 上通过。参考端使用同一物理卡上的原生 PyTorch 与 torch_npu，候选端使用 Jittor 的 Torch 兼容层。两端使用同一 checkpoint 和批次。比较使用 TRL 0.29.1、FP32、`atol=1e-5` 和 `rtol=1e-4`。训练用例比较输出、loss 和相关梯度，同时检查梯度的零值、缺失和非有限值。

| Checkpoint | 代表配置 L2 结果 |
|---|---:|
| Qwen3.5-2B | 22/22 |
| Gemma 4 E2B Instruct | 22/22 |
| SmolVLM2 2.2B Instruct | 22/22 |

[逐项记录](../support/ascend-real-model-l2.json)保留 checkpoint 版本、实测运行时来源和已报告的张量数。66 格包括三个模型共用的 TestPad 和数据准备检查，以及各模型的配对评审推理和单批训练对拍。TestPad 在 Ascend 上运行 9 个上游节点，UltraFeedback 使用共用的 20 条 CPU 测试数据。

训练对拍使用文本批次。NeMo Gym 通过冻结的 Qwen3.5-2B 服务生成真实的工具和非工具轨迹，Gemma 和 SmolVLM2 用各自的分词器处理同一轨迹文本。Gemma NeMo Gym 的 2,969 项张量检查通过，后端回退为零，候选端和参考端的轨迹哈希一致。Gemma Nash-MD 使用最后一个 token 的分数生成。Gemma PPO 将同一个 loss 的梯度按互不重叠的参数组计算，以适应单卡显存。

证据来自多个候选版本。最后一次注意力布局修复后，三个模型的 NeMo Gym 和 Gemma 的 GRPO、GSPO 均复跑通过。[Ascend 核心源码](https://github.com/osiaex/jittor/tree/05586a44dcb2666dec3594672327bf077bb781dd)将实测代码整理到记录的 `2.0-refactor` 基线上。默认安装采用现有依赖配置。完整多步轨迹、图片与视频训练、性能均有各自的验收标准。

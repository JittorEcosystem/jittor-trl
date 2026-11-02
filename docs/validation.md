# 验证记录

[中文](validation.md) · [English](validation.en.md)

每项选择可运行的代表配置，不要求跑完所有脚本。未选变体保持未验证；host 检查和原生参考运行不授予 Jittor 设备支持。

[验收与复现](testing.md#acceptance-criteria) · [执行摘要](#execution-results) · [模板约定](../support/README.md#validation-template)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="bco"></a>

## 二元分类偏好优化（BCO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="cpo"></a>

## 对比偏好优化（CPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="dpo"></a>

## 直接偏好优化（DPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="env"></a>

## 运行环境检查

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-datasets"></a>

## 训练数据准备

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-evals"></a>

## 模型输出评估

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-nemo-gym"></a>

## NeMo Gym 环境训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-openenv"></a>

## OpenEnv 环境训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-ppo"></a>

## 近端策略优化（PPO）

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="gkd"></a>

## 广义知识蒸馏（GKD）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="grpo"></a>

## 组相对策略优化（GRPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/grpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="gspo"></a>

## 组序列策略优化（GSPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="kto"></a>

## Kahneman–Tversky 偏好优化（KTO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/kto.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="mpo-vlm"></a>

## 多模态混合偏好优化（MPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="nash-md"></a>

## Nash-MD 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="online-dpo"></a>

## 在线直接偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="orpo"></a>

## 优势比偏好优化（ORPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="prm"></a>

## 过程奖励模型训练

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="reward"></a>

## 奖励模型训练

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/reward.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="rloo"></a>

## 留一基线策略优化（RLOO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/rloo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="sft"></a>

## 监督微调（SFT）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/sft.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="vllm-serve"></a>

## vLLM 推理服务

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="xpo"></a>

## 探索偏好优化（XPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="execution-results"></a>

## 执行摘要

| 记录 | 通过 | 失败 | 跳过 | 范围 |
|---|---|---|---|---|
| Host | 61 | 0 | 0 | 仅工具与 fixture 契约 |
| 原生 PyTorch 参考 | 9 | 未记录 | 未记录 | 仅参考，不授予候选端支持 |

Jittor 官方执行记录：0 份。

<a id="native-reference"></a>

### 原生参考

设备：x86_64; cpu

版本：trl: 0.29.1; torch: 2.11.0+cpu; transformers: 4.56.2; accelerate: 1.10.1; datasets: 5.0.1; numpy: 2.2.6

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 9 | 未记录 | 未记录 | 未记录 |

| 官方测试 | 选定节点数 |
|---|---|
| [tests/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | 9 |

复现方式见[测试说明](testing.md)。机器记录和仓外产物摘要供维护者核查，见[维护说明](../support/README.md)。

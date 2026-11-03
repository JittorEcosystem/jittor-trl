# 验证记录

[中文](validation.md) · [English](validation.en.md)

单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。

各任务的选定配置、设备结果和执行证据。

[验收与复现](testing.md#acceptance-criteria) · [执行摘要](#execution-results) · [模板约定](../support/README.md#validation-template)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未选配置 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts"></a>

## 偏好优化、蒸馏与微调训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts)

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

<a id="examples-notebooks"></a>

## 微调与强化学习 Notebook

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/notebooks)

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

<a id="examples-scripts-openenv"></a>

## OpenEnv 环境训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv)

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

<a id="execution-results"></a>

## 执行摘要

| 记录 | 通过 | 失败 | 跳过 | 范围 |
|---|---|---|---|---|
| Host | 61 | 0 | 0 | 工具与 fixture 契约 |
| 原生 PyTorch 参考 | 9 | 未记录 | 未记录 | 原生 CPU 基线 |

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

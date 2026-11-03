# 验证记录

[中文](validation.md) · [English](validation.en.md)

单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。

各任务的选定配置、设备结果和执行证据。

[验收与复现](testing.md#acceptance-criteria) · [执行摘要](#execution-results) · [模板约定](../support/README.md#validation-template)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-official-test-tests-test-utils-py-cuda) | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| test_utils — tests/test_utils.py / cuda | tests/test_utils.py::TestPad::test_pad_1_dim_left, tests/test_utils.py::TestPad::test_pad_1_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_left, tests/test_utils.py::TestPad::test_pad_2_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_right_multidim, tests/test_utils.py::TestPad::test_pad_to_multiple_of_1, tests/test_utils.py::TestPad::test_pad_to_multiple_of_2, tests/test_utils.py::TestPad::test_pad_to_multiple_of_no_extra_padding, tests/test_utils.py::TestPad::test_pad_to_multiple_of_side_left | 部分验证; 未记录 |


<a id="examples-scripts-sft-gemma3-py"></a>

## 监督微调（SFT）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-dpo-vlm-py"></a>

## 直接偏好优化（DPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-grpo-agent-py"></a>

## 组相对策略优化（GRPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-reward-modeling-py"></a>

## 奖励模型训练

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-ppo"></a>

## 近端策略优化（PPO）

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-gkd-py"></a>

## 广义知识蒸馏（GKD）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-datasets"></a>

## 训练数据准备

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-kto-py"></a>

## KTO 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-rloo-py"></a>

## 留一法策略优化（RLOO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-online-dpo-py"></a>

## 在线 DPO 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-gspo-py"></a>

## 组序列策略优化（GSPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-prm-py"></a>

## 过程奖励模型训练

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-bco-py"></a>

## BCO 二元分类优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-cpo-py"></a>

## CPO 对比偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-orpo-py"></a>

## ORPO 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-mpo-vlm-py"></a>

## 多模态混合偏好优化（MPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-nash-md-py"></a>

## Nash-MD 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-xpo-py"></a>

## 探索式偏好优化（XPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-evals"></a>

## 模型输出评估

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-openenv"></a>

## OpenEnv 环境训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="examples-scripts-nemo-gym"></a>

## NeMo Gym 环境训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未选配置 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未选配置 |
| Ascend | 尚未登记配置 | 未验证 | — | 未选配置 |

<a id="execution-results"></a>

## 执行摘要

| 记录 | 通过 | 失败 | 跳过 | 范围 |
|---|---|---|---|---|
| Host | 61 | 0 | 0 | 工具与 fixture 契约 |
| 原生 PyTorch 参考 | 9 | 未记录 | 未记录 | 原生 CPU 基线 |

Jittor 官方执行记录：1 份。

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

<a id="execution-official-test-tests-test-utils-py-cuda"></a>

### 候选端执行

设备：NVIDIA GeForce RTX 4090; cuda

版本：trl: 0.29.1; torch: 2.0.2; transformers: 4.56.2; accelerate: 1.10.1; datasets: 5.0.1; numpy: 2.2.6; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-trl: 2.0.0.dev1

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 未记录 | 未记录 | 未记录 | 0 |

| 官方测试 | 选定节点数 |
|---|---|
| [tests/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | 9 |

复现方式见[测试说明](testing.md)。机器记录和仓外产物摘要供维护者核查，见[维护说明](../support/README.md)。

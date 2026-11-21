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
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-official-test-tests-test-utils-py-ascend) | 未选配置 |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| test_utils — tests/test_utils.py / cuda | tests/test_utils.py::TestPad::test_pad_1_dim_left, tests/test_utils.py::TestPad::test_pad_1_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_left, tests/test_utils.py::TestPad::test_pad_2_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_right_multidim, tests/test_utils.py::TestPad::test_pad_to_multiple_of_1, tests/test_utils.py::TestPad::test_pad_to_multiple_of_2, tests/test_utils.py::TestPad::test_pad_to_multiple_of_no_extra_padding, tests/test_utils.py::TestPad::test_pad_to_multiple_of_side_left | 部分验证; 未记录 |
| test_utils — tests/test_utils.py / ascend | tests/test_utils.py::TestPad::test_pad_1_dim_left, tests/test_utils.py::TestPad::test_pad_1_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_left, tests/test_utils.py::TestPad::test_pad_2_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_right_multidim, tests/test_utils.py::TestPad::test_pad_to_multiple_of_1, tests/test_utils.py::TestPad::test_pad_to_multiple_of_2, tests/test_utils.py::TestPad::test_pad_to_multiple_of_no_extra_padding, tests/test_utils.py::TestPad::test_pad_to_multiple_of_side_left | 部分验证; 未记录 |


<a id="examples-scripts-sft-gemma3-py"></a>

## 监督微调（SFT）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 个配置 | 部分验证 | [执行结果](#execution-trainer-api-sft-cuda)<br>[执行结果](#execution-trainer-api-sft-vlm-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration., tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration., tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 2 个配置 | 部分验证 | [执行结果](#execution-trainer-api-sft-ascend)<br>[执行结果](#execution-trainer-api-sft-vlm-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration., tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| sft_gemma3 — examples/scripts/sft_gemma3.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| sft_vlm — examples/scripts/sft_vlm.py / cuda | 未记录 | 部分验证; tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| sft_gemma3 — examples/scripts/sft_gemma3.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| sft_vlm — examples/scripts/sft_vlm.py / ascend | 未记录 | 部分验证; tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-dpo-vlm-py"></a>

## 直接偏好优化（DPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-dpo-vlm-cuda) | tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-dpo-vlm-ascend) | tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| dpo_vlm — examples/scripts/dpo_vlm.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| dpo_vlm — examples/scripts/dpo_vlm.py / ascend | 未记录 | 部分验证; tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-grpo-agent-py"></a>

## 组相对策略优化（GRPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-grpo-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-grpo-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| grpo_agent — examples/scripts/grpo_agent.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| grpo_agent — examples/scripts/grpo_agent.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-reward-modeling-py"></a>

## 奖励模型训练

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-reward-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-reward-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| reward_modeling — examples/scripts/reward_modeling.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| reward_modeling — examples/scripts/reward_modeling.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-ppo"></a>

## 近端策略优化（PPO）

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-ppo-cuda) | tiny Qwen3 PPO actor and value model, FP32, one Ascend 910B3, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3 PPO actor and value model, FP32, one Ascend 910B3, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-ppo-ascend) | tiny Qwen3 PPO actor and value model, FP32, one Ascend 910B3, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| ppo — examples/scripts/ppo/ppo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3 PPO actor and value model, FP32, one Ascend 910B3, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| ppo — examples/scripts/ppo/ppo.py / ascend | 未记录 | 部分验证; tiny Qwen3 PPO actor and value model, FP32, one Ascend 910B3, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-gkd-py"></a>

## 广义知识蒸馏（GKD）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-gkd-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-gkd-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| gkd — examples/scripts/gkd.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| gkd — examples/scripts/gkd.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-datasets"></a>

## 训练数据准备

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 1 个配置 | 部分验证 | [执行结果](#execution-workflow-examples-datasets-ultrafeedback-py-cpu) | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |
| Ascend | 尚未登记配置 | 未验证 | — | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| ultrafeedback — examples/datasets/ultrafeedback.py / cpu | scope: Original UltraFeedback transformation, offline 20-row boundary fixture; no Hub publication; target: exact data assertions | 部分验证; Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |


<a id="examples-scripts-kto-py"></a>

## KTO 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-kto-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-kto-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| kto — examples/scripts/kto.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| kto — examples/scripts/kto.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-rloo-py"></a>

## 留一法策略优化（RLOO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-rloo-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-rloo-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| rloo — examples/scripts/rloo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| rloo — examples/scripts/rloo.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-online-dpo-py"></a>

## 在线 DPO 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-online-dpo-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-online-dpo-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| online_dpo — examples/scripts/online_dpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| online_dpo — examples/scripts/online_dpo.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-gspo-py"></a>

## 组序列策略优化（GSPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-gspo-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-gspo-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| gspo — examples/scripts/gspo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| gspo — examples/scripts/gspo.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-prm-py"></a>

## 过程奖励模型训练

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-prm-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-prm-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| prm — examples/scripts/prm.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| prm — examples/scripts/prm.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-bco-py"></a>

## BCO 二元分类优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-bco-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-bco-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| bco — examples/scripts/bco.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| bco — examples/scripts/bco.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-cpo-py"></a>

## CPO 对比偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-cpo-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-cpo-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| cpo — examples/scripts/cpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| cpo — examples/scripts/cpo.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-orpo-py"></a>

## ORPO 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-orpo-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-orpo-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| orpo — examples/scripts/orpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| orpo — examples/scripts/orpo.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-mpo-vlm-py"></a>

## 多模态混合偏好优化（MPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-mpo-cuda) | tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-mpo-ascend) | tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| mpo_vlm — examples/scripts/mpo_vlm.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| mpo_vlm — examples/scripts/mpo_vlm.py / ascend | 未记录 | 部分验证; tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-nash-md-py"></a>

## Nash-MD 偏好优化

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-nash-md-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-nash-md-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| nash_md — examples/scripts/nash_md.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| nash_md — examples/scripts/nash_md.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-xpo-py"></a>

## 探索式偏好优化（XPO）

[官方示例](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-xpo-cuda) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-xpo-ascend) | tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| xpo — examples/scripts/xpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| xpo — examples/scripts/xpo.py / ascend | 未记录 | 部分验证; tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-evals"></a>

## 模型输出评估

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 1 个配置 | 部分验证 | [执行结果](#execution-workflow-examples-scripts-evals-judge-tldr-py-cpu) | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| NVIDIA / CUDA | 1 个配置 | 未验证 | — | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| Ascend | 尚未登记配置 | 未验证 | — | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| judge_tldr — examples/scripts/evals/judge_tldr.py / cpu | 未记录 | 部分验证; Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| judge_tldr — examples/scripts/evals/judge_tldr.py / cuda | scope: Original vLLM generation plus real pairwise judge service; no synthetic judge acceptance; target: end-to-end evaluation | 未验证; Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |


<a id="examples-scripts-openenv"></a>

## OpenEnv 环境训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 个配置 | 部分验证 | [执行结果](#execution-trainer-api-openenv-cuda) | tiny Qwen3 FP32 GRPO, one Ascend 910B3, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim. Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random Ascend policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | tiny Qwen3 FP32 GRPO, one Ascend 910B3, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim. Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random Ascend policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-openenv-ascend) | tiny Qwen3 FP32 GRPO, one Ascend 910B3, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim. Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random Ascend policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| grpo_functiongemma_browsergym_openenv.ipynb — examples/notebooks/grpo_functiongemma_browsergym_openenv.ipynb / cuda | scope: Real OpenEnv service interaction and GRPO update; fixed companion versions; target: end-to-end environment training | 未验证; 未记录 |
| catch — examples/scripts/openenv/catch.py / cuda | 未记录 | 部分验证; tiny Qwen3 FP32 GRPO, one Ascend 910B3, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim. Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random Ascend policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |
| catch — examples/scripts/openenv/catch.py / ascend | 未记录 | 部分验证; tiny Qwen3 FP32 GRPO, one Ascend 910B3, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim. Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random Ascend policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |


<a id="examples-scripts-nemo-gym"></a>

## NeMo Gym 环境训练

[官方示例](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 个配置 | 部分验证 | [执行结果](#execution-trainer-api-nemo-cuda) | 9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary. Three FP32 steps through real NeMo Gym weather tool and verifier on Ascend, using a frozen official Qwen3-0.6B Transformers rollout service. The trainer uses compact encodings of external tokens and no external importance correction. Scope excludes policy quality, on-policy weight synchronization, vLLM, other tools, LoRA, and checkpoint resume. |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary. Three FP32 steps through real NeMo Gym weather tool and verifier on Ascend, using a frozen official Qwen3-0.6B Transformers rollout service. The trainer uses compact encodings of external tokens and no external importance correction. Scope excludes policy quality, on-policy weight synchronization, vLLM, other tools, LoRA, and checkpoint resume. |
| Ascend | 1 个配置 | 部分验证 | [执行结果](#execution-trainer-api-nemo-ascend) | 9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary. Three FP32 steps through real NeMo Gym weather tool and verifier on Ascend, using a frozen official Qwen3-0.6B Transformers rollout service. The trainer uses compact encodings of external tokens and no external importance correction. Scope excludes policy quality, on-policy weight synchronization, vLLM, other tools, LoRA, and checkpoint resume. |

| 配置 / 设备 | 选择依据与范围 | 结果及限制 |
|---|---|---|
| submit.sh — examples/scripts/nemo_gym/submit.sh / cuda | scope: Real NeMo Gym and vLLM service interaction plus GRPO update; maximum three GPUs combined; target: end-to-end environment training | 未验证; 未记录 |
| train_multi_environment — examples/scripts/nemo_gym/train_multi_environment.py / cuda | 未记录 | 部分验证; 9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary. Three FP32 steps through real NeMo Gym weather tool and verifier on Ascend, using a frozen official Qwen3-0.6B Transformers rollout service. The trainer uses compact encodings of external tokens and no external importance correction. Scope excludes policy quality, on-policy weight synchronization, vLLM, other tools, LoRA, and checkpoint resume. |
| train_multi_environment — examples/scripts/nemo_gym/train_multi_environment.py / ascend | 未记录 | 部分验证; 9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary. Three FP32 steps through real NeMo Gym weather tool and verifier on Ascend, using a frozen official Qwen3-0.6B Transformers rollout service. The trainer uses compact encodings of external tokens and no external importance correction. Scope excludes policy quality, on-policy weight synchronization, vLLM, other tools, LoRA, and checkpoint resume. |


<a id="execution-results"></a>

## 执行摘要

| 记录 | 通过 | 失败 | 跳过 | 范围 |
|---|---|---|---|---|
| Host | 145 | 0 | 0 | 工具与 fixture 契约 |
| 原生 PyTorch 参考 | 9 | 未记录 | 未记录 | 原生 CPU 基线 |

官方测试记录：2 份；独立的 API 训练轨迹记录：42 份；CPU 工作流记录：2 份。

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

<a id="execution-official-test-tests-test-utils-py-ascend"></a>

### 候选端执行

设备：Ascend910B3; ascend

版本：trl: 0.29.1; torch: 2.0.2; transformers: 4.56.2; accelerate: 1.10.1; datasets: 5.0.1; numpy: 2.2.6; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-trl: 2.0.0.dev1

| 通过 | 失败 | 跳过 | 退出码 |
|---|---|---|---|
| 未记录 | 未记录 | 未记录 | 0 |

| 官方测试 | 选定节点数 |
|---|---|
| [tests/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | 9 |

<a id="execution-workflow-examples-datasets-ultrafeedback-py-cpu"></a>

### 候选端执行

原始数据转换；仅 CPU，两端完整输出一致。

行数 / 正标签 / 负标签：20 / 12 / 8

Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-workflow-examples-scripts-evals-judge-tldr-py-cpu"></a>

### 候选端执行

官方评判 API；CPU 客户端连接明确配置的原生 vLLM GPU 服务。

成对评判结果：0, 0

Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-bco-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 244 / 139913 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-cpo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 214 / 117520 / 3.5762786865234375e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-dpo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 247 / 142762 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-dpo-vlm-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny random Qwen2-VL, image-only FP32, one CUDA GPU, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 520 / 1162186 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-gkd-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 220 / 141547 / 1.1920928955078125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-grpo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 241 / 114759 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-gspo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 241 / 114759 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-kto-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 277 / 143101 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-mpo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny random Qwen2-VL, image-only FP32, one CUDA GPU, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 520 / 1162186 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-nash-md-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 412 / 171258 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-online-dpo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 328 / 166077 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-openenv-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3 FP32 GRPO, one CUDA GPU, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 1135 / 302077 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random CUDA policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-orpo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 220 / 117526 / 1.2293457984924316e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-ppo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3 PPO actor and value model, FP32, one CUDA GPU, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 525 / 256770 / 7.152557373046875e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-prm-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 194 / 104679 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-reward-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 190 / 104411 / 5.029141902923584e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-rloo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 379 / 161341 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-sft-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 193 / 115576 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-sft-vlm-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny random Qwen2-VL, image-only FP32, one CUDA GPU, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 416 / 860912 / 7.450580596923828e-08

atol=1e-05; rtol=0.0001

API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-xpo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 382 / 166794 / 1.9073486328125e-06

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-nemo-cuda"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny random Qwen3 FP32 GRPO with the Qwen3 tokenizer, one CUDA GPU, SGD momentum, real NeMo Gym weather tool and positive/negative verifier branches; frozen native vLLM Qwen3-0.6B rollout policy; upstream HTTP/parser helper; no on-policy weight synchronization, LoRA, stochastic-sampling or task-quality claim; NVIDIA GeForce RTX 4090

步数 / 张量数 / 元素数 / 最大绝对差：3 / 257 / 38837821 / 1.9073486328125e-06

atol=1e-05; rtol=0.0001

Bounded real NeMo Gym weather-tool integration through the official HTTP/parser helper and GRPO rollout_func. A frozen native vLLM Qwen3-0.6B policy supplies external rollouts to a tiny random CUDA training model; this is NOT on-policy weight synchronization. No original example-script execution, policy quality, stochastic sampling, other tools, LoRA, checkpoint-resume, precision or hardware acceptance.

框架提交：936c967643d615c257eaa676b48f98d102e93c46

<a id="execution-trainer-api-sft-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 193 / 100476 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-dpo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 247 / 121846 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-reward-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 190 / 97323 / 3.0745286494493484e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-kto-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 277 / 122221 / 1.1920928955078125e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-prm-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 194 / 97639 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-bco-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 244 / 121027 / 1.1920928955078125e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-cpo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 214 / 101148 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-orpo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 220 / 101154 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-gkd-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 220 / 121573 / 1.4901161193847656e-08

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-grpo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 241 / 100275 / 1.7881393432617188e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-gspo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 241 / 100275 / 1.7881393432617188e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-rloo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 379 / 141014 / 1.1920928955078125e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-online-dpo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 328 / 142340 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-xpo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 382 / 142556 / 5.960464477539063e-08

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-dpo-vlm-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 520 / 540106 / 1.5690922737121582e-05

atol=1e-05; rtol=0.0001

tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-mpo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 520 / 540106 / 1.5690922737121582e-05

atol=1e-05; rtol=0.0001

tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 8x8 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-sft-vlm-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 416 / 860912 / 1.6182661056518555e-05

atol=1e-05; rtol=0.0001

tiny random Qwen2-VL, image-only FP32, one Ascend 910B3, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume. API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-nash-md-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 412 / 144638 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

tiny Qwen3, FP32, one Ascend 910B3, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-ppo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3 PPO actor and value model, FP32, one Ascend 910B3, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 525 / 247908 / 1.1920928955078125e-07

atol=1e-05; rtol=0.0001

tiny Qwen3 PPO actor and value model, FP32, one Ascend 910B3, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume. API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-openenv-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：tiny Qwen3 FP32 GRPO, one Ascend 910B3, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 649 / 131697 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

tiny Qwen3 FP32 GRPO, one Ascend 910B3, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim. Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random Ascend policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

<a id="execution-trainer-api-nemo-ascend"></a>

### 候选端执行

API L3 训练轨迹；未声明执行官方示例脚本。

配置：9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary; Ascend910B3

步数 / 张量数 / 元素数 / 最大绝对差：3 / 254 / 118453 / 4.470348358154297e-08

atol=1e-05; rtol=0.0001

9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary. Three FP32 steps through real NeMo Gym weather tool and verifier on Ascend, using a frozen official Qwen3-0.6B Transformers rollout service. The trainer uses compact encodings of external tokens and no external importance correction. Scope excludes policy quality, on-policy weight synchronization, vLLM, other tools, LoRA, and checkpoint resume.

框架提交：1e8512d0621cb26e36ce1b38c98c5d0a950912b2

复现方式见[测试说明](testing.md)。机器记录和仓外产物摘要供维护者核查，见[维护说明](../support/README.md)。

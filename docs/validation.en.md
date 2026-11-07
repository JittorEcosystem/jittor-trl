# Validation records

[中文](validation.md) · [English](validation.en.md)

Unit tests first; then common workflows, extensions, scaling and specialized tasks.

Selected configurations, device results and execution evidence for each task.

[Acceptance and reproduction](testing.en.md#acceptance-criteria) · [Execution summary](#execution-results) · [Template rules](../support/README.en.md#validation-template)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-official-test-tests-test-utils-py-cuda) | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| test_utils — tests/test_utils.py / cuda | tests/test_utils.py::TestPad::test_pad_1_dim_left, tests/test_utils.py::TestPad::test_pad_1_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_left, tests/test_utils.py::TestPad::test_pad_2_dim_right, tests/test_utils.py::TestPad::test_pad_2_dim_right_multidim, tests/test_utils.py::TestPad::test_pad_to_multiple_of_1, tests/test_utils.py::TestPad::test_pad_to_multiple_of_2, tests/test_utils.py::TestPad::test_pad_to_multiple_of_no_extra_padding, tests/test_utils.py::TestPad::test_pad_to_multiple_of_side_left | Partially verified; Not recorded |


<a id="examples-scripts-sft-gemma3-py"></a>

## Supervised fine-tuning (SFT)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations | Partially verified | [Execution result](#execution-trainer-api-sft-cuda)<br>[Execution result](#execution-trainer-api-sft-vlm-cuda) | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration., API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration., API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration., API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| sft_gemma3 — examples/scripts/sft_gemma3.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| sft_vlm — examples/scripts/sft_vlm.py / cuda | Not recorded | Partially verified; API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-dpo-vlm-py"></a>

## Direct preference optimization (DPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-dpo-vlm-cuda) | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| dpo_vlm — examples/scripts/dpo_vlm.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-grpo-agent-py"></a>

## Group relative policy optimization (GRPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-grpo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| grpo_agent — examples/scripts/grpo_agent.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-reward-modeling-py"></a>

## Reward-model training

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-reward-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| reward_modeling — examples/scripts/reward_modeling.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-ppo"></a>

## Proximal policy optimization (PPO)

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-ppo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| ppo — examples/scripts/ppo/ppo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-gkd-py"></a>

## Generalized knowledge distillation (GKD)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-gkd-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| gkd — examples/scripts/gkd.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-datasets"></a>

## Training data preparation

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 configurations | Partially verified | [Execution result](#execution-workflow-examples-datasets-ultrafeedback-py-cpu) | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |
| AMD / ROCm | No selection recorded | Unverified | — | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |
| Ascend | No selection recorded | Unverified | — | Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| ultrafeedback — examples/datasets/ultrafeedback.py / cpu | scope: Original UltraFeedback transformation, offline 20-row boundary fixture; no Hub publication; target: exact data assertions | Partially verified; Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples. |


<a id="examples-scripts-kto-py"></a>

## KTO preference optimization

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-kto-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| kto — examples/scripts/kto.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-rloo-py"></a>

## REINFORCE leave-one-out (RLOO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-rloo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| rloo — examples/scripts/rloo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-online-dpo-py"></a>

## Online DPO preference optimization

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-online-dpo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| online_dpo — examples/scripts/online_dpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-gspo-py"></a>

## Group sequence policy optimization (GSPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-gspo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| gspo — examples/scripts/gspo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-prm-py"></a>

## Process reward-model training

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-prm-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| prm — examples/scripts/prm.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-bco-py"></a>

## Binary classifier optimization (BCO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-bco-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| bco — examples/scripts/bco.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-cpo-py"></a>

## Contrastive preference optimization (CPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-cpo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| cpo — examples/scripts/cpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-orpo-py"></a>

## Odds ratio preference optimization (ORPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-orpo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| orpo — examples/scripts/orpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-mpo-vlm-py"></a>

## Multimodal mixed preference optimization (MPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-mpo-cuda) | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| mpo_vlm — examples/scripts/mpo_vlm.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-nash-md-py"></a>

## Nash-MD preference optimization

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-nash-md-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| nash_md — examples/scripts/nash_md.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-xpo-py"></a>

## Exploratory preference optimization (XPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations | Partially verified | [Execution result](#execution-trainer-api-xpo-cuda) | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| AMD / ROCm | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |
| Ascend | No selection recorded | Unverified | — | API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| xpo — examples/scripts/xpo.py / cuda | scope: Representative official Trainer API; original example-script execution tracked separately; model: tiny random Qwen3; Qwen2-VL for multimodal cases; nodes: 1; gpus_per_node: 1; dtype: float32; lora: False; target: L3: full numerical and three-step trajectory comparison; atol: 1e-05; rtol: 0.0001 | Partially verified; API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration. |


<a id="examples-scripts-evals"></a>

## Model output evaluation

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | 1 configurations | Partially verified | [Execution result](#execution-workflow-examples-scripts-evals-judge-tldr-py-cpu) | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| NVIDIA / CUDA | 1 configurations | Unverified | — | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| AMD / ROCm | No selection recorded | Unverified | — | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| Ascend | No selection recorded | Unverified | — | Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| judge_tldr — examples/scripts/evals/judge_tldr.py / cpu | Not recorded | Partially verified; Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |
| judge_tldr — examples/scripts/evals/judge_tldr.py / cuda | scope: Original vLLM generation plus real pairwise judge service; no synthetic judge acceptance; target: end-to-end evaluation | Unverified; Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim. |


<a id="examples-scripts-openenv"></a>

## OpenEnv training

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations | Partially verified | [Execution result](#execution-trainer-api-openenv-cuda) | Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random CUDA policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |
| AMD / ROCm | No selection recorded | Unverified | — | Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random CUDA policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |
| Ascend | No selection recorded | Unverified | — | Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random CUDA policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| grpo_functiongemma_browsergym_openenv.ipynb — examples/notebooks/grpo_functiongemma_browsergym_openenv.ipynb / cuda | scope: Real OpenEnv service interaction and GRPO update; fixed companion versions; target: end-to-end environment training | Unverified; Not recorded |
| catch — examples/scripts/openenv/catch.py / cuda | Not recorded | Partially verified; Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random CUDA policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance. |


<a id="examples-scripts-nemo-gym"></a>

## NeMo Gym training

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 2 configurations | Partially verified | [Execution result](#execution-trainer-api-nemo-cuda) | Bounded real NeMo Gym weather-tool integration through the official HTTP/parser helper and GRPO rollout_func. A frozen native vLLM Qwen3-0.6B policy supplies external rollouts to a tiny random CUDA training model; this is NOT on-policy weight synchronization. No original example-script execution, policy quality, stochastic sampling, other tools, LoRA, checkpoint-resume, precision or hardware acceptance. |
| AMD / ROCm | No selection recorded | Unverified | — | Bounded real NeMo Gym weather-tool integration through the official HTTP/parser helper and GRPO rollout_func. A frozen native vLLM Qwen3-0.6B policy supplies external rollouts to a tiny random CUDA training model; this is NOT on-policy weight synchronization. No original example-script execution, policy quality, stochastic sampling, other tools, LoRA, checkpoint-resume, precision or hardware acceptance. |
| Ascend | No selection recorded | Unverified | — | Bounded real NeMo Gym weather-tool integration through the official HTTP/parser helper and GRPO rollout_func. A frozen native vLLM Qwen3-0.6B policy supplies external rollouts to a tiny random CUDA training model; this is NOT on-policy weight synchronization. No original example-script execution, policy quality, stochastic sampling, other tools, LoRA, checkpoint-resume, precision or hardware acceptance. |

| Configuration / device | Selection / scope | Result and limits |
|---|---|---|
| submit.sh — examples/scripts/nemo_gym/submit.sh / cuda | scope: Real NeMo Gym and vLLM service interaction plus GRPO update; maximum three GPUs combined; target: end-to-end environment training | Unverified; Not recorded |
| train_multi_environment — examples/scripts/nemo_gym/train_multi_environment.py / cuda | Not recorded | Partially verified; Bounded real NeMo Gym weather-tool integration through the official HTTP/parser helper and GRPO rollout_func. A frozen native vLLM Qwen3-0.6B policy supplies external rollouts to a tiny random CUDA training model; this is NOT on-policy weight synchronization. No original example-script execution, policy quality, stochastic sampling, other tools, LoRA, checkpoint-resume, precision or hardware acceptance. |


<a id="execution-results"></a>

## Execution summary

| Record | Passed | Failed | Skipped | Scope |
|---|---|---|---|---|
| Host | 61 | 0 | 0 | Tool and fixture contracts |
| Native PyTorch reference | 9 | Not recorded | Not recorded | Native CPU baseline |

Official test records: 1; separate API trajectory records: 21; CPU workflow records: 2.

<a id="native-reference"></a>

### Native reference

Device: x86_64; cpu

Versions: trl: 0.29.1; torch: 2.11.0+cpu; transformers: 4.56.2; accelerate: 1.10.1; datasets: 5.0.1; numpy: 2.2.6

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| 9 | Not recorded | Not recorded | Not recorded |

| Original tests | Selected nodes |
|---|---|
| [tests/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | 9 |

<a id="execution-official-test-tests-test-utils-py-cuda"></a>

### Candidate execution

Device: NVIDIA GeForce RTX 4090; cuda

Versions: trl: 0.29.1; torch: 2.0.2; transformers: 4.56.2; accelerate: 1.10.1; datasets: 5.0.1; numpy: 2.2.6; jittor: 2.0.2; jittor-compat: 2.0.2; jittor-trl: 2.0.0.dev1

| Passed | Failed | Skipped | Exit code |
|---|---|---|---|
| Not recorded | Not recorded | Not recorded | 0 |

| Original tests | Selected nodes |
|---|---|
| [tests/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | 9 |

<a id="execution-workflow-examples-datasets-ultrafeedback-py-cpu"></a>

### Candidate execution

Original data transformation; CPU-only, identical native/candidate output.

Rows / positive labels / negative labels: 20 / 12 / 8

Original UltraFeedback transformation, 20 synthetic rating-boundary rows and deterministic 19/1 split only. CPU data preparation; no GPU computation, dataset download, Hub upload or other dataset examples.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-workflow-examples-scripts-evals-judge-tldr-py-cpu"></a>

### Candidate execution

Official judge API; CPU client with an explicit native vLLM GPU service.

Pairwise results: 0, 0

Official OpenAIPairwiseJudge API on two actual native vLLM generations; CPU client integration only. The original example script was not executed. No Jittor GPU inference, native-vLLM weight synchronization, hosted GPT/HF service, TLDR dataset win rate or judge-quality claim.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-dpo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 247 / 142762 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-ppo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3 PPO actor and value model, FP32, one CUDA GPU, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 525 / 256770 / 7.152557373046875e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-dpo-vlm-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny random Qwen2-VL, image-only FP32, one CUDA GPU, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 520 / 1162186 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-mpo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny random Qwen2-VL, image-only FP32, one CUDA GPU, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 520 / 1162186 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-nash-md-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 412 / 171258 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-reward-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 190 / 104411 / 4.4889748096466064e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-rloo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 379 / 161341 / 9.5367431640625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-sft-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 193 / 115576 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-bco-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 244 / 139913 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-cpo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 214 / 117520 / 3.5762786865234375e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-gkd-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 220 / 141547 / 1.1920928955078125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-grpo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 241 / 114759 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-gspo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; declared rollout_func with fixed completions, no generation or environment acceptance; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 241 / 114759 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-kto-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 277 / 143101 / 4.76837158203125e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-online-dpo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 328 / 166077 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-orpo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 220 / 117526 / 1.2293457984924316e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-prm-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 194 / 104679 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-sft-vlm-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny random Qwen2-VL, image-only FP32, one CUDA GPU, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 416 / 860912 / 7.450580596923828e-08

atol=1e-05; rtol=0.0001

API-level tiny random Qwen2-VL image-only FP32 fixture only; official example scripts were not executed; no pretrained task quality, video, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-xpo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 382 / 166794 / 1.9073486328125e-06

atol=1e-05; rtol=0.0001

API-level tiny random Qwen3 FP32 fixture only; official example scripts were not executed; no pretrained task quality, multimodal, LoRA, stochastic sampling, external service, checkpoint-resume, other precision or hardware acceptance. Generation scope is described by the captured configuration.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-openenv-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny Qwen3 FP32 GRPO, one CUDA GPU, SGD momentum, real OpenEnv Catch server; current-policy greedy actions among three legal tokens; occupied-grid observation encoding; env_mask; seed selection for both terminal rewards; no LoRA, stochastic sampling, vLLM or quality claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 1135 / 302077 / 2.384185791015625e-07

atol=1e-05; rtol=0.0001

Bounded real OpenEnv Catch integration through GRPO rollout_func, tiny random CUDA policy, greedy legal-token actions, occupied-grid encoding and declared positive/negative seed selection only. No official example-script execution, policy-quality, stochastic sampling, vLLM, LoRA, checkpoint-resume, other environments, precision or hardware acceptance.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

<a id="execution-trainer-api-nemo-cuda"></a>

### Candidate execution

API L3 trajectory; not official example-script execution.

Configuration: tiny random Qwen3 FP32 GRPO with the Qwen3 tokenizer, one CUDA GPU, SGD momentum, real NeMo Gym weather tool and positive/negative verifier branches; frozen native vLLM Qwen3-0.6B rollout policy; upstream HTTP/parser helper; no on-policy weight synchronization, LoRA, stochastic-sampling or task-quality claim; NVIDIA GeForce RTX 4090

Steps / tensors / elements / maximum absolute difference: 3 / 257 / 38837821 / 1.9073486328125e-06

atol=1e-05; rtol=0.0001

Bounded real NeMo Gym weather-tool integration through the official HTTP/parser helper and GRPO rollout_func. A frozen native vLLM Qwen3-0.6B policy supplies external rollouts to a tiny random CUDA training model; this is NOT on-policy weight synchronization. No original example-script execution, policy quality, stochastic sampling, other tools, LoRA, checkpoint-resume, precision or hardware acceptance.

Framework commit: 5712d2b9926adc214211340dfcced62770cbaa9f

Reproduce with [testing](testing.en.md). Machine records and external artifact digests are documented in the [maintainer guide](../support/README.en.md).

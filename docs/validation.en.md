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
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-dpo-vlm-py"></a>

## Direct preference optimization (DPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-grpo-agent-py"></a>

## Group relative policy optimization (GRPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-reward-modeling-py"></a>

## Reward-model training

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-ppo"></a>

## Proximal policy optimization (PPO)

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-gkd-py"></a>

## Generalized knowledge distillation (GKD)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-datasets"></a>

## Training data preparation

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-kto-py"></a>

## KTO preference optimization

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-rloo-py"></a>

## REINFORCE leave-one-out (RLOO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-online-dpo-py"></a>

## Online DPO preference optimization

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-gspo-py"></a>

## Group sequence policy optimization (GSPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-prm-py"></a>

## Process reward-model training

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-bco-py"></a>

## Binary classifier optimization (BCO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-cpo-py"></a>

## Contrastive preference optimization (CPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-orpo-py"></a>

## Odds ratio preference optimization (ORPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-mpo-vlm-py"></a>

## Multimodal mixed preference optimization (MPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-nash-md-py"></a>

## Nash-MD preference optimization

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-xpo-py"></a>

## Exploratory preference optimization (XPO)

[Official examples](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-evals"></a>

## Model output evaluation

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-openenv"></a>

## OpenEnv training

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-nemo-gym"></a>

## NeMo Gym training

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="execution-results"></a>

## Execution summary

| Record | Passed | Failed | Skipped | Scope |
|---|---|---|---|---|
| Host | 61 | 0 | 0 | Tool and fixture contracts |
| Native PyTorch reference | 9 | Not recorded | Not recorded | Native CPU baseline |

Jittor official execution records: 1.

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

Reproduce with [testing](testing.en.md). Machine records and external artifact digests are documented in the [maintainer guide](../support/README.en.md).

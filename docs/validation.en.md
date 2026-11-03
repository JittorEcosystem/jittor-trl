# Validation records

[中文](validation.md) · [English](validation.en.md)

Unit tests first; then common workflows, extensions, scaling and specialized tasks.

Selected configurations, device results and execution evidence for each task.

[Acceptance and reproduction](testing.en.md#acceptance-criteria) · [Execution summary](#execution-results) · [Template rules](../support/README.en.md#validation-template)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts"></a>

## Preference optimization, distillation and fine-tuning

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-ppo"></a>

## Proximal policy optimization (PPO)

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-notebooks"></a>

## Fine-tuning and reinforcement-learning notebooks

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/notebooks)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-datasets"></a>

## Training data preparation

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-evals"></a>

## Model output evaluation

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-openenv"></a>

## OpenEnv training

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="examples-scripts-nemo-gym"></a>

## NeMo Gym training

[Official examples](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No selection recorded | Unverified | — | Unselected configurations |
| NVIDIA / CUDA | No selection recorded | Unverified | — | Unselected configurations |
| AMD / ROCm | No selection recorded | Unverified | — | Unselected configurations |
| Ascend | No selection recorded | Unverified | — | Unselected configurations |

<a id="execution-results"></a>

## Execution summary

| Record | Passed | Failed | Skipped | Scope |
|---|---|---|---|---|
| Host | 61 | 0 | 0 | Tool and fixture contracts |
| Native PyTorch reference | 9 | Not recorded | Not recorded | Native CPU baseline |

Jittor official execution records: 0.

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

Reproduce with [testing](testing.en.md). Machine records and external artifact digests are documented in the [maintainer guide](../support/README.en.md).

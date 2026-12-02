# Ascend real-checkpoint L3 validation

[中文](ascend-real-model-l3.md)

Three public checkpoints each completed three L3 training steps in 19 representative configurations on Ascend 910B3 with CANN 9.1.0. Independent native PyTorch and Jittor runs used the same physical card for each pair. Training used TRL 0.29.1, FP32, `atol=1e-5`, and `rtol=1e-4`.

| Checkpoint | Three-step passes | Retained baselines | Total coverage |
|---|---:|---:|---:|
| Qwen3.5-2B | 19/19 | 3 | 22/22 |
| Gemma 4 E2B Instruct | 19/19 | 3 | 22/22 |
| SmolVLM2 2.2B Instruct | 19/19 | 3 | 22/22 |

The 57 training configurations compare first-step gradients and three steps of loss, model outputs, parameters, SGD momentum, and applicable trainer metrics. All candidates recorded zero backend fallbacks. OpenEnv uses live Catch episodes. NeMo Gym uses the live weather tool and reward verifier, with tool and no-tool trajectories from a frozen Qwen3-0.6B service. Both integrations verify matching environment trajectory hashes. Each model also retains three [L2 baselines](ascend-real-model-validation.en.md) for unit tests, dataset preparation, and pairwise judge inference.

## Run conditions

The results span isolated candidate revisions. Selected cases use explicit ACL transpose for Linear weight gradients or align derived buffers for deterministic FP32 runs. PPO fixes NumPy minibatch order. Gemma memory handling includes staging frozen reference weights and SGD momentum as needed, differentiating the same loss across disjoint parameter groups, and updating large PPO parameters in blocks of up to 64 MiB. The [per-case record](../support/ascend-real-model-l3.json) identifies the candidate and same-card reference reports.

The evidence covers upstream Trainer API execution on fixed or constrained text microbatches. The matrix aggregates independent passing runs. Full-dataset convergence, throughput, multimodal inputs, stochastic sampling, the default dependency profile, and checkpoint save and resume remain unverified in this round. Companion candidates and source reports are stored outside the checkout for review. A rerun with the standard harness is needed to capture its required device identity and run metadata before importing results into the generated support tables.

# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Host: 47 passed, 0 skipped. Controlled fixtures, package/import boundaries and tool negative tests only; no numerical or device acceptance.

Official candidate records: 0; recorded node executions: 0. Counts retain each record’s original scope, not L2/L3 acceptance.

Native reference only: 9 official nodes passed; this does not grant candidate support.

Run `python tools/run_host_tests.py`; use [testing and reproduction commands](testing.en.md) for official executions and their limits.

## Acceptance criteria and status meanings

**Unverified** means matching evidence is absent or does not reach the required depth; it does not mean unsupported. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim). These definitions do not add achieved levels or new stored statuses.

| Depth | Required evidence |
|---|---|
| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |
| L1: execution | The actual official API completes without errors on the claimed device. Import/collection alone is insufficient; successful execution does not establish numerical agreement. |
| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss as applicable; metrics require outputs and accumulated state. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |
| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |
| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |

**Device placement and zero fallback are mandatory at every applicable level**, not a final badge. Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. A parent-process device probe cannot prove every node or subprocess placement. Host-only checks cannot claim any device level.

`bounded_pass` means only the recorded nodes passed their official assertions. It is not automatically L2/L3, full model-family coverage or support for every configuration. Existing evidence keeps its original scope; the criteria above do not upgrade past results.

## Adapter and tool contract checks

These local scenarios are not the full upstream capability inventory.

| Scenario | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| Official training utility operations<br>Selected utility nodes do not establish trainer or training-loop acceptance. | Unverified | Unverified | Unverified | Unverified |

## Official capability inventory

10 groups / 348 source-backed review entries. Counts overlap and are not a support percentage or an exhaustive behavioral specification.

Official registries (where available), guides and test modules are separate discovery dimensions. A pending row means no Jittor acceptance; it does not mean upstream lacks that feature. Expand each group for the complete inventory and source links.

| Group / entries | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| config (10) | 0 bounded / 10 entries | 0 bounded / 10 entries | 0 bounded / 10 entries | 0 bounded / 10 entries |
| documentation (59) | 0 bounded / 59 entries | 0 bounded / 59 entries | 0 bounded / 59 entries | 0 bounded / 59 entries |
| example (61) | 0 bounded / 61 entries | 0 bounded / 61 entries | 0 bounded / 61 entries | 0 bounded / 61 entries |
| experimental-config (16) | 0 bounded / 16 entries | 0 bounded / 16 entries | 0 bounded / 16 entries | 0 bounded / 16 entries |
| experimental-function (30) | 0 bounded / 30 entries | 0 bounded / 30 entries | 0 bounded / 30 entries | 0 bounded / 30 entries |
| experimental-test_module (19) | 0 bounded / 19 entries | 0 bounded / 19 entries | 0 bounded / 19 entries | 0 bounded / 19 entries |
| experimental-trainer (17) | 0 bounded / 17 entries | 0 bounded / 17 entries | 0 bounded / 17 entries | 0 bounded / 17 entries |
| function (110) | 0 bounded / 110 entries | 0 bounded / 110 entries | 0 bounded / 110 entries | 0 bounded / 110 entries |
| test_module (19) | 0 bounded / 19 entries | 0 bounded / 19 entries | 0 bounded / 19 entries | 0 bounded / 19 entries |
| trainer (7) | 0 bounded / 7 entries | 0 bounded / 7 entries | 0 bounded / 7 entries | 0 bounded / 7 entries |

<details>
<summary>config (10)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BaseConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/base_config.py) | Unverified | Unverified | Unverified | Unverified |
| [DPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/dpo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [DatasetConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [DatasetMixtureConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [GRPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/grpo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [KTOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/kto_config.py) | Unverified | Unverified | Unverified | Unverified |
| [ModelConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/model_config.py) | Unverified | Unverified | Unverified | Unverified |
| [RLOOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/rloo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [RewardConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_config.py) | Unverified | Unverified | Unverified | Unverified |
| [SFTConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/sft_config.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>documentation (59)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [bco_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/bco_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [bema_for_reference_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/bema_for_reference_model.md) | Unverified | Unverified | Unverified | Unverified |
| [callbacks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/callbacks.md) | Unverified | Unverified | Unverified | Unverified |
| [chat_template_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/chat_template_utils.md) | Unverified | Unverified | Unverified | Unverified |
| [clis](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/clis.md) | Unverified | Unverified | Unverified | Unverified |
| [community_tutorials](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/community_tutorials.md) | Unverified | Unverified | Unverified | Unverified |
| [cpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/cpo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [customization](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/customization.md) | Unverified | Unverified | Unverified | Unverified |
| [data_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/data_utils.md) | Unverified | Unverified | Unverified | Unverified |
| [dataset_formats](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/dataset_formats.md) | Unverified | Unverified | Unverified | Unverified |
| [deepspeed_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/deepspeed_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [distributing_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/distributing_training.md) | Unverified | Unverified | Unverified | Unverified |
| [dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/dpo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [example_overview](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/example_overview.md) | Unverified | Unverified | Unverified | Unverified |
| [experimental_overview](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/experimental_overview.md) | Unverified | Unverified | Unverified | Unverified |
| [gfpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gfpo.md) | Unverified | Unverified | Unverified | Unverified |
| [gkd_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gkd_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [gold_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gold_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [grpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/grpo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [grpo_with_replay_buffer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/grpo_with_replay_buffer.md) | Unverified | Unverified | Unverified | Unverified |
| [gspo_token](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gspo_token.md) | Unverified | Unverified | Unverified | Unverified |
| [index](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/index.md) | Unverified | Unverified | Unverified | Unverified |
| [installation](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/installation.md) | Unverified | Unverified | Unverified | Unverified |
| [jobs_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/jobs_training.md) | Unverified | Unverified | Unverified | Unverified |
| [judges](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/judges.md) | Unverified | Unverified | Unverified | Unverified |
| [kernels_hub](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/kernels_hub.md) | Unverified | Unverified | Unverified | Unverified |
| [kto_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/kto_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [liger_kernel_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/liger_kernel_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [lora_without_regret](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/lora_without_regret.md) | Unverified | Unverified | Unverified | Unverified |
| [merge_model_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/merge_model_callback.md) | Unverified | Unverified | Unverified | Unverified |
| [minillm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/minillm_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [model_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/model_utils.md) | Unverified | Unverified | Unverified | Unverified |
| [nash_md_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/nash_md_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [nemo_gym](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/nemo_gym.md) | Unverified | Unverified | Unverified | Unverified |
| [online_dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/online_dpo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [openenv](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/openenv.md) | Unverified | Unverified | Unverified | Unverified |
| [orpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/orpo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [others](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/others.md) | Unverified | Unverified | Unverified | Unverified |
| [paper_index](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/paper_index.md) | Unverified | Unverified | Unverified | Unverified |
| [papo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/papo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [peft_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/peft_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [ppo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/ppo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [prm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/prm_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [ptt_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/ptt_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [quickstart](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/quickstart.md) | Unverified | Unverified | Unverified | Unverified |
| [rapidfire_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/rapidfire_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [reducing_memory_usage](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/reducing_memory_usage.md) | Unverified | Unverified | Unverified | Unverified |
| [reward_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/reward_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [rewards](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/rewards.md) | Unverified | Unverified | Unverified | Unverified |
| [rloo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/rloo_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [script_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/script_utils.md) | Unverified | Unverified | Unverified | Unverified |
| [sft_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/sft_trainer.md) | Unverified | Unverified | Unverified | Unverified |
| [speeding_up_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/speeding_up_training.md) | Unverified | Unverified | Unverified | Unverified |
| [trackio_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/trackio_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [unsloth_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/unsloth_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [use_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/use_model.md) | Unverified | Unverified | Unverified | Unverified |
| [vllm_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/vllm_integration.md) | Unverified | Unverified | Unverified | Unverified |
| [winrate_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/winrate_callback.md) | Unverified | Unverified | Unverified | Unverified |
| [xpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/xpo_trainer.md) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>example (61)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [alst_ulysses_4gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/alst_ulysses_4gpu.yaml) | Unverified | Unverified | Unverified | Unverified |
| [bco](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | Unverified | Unverified | Unverified | Unverified |
| [browsergym](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym.py) | Unverified | Unverified | Unverified | Unverified |
| [browsergym_llm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym_llm.py) | Unverified | Unverified | Unverified | Unverified |
| [catch](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/catch.py) | Unverified | Unverified | Unverified | Unverified |
| [config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym/config.yaml) | Unverified | Unverified | Unverified | Unverified |
| [context_parallel_2gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/context_parallel_2gpu.yaml) | Unverified | Unverified | Unverified | Unverified |
| [cpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | Unverified | Unverified | Unverified | Unverified |
| [deepmath_103k](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/deepmath_103k.py) | Unverified | Unverified | Unverified | Unverified |
| [deepspeed_zero1](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/deepspeed_zero1.yaml) | Unverified | Unverified | Unverified | Unverified |
| [deepspeed_zero2](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/deepspeed_zero2.yaml) | Unverified | Unverified | Unverified | Unverified |
| [deepspeed_zero3](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/deepspeed_zero3.yaml) | Unverified | Unverified | Unverified | Unverified |
| [dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo.py) | Unverified | Unverified | Unverified | Unverified |
| [dpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [echo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/echo.py) | Unverified | Unverified | Unverified | Unverified |
| [example_config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/cli_configs/example_config.yaml) | Unverified | Unverified | Unverified | Unverified |
| [fsdp1](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/fsdp1.yaml) | Unverified | Unverified | Unverified | Unverified |
| [fsdp2](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/fsdp2.yaml) | Unverified | Unverified | Unverified | Unverified |
| [gkd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo_2048](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_2048.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo_agent](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [gspo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | Unverified | Unverified | Unverified | Unverified |
| [gspo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [hh-rlhf-helpful-base](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/hh-rlhf-helpful-base.py) | Unverified | Unverified | Unverified | Unverified |
| [judge_tldr](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals/judge_tldr.py) | Unverified | Unverified | Unverified | Unverified |
| [kto](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py) | Unverified | Unverified | Unverified | Unverified |
| [llava_instruct_mix](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/llava_instruct_mix.py) | Unverified | Unverified | Unverified | Unverified |
| [lm-human-preferences-descriptiveness](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-descriptiveness.py) | Unverified | Unverified | Unverified | Unverified |
| [lm-human-preferences-sentiment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-sentiment.py) | Unverified | Unverified | Unverified | Unverified |
| [math_shepherd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/math_shepherd.py) | Unverified | Unverified | Unverified | Unverified |
| [mpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [multi_gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/multi_gpu.yaml) | Unverified | Unverified | Unverified | Unverified |
| [nash_md](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | Unverified | Unverified | Unverified | Unverified |
| [online_dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | Unverified | Unverified | Unverified | Unverified |
| [online_dpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [orpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | Unverified | Unverified | Unverified | Unverified |
| [ppo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo.py) | Unverified | Unverified | Unverified | Unverified |
| [ppo_tldr](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo_tldr.py) | Unverified | Unverified | Unverified | Unverified |
| [prm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | Unverified | Unverified | Unverified | Unverified |
| [prm800k](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/prm800k.py) | Unverified | Unverified | Unverified | Unverified |
| [reward_modeling](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py) | Unverified | Unverified | Unverified | Unverified |
| [rlaif-v](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/rlaif-v.py) | Unverified | Unverified | Unverified | Unverified |
| [rloo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py) | Unverified | Unverified | Unverified | Unverified |
| [rloo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [sft](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_gemma3](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_gpt_oss](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gpt_oss.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_tiny_aya_tool_calling](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_tiny_aya_tool_calling.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_video_llm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_video_llm.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_vlm_gemma3](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm_gemma3.py) | Unverified | Unverified | Unverified | Unverified |
| [single_gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/single_gpu.yaml) | Unverified | Unverified | Unverified | Unverified |
| [sudoku](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/sudoku.py) | Unverified | Unverified | Unverified | Unverified |
| [tldr](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr.py) | Unverified | Unverified | Unverified | Unverified |
| [tldr_preference](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr_preference.py) | Unverified | Unverified | Unverified | Unverified |
| [train_multi_environment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym/train_multi_environment.py) | Unverified | Unverified | Unverified | Unverified |
| [ultrafeedback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback.py) | Unverified | Unverified | Unverified | Unverified |
| [ultrafeedback-prompt](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback-prompt.py) | Unverified | Unverified | Unverified | Unverified |
| [wordle](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/wordle.py) | Unverified | Unverified | Unverified | Unverified |
| [xpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>experimental-config (16)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BCOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bco/bco_config.py) | Unverified | Unverified | Unverified | Unverified |
| [CPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/cpo/cpo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [GFPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gfpo/gfpo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [GKDConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gkd/gkd_config.py) | Unverified | Unverified | Unverified | Unverified |
| [GOLDConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_config.py) | Unverified | Unverified | Unverified | Unverified |
| [GRPOWithReplayBufferConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/grpo_with_replay_buffer/grpo_with_replay_buffer_config.py) | Unverified | Unverified | Unverified | Unverified |
| [KTOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/kto/kto_config.py) | Unverified | Unverified | Unverified | Unverified |
| [MergeConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/merge_model_callback.py) | Unverified | Unverified | Unverified | Unverified |
| [MiniLLMConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/minillm/minillm_config.py) | Unverified | Unverified | Unverified | Unverified |
| [NashMDConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/nash_md/nash_md_config.py) | Unverified | Unverified | Unverified | Unverified |
| [ORPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/orpo/orpo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [OnlineDPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/online_dpo/online_dpo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [PAPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/papo/papo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [PPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_config.py) | Unverified | Unverified | Unverified | Unverified |
| [PRMConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/prm/prm_config.py) | Unverified | Unverified | Unverified | Unverified |
| [XPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/xpo/xpo_config.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>experimental-function (30)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [add_bos_token_if_needed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [add_eos_token_if_needed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [batch_generation](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [build_teacher_inputs_from_texts](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [compute_accuracy](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/prm/prm_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [create_reference_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [dummy_reward_func](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/minillm/minillm_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [empty_cache](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [enable_gradient_checkpointing](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [exact_div](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [first_true_indices](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [forward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [generate](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [generate_rollout_completions](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/openenv/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_global_statistics](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bco/bco_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [get_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [log1mexp](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/orpo/orpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [masked_mean](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [masked_var](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [masked_whiten](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [merge_models](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/merge_model_callback.py) | Unverified | Unverified | Unverified | Unverified |
| [pad_to_length](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [peft_module_casting_to_bf16](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [prepare_model_for_kbit_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [prepare_peft_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [print_prompt_completions_sample_uld](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [print_rich_table](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [truncate_response](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [truncate_right](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [upload_model_to_hf](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/merge_model_callback.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>experimental-test_module (19)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [test_bco_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_bco_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_cpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_cpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_gkd_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gkd_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_gold_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gold_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_grpo_with_replay_buffer_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_grpo_with_replay_buffer_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_gspo_token_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gspo_token_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_judges](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_judges.py) | Unverified | Unverified | Unverified | Unverified |
| [test_kto_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_kto_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_merge_model_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_merge_model_callback.py) | Unverified | Unverified | Unverified | Unverified |
| [test_minillm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_minillm_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_modeling_value_head](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_modeling_value_head.py) | Unverified | Unverified | Unverified | Unverified |
| [test_nash_md_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_nash_md_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_online_dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_online_dpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_orpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_orpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_ppo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_prm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_prm_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_winrate_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_winrate_callback.py) | Unverified | Unverified | Unverified | Unverified |
| [test_xpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_xpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>experimental-trainer (17)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BCOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bco/bco_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [CPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/cpo/cpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [DPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bema_for_ref_model/dpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [GFPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gfpo/gfpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [GKDTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gkd/gkd_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [GOLDTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [GRPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gspo_token/grpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [GRPOWithReplayBufferTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/grpo_with_replay_buffer/grpo_with_replay_buffer_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [KTOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/kto/kto_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [MiniLLMTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/minillm/minillm_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [NashMDTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/nash_md/nash_md_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [ORPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/orpo/orpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [OnlineDPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/online_dpo/online_dpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [PAPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/papo/papo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [PPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [PRMTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/prm/prm_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [XPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/xpo/xpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>function (110)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [accuracy_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/accuracy_rewards.py) | Unverified | Unverified | Unverified | Unverified |
| [add_hooks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [add_response_schema](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [add_skills_subcommands](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | Unverified | Unverified | Unverified | Unverified |
| [apply_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [chunk_list](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | Unverified | Unverified | Unverified | Unverified |
| [clone_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [cmd_install](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | Unverified | Unverified | Unverified | Unverified |
| [cmd_list](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | Unverified | Unverified | Unverified | Unverified |
| [cmd_uninstall](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | Unverified | Unverified | Unverified | Unverified |
| [create_model_from_path](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [create_reference_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [dft_loss](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/sft_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [disable_dropout_in_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [disable_gradient_checkpointing](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [empty_cache](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/generation/vllm_generation.py) | Unverified | Unverified | Unverified | Unverified |
| [ensure_master_addr_port](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [entropy_from_logits](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [extract_logprobs](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/generation/vllm_generation.py) | Unverified | Unverified | Unverified | Unverified |
| [extract_prompt](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [flush_left](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [flush_right](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [forward_masked_logits](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [generate_model_card](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_act_offloading_ctx_manager](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/activation_offloading.py) | Unverified | Unverified | Unverified | Unverified |
| [get_all_parameters](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_comet_experiment_url](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_commands](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/commands/__init__.py) | Unverified | Unverified | Unverified | Unverified |
| [get_config_model_id](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_dataset_column_names](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/dpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [get_git_commit_hash](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_kbit_device_map](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_peft_config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_quantization_config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_soft_overlong_punishment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/other_rewards.py) | Unverified | Unverified | Unverified | Unverified |
| [get_trackio_space_url](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [get_training_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [hash_module](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [identity](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [ignore_seqcls_score_missing_key](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [init_zero_verbose](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [install_skill](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | Unverified | Unverified | Unverified | Unverified |
| [is_chat_template_prefix_preserving](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_conversational](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_conversational_from_value](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_deepspeed_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_fastapi_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_jmespath_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_joblib_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_liger_kernel_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_llm_blender_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_math_verify_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_mergekit_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_pydantic_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_requests_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_unsloth_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_uvicorn_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_vllm_ascend_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_vllm_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [is_weave_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [iter_params](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [launch_training_script](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/accelerate_launcher.py) | Unverified | Unverified | Unverified | Unverified |
| [list_agent_names](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | Unverified | Unverified | Unverified | Unverified |
| [list_skills](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | Unverified | Unverified | Unverified | Unverified |
| [llm_worker](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | Unverified | Unverified | Unverified | Unverified |
| [log_table_to_comet_experiment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [main](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/main.py) | Unverified | Unverified | Unverified | Unverified |
| [make_parser](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py) | Unverified | Unverified | Unverified | Unverified |
| [maybe_apply_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [maybe_convert_to_chatml](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [maybe_extract_prompt](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [maybe_unpair_preference_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [nanmax](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [nanmin](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [nanstd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [pack_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [pad](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [parse_response](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [pil_to_base64](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/generation/vllm_client.py) | Unverified | Unverified | Unverified | Unverified |
| [prepare_deepspeed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [prepare_fsdp](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [prepare_multimodal_messages](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [prepare_multimodal_messages_vllm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [print_env](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py) | Unverified | Unverified | Unverified | Unverified |
| [print_prompt_completions_sample](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [profiling_context](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/extras/profiling.py) | Unverified | Unverified | Unverified | Unverified |
| [profiling_decorator](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/extras/profiling.py) | Unverified | Unverified | Unverified | Unverified |
| [reasoning_accuracy_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/accuracy_rewards.py) | Unverified | Unverified | Unverified | Unverified |
| [remove_hooks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [remove_none_values](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [resolve_accelerate_config_argument](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/accelerate_config.py) | Unverified | Unverified | Unverified | Unverified |
| [resolve_target_path](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | Unverified | Unverified | Unverified | Unverified |
| [selective_log_softmax](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [shuffle_sequence_dict](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [shutdown_event_loop_in_daemon](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [split_pixel_values_by_grid](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [split_tensor_dict](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [start_event_loop_in_daemon](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [suppress_experimental_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [suppress_from_pretrained_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [suppress_seqcls_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [suppress_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [think_format_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/format_rewards.py) | Unverified | Unverified | Unverified | Unverified |
| [truncate_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [uninstall_skill](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | Unverified | Unverified | Unverified | Unverified |
| [unpair_preference_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [unsplit_pixel_values_by_grid](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [unwrap_model_for_generation](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | Unverified | Unverified | Unverified | Unverified |
| [use_adapter](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>test_module (19)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [test_activation_offloading](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_activation_offloading.py) | Unverified | Unverified | Unverified | Unverified |
| [test_callbacks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_callbacks.py) | Unverified | Unverified | Unverified | Unverified |
| [test_chat_template_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_chat_template_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_cli](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli.py) | Unverified | Unverified | Unverified | Unverified |
| [test_cli_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_data_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_distributed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/distributed/test_distributed.py) | Unverified | Unverified | Unverified | Unverified |
| [test_dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_dpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_grpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_grpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_model_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_model_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_reward_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_reward_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_rewards](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rewards.py) | Unverified | Unverified | Unverified | Unverified |
| [test_rich_progress_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rich_progress_callback.py) | Unverified | Unverified | Unverified | Unverified |
| [test_rloo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rloo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_sft_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_sft_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_skills](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills.py) | Unverified | Unverified | Unverified | Unverified |
| [test_skills_cli](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills_cli.py) | Unverified | Unverified | Unverified | Unverified |
| [test_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_vllm_client_server](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_vllm_client_server.py) | Unverified | Unverified | Unverified | Unverified |

</details>


<details>
<summary>trainer (7)</summary>

| Capability / fixed official source | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BaseTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/base_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [DPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/dpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [GRPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/grpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [KTOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/kto_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [RLOOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/rloo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [RewardTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [SFTTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/sft_trainer.py) | Unverified | Unverified | Unverified | Unverified |

</details>

## Discovery and maintenance

Pinned upstream discovery: config=26, documentation=59, example=62, function=156, test_module=38, trainer=24

The [catalog](../upstream/catalog.json) contains overlapping source declarations, documents and test modules, not executed pytest nodes or a support percentage.

CPU/CUDA execution tools exist; ROCm/Ascend runners are not implemented and remain unverified. Tool availability alone is not device acceptance.

Maintain scope/evidence under [support](../support/README.en.md), then regenerate this page. Performance claims need separate acceptance.

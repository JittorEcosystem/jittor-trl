# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Host: 50 passed, 0 skipped. Controlled fixtures, package/import boundaries and tool negative tests only; no numerical or device acceptance.

Official candidate records: 0; recorded node executions: 0. Counts retain each record’s original scope, not L2/L3 acceptance.

Native reference only: 9 official nodes passed; this does not grant candidate support.

Run `python tools/run_host_tests.py`; use [testing and reproduction commands](testing.en.md) for official executions and their limits.

## Acceptance criteria and status meanings

**Unverified** means matching evidence is absent or does not reach the required depth; it does not mean unsupported. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim). These definitions do not add achieved levels or new stored statuses.

| Depth | Required evidence |
|---|---|
| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |
| L1: execution | The actual official API completes without errors on the claimed device. Import/collection alone is insufficient; successful execution does not establish numerical agreement. |
| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare TRL forward outputs, logits, log-probabilities, rewards and loss as applicable. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |
| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |
| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |

**Device placement and zero fallback are mandatory at every applicable level**, not a final badge. Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. A parent-process device probe cannot prove every node or subprocess placement. Host-only checks cannot claim any device level.

`bounded_pass` means only the recorded nodes passed their official assertions. It is not automatically L2/L3, full model-family coverage or support for every configuration. Existing evidence keeps its original scope; the criteria above do not upgrade past results.

## Official tests

38 original test modules. A row is a test target; it does not mean every parameterized node or device has passed.

| Test / example and original path | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [test_distributed — tests/distributed/test_distributed.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/distributed/test_distributed.py) | Unverified | Unverified | Unverified | Unverified |
| [test_bco_trainer — tests/experimental/test_bco_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_bco_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_cpo_trainer — tests/experimental/test_cpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_cpo_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_gkd_trainer — tests/experimental/test_gkd_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gkd_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_gold_trainer — tests/experimental/test_gold_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gold_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_grpo_with_replay_buffer_trainer — tests/experimental/test_grpo_with_replay_buffer_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_grpo_with_replay_buffer_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_gspo_token_trainer — tests/experimental/test_gspo_token_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gspo_token_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_judges — tests/experimental/test_judges.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_judges.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_kto_trainer — tests/experimental/test_kto_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_kto_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_merge_model_callback — tests/experimental/test_merge_model_callback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_merge_model_callback.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_minillm_trainer — tests/experimental/test_minillm_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_minillm_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_modeling_value_head — tests/experimental/test_modeling_value_head.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_modeling_value_head.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_nash_md_trainer — tests/experimental/test_nash_md_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_nash_md_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_online_dpo_trainer — tests/experimental/test_online_dpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_online_dpo_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_orpo_trainer — tests/experimental/test_orpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_orpo_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_ppo_trainer — tests/experimental/test_ppo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_ppo_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_prm_trainer — tests/experimental/test_prm_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_prm_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_utils — tests/experimental/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_utils.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_winrate_callback — tests/experimental/test_winrate_callback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_winrate_callback.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_xpo_trainer — tests/experimental/test_xpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_xpo_trainer.py) (experimental) | Unverified | Unverified | Unverified | Unverified |
| [test_activation_offloading — tests/test_activation_offloading.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_activation_offloading.py) | Unverified | Unverified | Unverified | Unverified |
| [test_callbacks — tests/test_callbacks.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_callbacks.py) | Unverified | Unverified | Unverified | Unverified |
| [test_chat_template_utils — tests/test_chat_template_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_chat_template_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_cli — tests/test_cli.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli.py) | Unverified | Unverified | Unverified | Unverified |
| [test_cli_utils — tests/test_cli_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_data_utils — tests/test_data_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_data_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_dpo_trainer — tests/test_dpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_dpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_grpo_trainer — tests/test_grpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_grpo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_model_utils — tests/test_model_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_model_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_reward_trainer — tests/test_reward_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_reward_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_rewards — tests/test_rewards.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rewards.py) | Unverified | Unverified | Unverified | Unverified |
| [test_rich_progress_callback — tests/test_rich_progress_callback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rich_progress_callback.py) | Unverified | Unverified | Unverified | Unverified |
| [test_rloo_trainer — tests/test_rloo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rloo_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_sft_trainer — tests/test_sft_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_sft_trainer.py) | Unverified | Unverified | Unverified | Unverified |
| [test_skills — tests/test_skills.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills.py) | Unverified | Unverified | Unverified | Unverified |
| [test_skills_cli — tests/test_skills_cli.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills_cli.py) | Unverified | Unverified | Unverified | Unverified |
| [test_utils — tests/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | Unverified | Unverified | Unverified | Unverified |
| [test_vllm_client_server — tests/test_vllm_client_server.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_vllm_client_server.py) | Unverified | Unverified | Unverified | Unverified |

## Official examples

56 official Python scripts with a main entry point or top-level trainer execution. These include training, data preparation and integrations; dependencies, local assets and launch requirements follow their original sources. Configuration files and helpers are not standalone acceptance rows.

| Test / example and original path | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [deepmath_103k — examples/datasets/deepmath_103k.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/deepmath_103k.py) | Unverified | Unverified | Unverified | Unverified |
| [hh-rlhf-helpful-base — examples/datasets/hh-rlhf-helpful-base.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/hh-rlhf-helpful-base.py) | Unverified | Unverified | Unverified | Unverified |
| [llava_instruct_mix — examples/datasets/llava_instruct_mix.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/llava_instruct_mix.py) | Unverified | Unverified | Unverified | Unverified |
| [lm-human-preferences-descriptiveness — examples/datasets/lm-human-preferences-descriptiveness.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-descriptiveness.py) | Unverified | Unverified | Unverified | Unverified |
| [lm-human-preferences-sentiment — examples/datasets/lm-human-preferences-sentiment.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-sentiment.py) | Unverified | Unverified | Unverified | Unverified |
| [math_shepherd — examples/datasets/math_shepherd.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/math_shepherd.py) | Unverified | Unverified | Unverified | Unverified |
| [prm800k — examples/datasets/prm800k.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/prm800k.py) | Unverified | Unverified | Unverified | Unverified |
| [rlaif-v — examples/datasets/rlaif-v.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/rlaif-v.py) | Unverified | Unverified | Unverified | Unverified |
| [tldr — examples/datasets/tldr.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr.py) | Unverified | Unverified | Unverified | Unverified |
| [tldr_preference — examples/datasets/tldr_preference.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr_preference.py) | Unverified | Unverified | Unverified | Unverified |
| [ultrafeedback-prompt — examples/datasets/ultrafeedback-prompt.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback-prompt.py) | Unverified | Unverified | Unverified | Unverified |
| [ultrafeedback — examples/datasets/ultrafeedback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback.py) | Unverified | Unverified | Unverified | Unverified |
| [bco — examples/scripts/bco.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | Unverified | Unverified | Unverified | Unverified |
| [cpo — examples/scripts/cpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | Unverified | Unverified | Unverified | Unverified |
| [dpo_vlm — examples/scripts/dpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [judge_tldr — examples/scripts/evals/judge_tldr.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals/judge_tldr.py) | Unverified | Unverified | Unverified | Unverified |
| [gkd — examples/scripts/gkd.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo_2048 — examples/scripts/grpo_2048.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_2048.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo_agent — examples/scripts/grpo_agent.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo_vlm — examples/scripts/grpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [gspo — examples/scripts/gspo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | Unverified | Unverified | Unverified | Unverified |
| [gspo_vlm — examples/scripts/gspo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [kto — examples/scripts/kto.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py) | Unverified | Unverified | Unverified | Unverified |
| [mpo_vlm — examples/scripts/mpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [nash_md — examples/scripts/nash_md.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | Unverified | Unverified | Unverified | Unverified |
| [train_multi_environment — examples/scripts/nemo_gym/train_multi_environment.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym/train_multi_environment.py) | Unverified | Unverified | Unverified | Unverified |
| [online_dpo — examples/scripts/online_dpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | Unverified | Unverified | Unverified | Unverified |
| [online_dpo_vlm — examples/scripts/online_dpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [browsergym — examples/scripts/openenv/browsergym.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym.py) | Unverified | Unverified | Unverified | Unverified |
| [browsergym_llm — examples/scripts/openenv/browsergym_llm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym_llm.py) | Unverified | Unverified | Unverified | Unverified |
| [catch — examples/scripts/openenv/catch.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/catch.py) | Unverified | Unverified | Unverified | Unverified |
| [echo — examples/scripts/openenv/echo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/echo.py) | Unverified | Unverified | Unverified | Unverified |
| [sudoku — examples/scripts/openenv/sudoku.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/sudoku.py) | Unverified | Unverified | Unverified | Unverified |
| [wordle — examples/scripts/openenv/wordle.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/wordle.py) | Unverified | Unverified | Unverified | Unverified |
| [orpo — examples/scripts/orpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | Unverified | Unverified | Unverified | Unverified |
| [ppo — examples/scripts/ppo/ppo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo.py) | Unverified | Unverified | Unverified | Unverified |
| [ppo_tldr — examples/scripts/ppo/ppo_tldr.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo_tldr.py) | Unverified | Unverified | Unverified | Unverified |
| [prm — examples/scripts/prm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | Unverified | Unverified | Unverified | Unverified |
| [reward_modeling — examples/scripts/reward_modeling.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py) | Unverified | Unverified | Unverified | Unverified |
| [rloo — examples/scripts/rloo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py) | Unverified | Unverified | Unverified | Unverified |
| [rloo_vlm — examples/scripts/rloo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_gemma3 — examples/scripts/sft_gemma3.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_gpt_oss — examples/scripts/sft_gpt_oss.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gpt_oss.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_tiny_aya_tool_calling — examples/scripts/sft_tiny_aya_tool_calling.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_tiny_aya_tool_calling.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_video_llm — examples/scripts/sft_video_llm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_video_llm.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_vlm — examples/scripts/sft_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [sft_vlm_gemma3 — examples/scripts/sft_vlm_gemma3.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm_gemma3.py) | Unverified | Unverified | Unverified | Unverified |
| [xpo — examples/scripts/xpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | Unverified | Unverified | Unverified | Unverified |
| [dpo — trl/scripts/dpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py) | Unverified | Unverified | Unverified | Unverified |
| [env — trl/scripts/env.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo — trl/scripts/grpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/grpo.py) | Unverified | Unverified | Unverified | Unverified |
| [kto — trl/scripts/kto.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/kto.py) | Unverified | Unverified | Unverified | Unverified |
| [reward — trl/scripts/reward.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/reward.py) | Unverified | Unverified | Unverified | Unverified |
| [rloo — trl/scripts/rloo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/rloo.py) | Unverified | Unverified | Unverified | Unverified |
| [sft — trl/scripts/sft.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/sft.py) | Unverified | Unverified | Unverified | Unverified |
| [vllm_serve — trl/scripts/vllm_serve.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | Unverified | Unverified | Unverified | Unverified |

Run the original targets using [testing instructions](testing.en.md). These are execution targets, not a whole-library support percentage.

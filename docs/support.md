# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

Host：50 项通过、0 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试，不是数值或设备验收。

官方候选端记录：0 份；记录内节点执行数：0。计数保留每份记录的原始范围，不等于 L2/L3 验收。

仅原生参考：9 个官方节点通过，不授予候选端支持。

执行 `python tools/run_host_tests.py`；官方测试与复现命令及边界见[测试与验证](testing.md)。

## 验收标准与状态含义

**未验证**表示没有匹配证据，或证据尚未达到所需深度，不等于不支持。**失败**表示实际执行违反了声明的断言；**阻塞**表示前置条件阻止执行；**不适用**必须写明场景理由（例如纯推理声明不要求反向）。这些定义不新增已达成等级或存储状态。

| 深度 | 所需证据 |
|---|---|
| Host | 仅工具、fixture、元数据与打包契约，不是数值或设备验收。 |
| L1：可执行 | 在声明设备上真实调用官方 API，完成且无错误。仅导入或收集测试不足；能运行不代表数值一致。 |
| L2：数值一致 | 独立原生 PyTorch 参考使用相同上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype 和设备。按 TRL 场景比较前向输出、logits、log-probabilities、reward 与 loss。可微或训练声明还必须比较全部相关输入梯度与参数梯度，包括 None/零/NaN/Inf 语义一致。逐 dtype 声明 atol/rtol，不要求逐位相等；纯推理的反向可注明理由后标为不适用。 |
| L3：可训练 | 在 L2 基础上比较多步 loss、参数与优化器状态轨迹；声明保存/恢复能力时，还需验证 save/reload 后继续训练。单次前向反向或仅 loss 下降不足。 |
| L4：性能验收 | 满足所需正确性深度，再用真实规模任务、同步预热测量、峰值内存、独立基线和预先声明的阈值验收；只有计时结果不足。 |

**真实设备 placement 与零 fallback 是各适用等级的共同要求**，不是最后才补的标签。CPU 对比原生 CPU；CUDA、ROCm、Ascend 分别绑定具体实测硬件。父进程探针不能证明每个测试节点或子进程的设备；host 检查不能获得设备等级。

`bounded_pass` 只表示记录中的节点通过其官方断言，不自动代表 L2/L3、完整模型族或所有配置支持。旧证据保持原有范围，不因补充上述标准而升级。

## 官方测试

38 个原始测试模块。每行是可选择的测试目标，不表示其中每个参数化节点或设备均已通过。

| 测试 / 示例及原始路径 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [test_distributed — tests/distributed/test_distributed.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/distributed/test_distributed.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_bco_trainer — tests/experimental/test_bco_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_bco_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cpo_trainer — tests/experimental/test_cpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_cpo_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_gkd_trainer — tests/experimental/test_gkd_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gkd_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_gold_trainer — tests/experimental/test_gold_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gold_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_grpo_with_replay_buffer_trainer — tests/experimental/test_grpo_with_replay_buffer_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_grpo_with_replay_buffer_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_gspo_token_trainer — tests/experimental/test_gspo_token_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gspo_token_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_judges — tests/experimental/test_judges.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_judges.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_kto_trainer — tests/experimental/test_kto_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_kto_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_merge_model_callback — tests/experimental/test_merge_model_callback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_merge_model_callback.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_minillm_trainer — tests/experimental/test_minillm_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_minillm_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_modeling_value_head — tests/experimental/test_modeling_value_head.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_modeling_value_head.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_nash_md_trainer — tests/experimental/test_nash_md_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_nash_md_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_online_dpo_trainer — tests/experimental/test_online_dpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_online_dpo_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_orpo_trainer — tests/experimental/test_orpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_orpo_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_ppo_trainer — tests/experimental/test_ppo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_ppo_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_prm_trainer — tests/experimental/test_prm_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_prm_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_utils — tests/experimental/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_utils.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_winrate_callback — tests/experimental/test_winrate_callback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_winrate_callback.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_xpo_trainer — tests/experimental/test_xpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_xpo_trainer.py) (实验性) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_activation_offloading — tests/test_activation_offloading.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_activation_offloading.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_callbacks — tests/test_callbacks.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_callbacks.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_chat_template_utils — tests/test_chat_template_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_chat_template_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cli — tests/test_cli.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_cli_utils — tests/test_cli_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_data_utils — tests/test_data_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_data_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_dpo_trainer — tests/test_dpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_dpo_trainer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_grpo_trainer — tests/test_grpo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_grpo_trainer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_model_utils — tests/test_model_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_model_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_reward_trainer — tests/test_reward_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_reward_trainer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rewards — tests/test_rewards.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rewards.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rich_progress_callback — tests/test_rich_progress_callback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rich_progress_callback.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_rloo_trainer — tests/test_rloo_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rloo_trainer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_sft_trainer — tests/test_sft_trainer.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_sft_trainer.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_skills — tests/test_skills.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_skills_cli — tests/test_skills_cli.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills_cli.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_utils — tests/test_utils.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [test_vllm_client_server — tests/test_vllm_client_server.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_vllm_client_server.py) | 未验证 | 未验证 | 未验证 | 未验证 |

## 官方示例

56 个带 main 入口或顶层训练调用的官方 Python 脚本，包含训练、数据准备与集成示例；依赖、本地资源与启动方式以原件为准。配置文件和辅助模块不单列为可运行验收项。

| 测试 / 示例及原始路径 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [deepmath_103k — examples/datasets/deepmath_103k.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/deepmath_103k.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [hh-rlhf-helpful-base — examples/datasets/hh-rlhf-helpful-base.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/hh-rlhf-helpful-base.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [llava_instruct_mix — examples/datasets/llava_instruct_mix.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/llava_instruct_mix.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [lm-human-preferences-descriptiveness — examples/datasets/lm-human-preferences-descriptiveness.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-descriptiveness.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [lm-human-preferences-sentiment — examples/datasets/lm-human-preferences-sentiment.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-sentiment.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [math_shepherd — examples/datasets/math_shepherd.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/math_shepherd.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [prm800k — examples/datasets/prm800k.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/prm800k.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [rlaif-v — examples/datasets/rlaif-v.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/rlaif-v.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tldr — examples/datasets/tldr.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [tldr_preference — examples/datasets/tldr_preference.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr_preference.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ultrafeedback-prompt — examples/datasets/ultrafeedback-prompt.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback-prompt.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ultrafeedback — examples/datasets/ultrafeedback.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [bco — examples/scripts/bco.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [cpo — examples/scripts/cpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [dpo_vlm — examples/scripts/dpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [judge_tldr — examples/scripts/evals/judge_tldr.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals/judge_tldr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gkd — examples/scripts/gkd.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [grpo_2048 — examples/scripts/grpo_2048.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_2048.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [grpo_agent — examples/scripts/grpo_agent.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [grpo_vlm — examples/scripts/grpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gspo — examples/scripts/gspo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gspo_vlm — examples/scripts/gspo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [kto — examples/scripts/kto.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [mpo_vlm — examples/scripts/mpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [nash_md — examples/scripts/nash_md.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [train_multi_environment — examples/scripts/nemo_gym/train_multi_environment.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym/train_multi_environment.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [online_dpo — examples/scripts/online_dpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [online_dpo_vlm — examples/scripts/online_dpo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [browsergym — examples/scripts/openenv/browsergym.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [browsergym_llm — examples/scripts/openenv/browsergym_llm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym_llm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [catch — examples/scripts/openenv/catch.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/catch.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [echo — examples/scripts/openenv/echo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/echo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sudoku — examples/scripts/openenv/sudoku.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/sudoku.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [wordle — examples/scripts/openenv/wordle.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/wordle.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [orpo — examples/scripts/orpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ppo — examples/scripts/ppo/ppo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ppo_tldr — examples/scripts/ppo/ppo_tldr.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo_tldr.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [prm — examples/scripts/prm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [reward_modeling — examples/scripts/reward_modeling.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [rloo — examples/scripts/rloo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [rloo_vlm — examples/scripts/rloo_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft_gemma3 — examples/scripts/sft_gemma3.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft_gpt_oss — examples/scripts/sft_gpt_oss.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gpt_oss.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft_tiny_aya_tool_calling — examples/scripts/sft_tiny_aya_tool_calling.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_tiny_aya_tool_calling.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft_video_llm — examples/scripts/sft_video_llm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_video_llm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft_vlm — examples/scripts/sft_vlm.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft_vlm_gemma3 — examples/scripts/sft_vlm_gemma3.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm_gemma3.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [xpo — examples/scripts/xpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [dpo — trl/scripts/dpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [env — trl/scripts/env.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [grpo — trl/scripts/grpo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/grpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [kto — trl/scripts/kto.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/kto.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [reward — trl/scripts/reward.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/reward.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [rloo — trl/scripts/rloo.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/rloo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft — trl/scripts/sft.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/sft.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [vllm_serve — trl/scripts/vllm_serve.py](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | 未验证 | 未验证 | 未验证 | 未验证 |

按[测试说明](testing.md)运行原始目标。以上是待执行的测试与示例，不是整库支持率。

# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

Host：47 项通过、0 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试，不是数值或设备验收。

官方候选端记录：0 份；记录内节点执行数：0。计数保留每份记录的原始范围，不等于 L2/L3 验收。

仅原生参考：9 个官方节点通过，不授予候选端支持。

执行 `python tools/run_host_tests.py`；官方测试与复现命令及边界见[测试与验证](testing.md)。

## 验收标准与状态含义

**未验证**表示没有匹配证据，或证据尚未达到所需深度，不等于不支持。**失败**表示实际执行违反了声明的断言；**阻塞**表示前置条件阻止执行；**不适用**必须写明场景理由（例如纯推理声明不要求反向）。这些定义不新增已达成等级或存储状态。

| 深度 | 所需证据 |
|---|---|
| Host | 仅工具、fixture、元数据与打包契约，不是数值或设备验收。 |
| L1：可执行 | 在声明设备上真实调用官方 API，完成且无错误。仅导入或收集测试不足；能运行不代表数值一致。 |
| L2：数值一致 | 独立原生 PyTorch 参考使用相同上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype 和设备。按场景比较前向输出/logits/loss；指标库比较输出与累积状态。可微或训练声明还必须比较全部相关输入梯度与参数梯度，包括 None/零/NaN/Inf 语义一致。逐 dtype 声明 atol/rtol，不要求逐位相等；纯推理的反向可注明理由后标为不适用。 |
| L3：可训练 | 在 L2 基础上比较多步 loss、参数与优化器状态轨迹；声明保存/恢复能力时，还需验证 save/reload 后继续训练。单次前向反向或仅 loss 下降不足。 |
| L4：性能验收 | 满足所需正确性深度，再用真实规模任务、同步预热测量、峰值内存、独立基线和预先声明的阈值验收；只有计时结果不足。 |

**真实设备 placement 与零 fallback 是各适用等级的共同要求**，不是最后才补的标签。CPU 对比原生 CPU；CUDA、ROCm、Ascend 分别绑定具体实测硬件。父进程探针不能证明每个测试节点或子进程的设备；host 检查不能获得设备等级。

`bounded_pass` 只表示记录中的节点通过其官方断言，不自动代表 L2/L3、完整模型族或所有配置支持。旧证据保持原有范围，不因补充上述标准而升级。

## Adapter 与工具契约检查

以下本仓场景不是上游能力全集。

| 场景 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| 官方训练工具算子<br>Selected utility nodes do not establish trainer or training-loop acceptance. | 未验证 | 未验证 | 未验证 | 未验证 |

## 官方能力范围

10 类、348 个官方来源验收条目。存在交叉，不是支持率分母，也不是所有行为的完整规格。

官方注册表（如有）、指南与测试模块是不同的发现维度。待验收表示尚无 Jittor 证据，不代表上游没有该功能。展开分组可查看完整目录和固定来源。

| 能力分组 / 条目数 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| config (10) | 0 项有节点证据 / 10 项 | 0 项有节点证据 / 10 项 | 0 项有节点证据 / 10 项 | 0 项有节点证据 / 10 项 |
| documentation (59) | 0 项有节点证据 / 59 项 | 0 项有节点证据 / 59 项 | 0 项有节点证据 / 59 项 | 0 项有节点证据 / 59 项 |
| example (61) | 0 项有节点证据 / 61 项 | 0 项有节点证据 / 61 项 | 0 项有节点证据 / 61 项 | 0 项有节点证据 / 61 项 |
| experimental-config (16) | 0 项有节点证据 / 16 项 | 0 项有节点证据 / 16 项 | 0 项有节点证据 / 16 项 | 0 项有节点证据 / 16 项 |
| experimental-function (30) | 0 项有节点证据 / 30 项 | 0 项有节点证据 / 30 项 | 0 项有节点证据 / 30 项 | 0 项有节点证据 / 30 项 |
| experimental-test_module (19) | 0 项有节点证据 / 19 项 | 0 项有节点证据 / 19 项 | 0 项有节点证据 / 19 项 | 0 项有节点证据 / 19 项 |
| experimental-trainer (17) | 0 项有节点证据 / 17 项 | 0 项有节点证据 / 17 项 | 0 项有节点证据 / 17 项 | 0 项有节点证据 / 17 项 |
| function (110) | 0 项有节点证据 / 110 项 | 0 项有节点证据 / 110 项 | 0 项有节点证据 / 110 项 | 0 项有节点证据 / 110 项 |
| test_module (19) | 0 项有节点证据 / 19 项 | 0 项有节点证据 / 19 项 | 0 项有节点证据 / 19 项 | 0 项有节点证据 / 19 项 |
| trainer (7) | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 | 0 项有节点证据 / 7 项 |

<details>
<summary>config (10)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BaseConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/base_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/dpo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DatasetConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DatasetMixtureConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/grpo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [KTOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/kto_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ModelConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/model_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RLOOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/rloo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RewardConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SFTConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/sft_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>documentation (59)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [bco_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/bco_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bema_for_reference_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/bema_for_reference_model.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [callbacks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/callbacks.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chat_template_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/chat_template_utils.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [clis](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/clis.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [community_tutorials](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/community_tutorials.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/cpo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [customization](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/customization.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [data_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/data_utils.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dataset_formats](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/dataset_formats.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepspeed_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/deepspeed_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [distributing_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/distributing_training.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/dpo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [example_overview](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/example_overview.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [experimental_overview](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/experimental_overview.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gfpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gfpo.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gkd_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gkd_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gold_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gold_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/grpo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo_with_replay_buffer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/grpo_with_replay_buffer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gspo_token](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/gspo_token.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [index](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/index.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [installation](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/installation.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [jobs_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/jobs_training.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [judges](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/judges.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kernels_hub](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/kernels_hub.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kto_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/kto_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [liger_kernel_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/liger_kernel_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [lora_without_regret](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/lora_without_regret.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [merge_model_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/merge_model_callback.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [minillm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/minillm_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [model_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/model_utils.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nash_md_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/nash_md_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nemo_gym](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/nemo_gym.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [online_dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/online_dpo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [openenv](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/openenv.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [orpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/orpo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [others](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/others.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [paper_index](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/paper_index.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [papo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/papo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [peft_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/peft_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ppo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/ppo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/prm_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ptt_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/ptt_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [quickstart](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/quickstart.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rapidfire_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/rapidfire_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reducing_memory_usage](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/reducing_memory_usage.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reward_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/reward_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rewards](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/rewards.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rloo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/rloo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [script_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/script_utils.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/sft_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [speeding_up_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/speeding_up_training.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [trackio_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/trackio_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [unsloth_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/unsloth_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [use_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/use_model.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [vllm_integration](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/vllm_integration.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [winrate_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/winrate_callback.md) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/docs/source/xpo_trainer.md) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>example (61)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [alst_ulysses_4gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/alst_ulysses_4gpu.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [bco](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [browsergym](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [browsergym_llm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/browsergym_llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [catch](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/catch.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym/config.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [context_parallel_2gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/context_parallel_2gpu.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepmath_103k](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/deepmath_103k.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepspeed_zero1](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/deepspeed_zero1.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepspeed_zero2](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/deepspeed_zero2.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [deepspeed_zero3](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/deepspeed_zero3.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [echo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/echo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [example_config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/cli_configs/example_config.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fsdp1](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/fsdp1.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [fsdp2](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/fsdp2.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gkd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo_2048](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_2048.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo_agent](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [grpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gspo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [gspo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hh-rlhf-helpful-base](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/hh-rlhf-helpful-base.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [judge_tldr](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals/judge_tldr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [kto](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llava_instruct_mix](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/llava_instruct_mix.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [lm-human-preferences-descriptiveness](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-descriptiveness.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [lm-human-preferences-sentiment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/lm-human-preferences-sentiment.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [math_shepherd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/math_shepherd.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [mpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [multi_gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/multi_gpu.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nash_md](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [online_dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [online_dpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [orpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ppo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ppo_tldr](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo/ppo_tldr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prm800k](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/prm800k.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reward_modeling](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rlaif-v](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/rlaif-v.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rloo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [rloo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft_gemma3](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft_gpt_oss](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gpt_oss.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft_tiny_aya_tool_calling](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_tiny_aya_tool_calling.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft_video_llm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_video_llm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sft_vlm_gemma3](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_vlm_gemma3.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [single_gpu](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/accelerate_configs/single_gpu.yaml) | 待验收 | 待验收 | 待验收 | 待验收 |
| [sudoku](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/sudoku.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tldr](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [tldr_preference](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/tldr_preference.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [train_multi_environment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym/train_multi_environment.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ultrafeedback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ultrafeedback-prompt](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/datasets/ultrafeedback-prompt.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [wordle](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv/wordle.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [xpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>experimental-config (16)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BCOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bco/bco_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [CPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/cpo/cpo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GFPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gfpo/gfpo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GKDConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gkd/gkd_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GOLDConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPOWithReplayBufferConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/grpo_with_replay_buffer/grpo_with_replay_buffer_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [KTOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/kto/kto_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [MergeConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/merge_model_callback.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [MiniLLMConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/minillm/minillm_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [NashMDConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/nash_md/nash_md_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ORPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/orpo/orpo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [OnlineDPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/online_dpo/online_dpo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PAPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/papo/papo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PRMConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/prm/prm_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [XPOConfig](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/xpo/xpo_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>experimental-function (30)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [add_bos_token_if_needed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [add_eos_token_if_needed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [batch_generation](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [build_teacher_inputs_from_texts](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [compute_accuracy](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/prm/prm_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [create_reference_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dummy_reward_func](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/minillm/minillm_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [empty_cache](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [enable_gradient_checkpointing](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [exact_div](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [first_true_indices](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [forward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generate](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generate_rollout_completions](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/openenv/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_global_statistics](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bco/bco_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [log1mexp](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/orpo/orpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [masked_mean](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [masked_var](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [masked_whiten](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [merge_models](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/merge_model_callback.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pad_to_length](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [peft_module_casting_to_bf16](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prepare_model_for_kbit_training](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prepare_peft_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [print_prompt_completions_sample_uld](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [print_rich_table](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [truncate_response](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [truncate_right](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [upload_model_to_hf](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/merge_model_callback.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>experimental-test_module (19)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [test_bco_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_bco_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_cpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_cpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_gkd_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gkd_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_gold_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gold_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_grpo_with_replay_buffer_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_grpo_with_replay_buffer_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_gspo_token_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_gspo_token_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_judges](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_judges.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_kto_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_kto_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_merge_model_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_merge_model_callback.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_minillm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_minillm_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_modeling_value_head](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_modeling_value_head.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_nash_md_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_nash_md_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_online_dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_online_dpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_orpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_orpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_ppo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_prm_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_prm_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_winrate_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_winrate_callback.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_xpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/experimental/test_xpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>experimental-trainer (17)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BCOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bco/bco_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [CPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/cpo/cpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/bema_for_ref_model/dpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GFPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gfpo/gfpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GKDTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gkd/gkd_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GOLDTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gold/gold_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/gspo_token/grpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPOWithReplayBufferTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/grpo_with_replay_buffer/grpo_with_replay_buffer_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [KTOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/kto/kto_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [MiniLLMTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/minillm/minillm_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [NashMDTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/nash_md/nash_md_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ORPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/orpo/orpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [OnlineDPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/online_dpo/online_dpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PAPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/papo/papo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/ppo/ppo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [PRMTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/prm/prm_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [XPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/experimental/xpo/xpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>function (110)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [accuracy_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/accuracy_rewards.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [add_hooks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [add_response_schema](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [add_skills_subcommands](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [apply_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [chunk_list](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [clone_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cmd_install](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cmd_list](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [cmd_uninstall](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/cli.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [create_model_from_path](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [create_reference_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [dft_loss](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/sft_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [disable_dropout_in_model](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [disable_gradient_checkpointing](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [empty_cache](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/generation/vllm_generation.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ensure_master_addr_port](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [entropy_from_logits](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [extract_logprobs](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/generation/vllm_generation.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [extract_prompt](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [flush_left](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [flush_right](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [forward_masked_logits](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [generate_model_card](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_act_offloading_ctx_manager](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/activation_offloading.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_all_parameters](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_comet_experiment_url](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_commands](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/commands/__init__.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_config_model_id](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_dataset_column_names](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/dpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_git_commit_hash](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_kbit_device_map](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_peft_config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_quantization_config](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_soft_overlong_punishment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/other_rewards.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_trackio_space_url](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [get_training_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [hash_module](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [identity](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [ignore_seqcls_score_missing_key](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [init_zero_verbose](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [install_skill](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_chat_template_prefix_preserving](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_conversational](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_conversational_from_value](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_deepspeed_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_fastapi_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_jmespath_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_joblib_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_liger_kernel_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_llm_blender_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_math_verify_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_mergekit_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_pydantic_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_requests_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_unsloth_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_uvicorn_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_vllm_ascend_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_vllm_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [is_weave_available](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [iter_params](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [launch_training_script](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/accelerate_launcher.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [list_agent_names](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [list_skills](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [llm_worker](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [log_table_to_comet_experiment](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [main](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/main.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [make_parser](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [maybe_apply_chat_template](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [maybe_convert_to_chatml](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [maybe_extract_prompt](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [maybe_unpair_preference_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nanmax](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nanmin](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [nanstd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pack_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pad](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [parse_response](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/chat_template_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [pil_to_base64](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/generation/vllm_client.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prepare_deepspeed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prepare_fsdp](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prepare_multimodal_messages](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [prepare_multimodal_messages_vllm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [print_env](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [print_prompt_completions_sample](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [profiling_context](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/extras/profiling.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [profiling_decorator](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/extras/profiling.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [reasoning_accuracy_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/accuracy_rewards.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [remove_hooks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [remove_none_values](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [resolve_accelerate_config_argument](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/cli/accelerate_config.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [resolve_target_path](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [selective_log_softmax](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [shuffle_sequence_dict](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [shutdown_event_loop_in_daemon](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [split_pixel_values_by_grid](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [split_tensor_dict](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [start_event_loop_in_daemon](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [suppress_experimental_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [suppress_from_pretrained_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [suppress_seqcls_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [suppress_warning](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/import_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [think_format_reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/rewards/format_rewards.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [truncate_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [uninstall_skill](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/skills/skills.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [unpair_preference_dataset](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [unsplit_pixel_values_by_grid](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [unwrap_model_for_generation](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/models/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [use_adapter](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>test_module (19)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [test_activation_offloading](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_activation_offloading.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_callbacks](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_callbacks.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_chat_template_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_chat_template_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_cli](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_cli_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_cli_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_data_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_data_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_distributed](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/distributed/test_distributed.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_dpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_dpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_grpo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_grpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_model_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_model_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_reward_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_reward_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_rewards](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rewards.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_rich_progress_callback](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rich_progress_callback.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_rloo_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_rloo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_sft_trainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_sft_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_skills](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_skills_cli](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_skills_cli.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_utils](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_utils.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [test_vllm_client_server](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/tests/test_vllm_client_server.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>


<details>
<summary>trainer (7)</summary>

| 能力 / 固定官方依据 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [BaseTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/base_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [DPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/dpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [GRPOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/grpo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [KTOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/kto_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RLOOTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/rloo_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [RewardTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/reward_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |
| [SFTTrainer](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/trainer/sft_trainer.py) | 待验收 | 待验收 | 待验收 | 待验收 |

</details>

## 发现目录与维护

固定上游自动发现：config=26, documentation=59, example=62, function=156, test_module=38, trainer=24

[目录](../upstream/catalog.json) 包含可能重叠的源码声明、文档与测试模块，不是已执行 pytest 节点或支持率。

目前有 CPU/CUDA 执行工具；ROCm/Ascend 执行器尚未实现，保持未验证。工具可用不等于设备验收。

在 [support](../support/README.md) 维护范围与证据，再生成本页。性能声明需要单独验收。

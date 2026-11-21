# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。

点击芯片状态查看已测配置与结果。

[验证记录](validation.md) · [验收标准与复现](testing.md#acceptance-criteria)

| 项目 | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|
| [单测](testing.md) | [部分验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [部分验证](validation.md#unit-tests) |
| [监督微调（SFT）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/sft_gemma3.py) | [部分验证](validation.md#examples-scripts-sft-gemma3-py) | [未验证](validation.md#examples-scripts-sft-gemma3-py) | [部分验证](validation.md#examples-scripts-sft-gemma3-py) |
| [直接偏好优化（DPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/dpo_vlm.py) | [部分验证](validation.md#examples-scripts-dpo-vlm-py) | [未验证](validation.md#examples-scripts-dpo-vlm-py) | [部分验证](validation.md#examples-scripts-dpo-vlm-py) |
| [组相对策略优化（GRPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/grpo_agent.py) | [部分验证](validation.md#examples-scripts-grpo-agent-py) | [未验证](validation.md#examples-scripts-grpo-agent-py) | [部分验证](validation.md#examples-scripts-grpo-agent-py) |
| [奖励模型训练](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/reward_modeling.py) | [部分验证](validation.md#examples-scripts-reward-modeling-py) | [未验证](validation.md#examples-scripts-reward-modeling-py) | [部分验证](validation.md#examples-scripts-reward-modeling-py) |
| [近端策略优化（PPO）](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo) | [部分验证](validation.md#examples-scripts-ppo) | [未验证](validation.md#examples-scripts-ppo) | [部分验证](validation.md#examples-scripts-ppo) |
| [广义知识蒸馏（GKD）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | [部分验证](validation.md#examples-scripts-gkd-py) | [未验证](validation.md#examples-scripts-gkd-py) | [部分验证](validation.md#examples-scripts-gkd-py) |
| [训练数据准备](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets) | [未验证](validation.md#examples-datasets) | [未验证](validation.md#examples-datasets) | [未验证](validation.md#examples-datasets) |
| [KTO 偏好优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/kto.py) | [部分验证](validation.md#examples-scripts-kto-py) | [未验证](validation.md#examples-scripts-kto-py) | [部分验证](validation.md#examples-scripts-kto-py) |
| [留一法策略优化（RLOO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/rloo.py) | [部分验证](validation.md#examples-scripts-rloo-py) | [未验证](validation.md#examples-scripts-rloo-py) | [部分验证](validation.md#examples-scripts-rloo-py) |
| [在线 DPO 偏好优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | [部分验证](validation.md#examples-scripts-online-dpo-py) | [未验证](validation.md#examples-scripts-online-dpo-py) | [部分验证](validation.md#examples-scripts-online-dpo-py) |
| [组序列策略优化（GSPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | [部分验证](validation.md#examples-scripts-gspo-py) | [未验证](validation.md#examples-scripts-gspo-py) | [部分验证](validation.md#examples-scripts-gspo-py) |
| [过程奖励模型训练](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | [部分验证](validation.md#examples-scripts-prm-py) | [未验证](validation.md#examples-scripts-prm-py) | [部分验证](validation.md#examples-scripts-prm-py) |
| [BCO 二元分类优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | [部分验证](validation.md#examples-scripts-bco-py) | [未验证](validation.md#examples-scripts-bco-py) | [部分验证](validation.md#examples-scripts-bco-py) |
| [CPO 对比偏好优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | [部分验证](validation.md#examples-scripts-cpo-py) | [未验证](validation.md#examples-scripts-cpo-py) | [部分验证](validation.md#examples-scripts-cpo-py) |
| [ORPO 偏好优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | [部分验证](validation.md#examples-scripts-orpo-py) | [未验证](validation.md#examples-scripts-orpo-py) | [部分验证](validation.md#examples-scripts-orpo-py) |
| [多模态混合偏好优化（MPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | [部分验证](validation.md#examples-scripts-mpo-vlm-py) | [未验证](validation.md#examples-scripts-mpo-vlm-py) | [部分验证](validation.md#examples-scripts-mpo-vlm-py) |
| [Nash-MD 偏好优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | [部分验证](validation.md#examples-scripts-nash-md-py) | [未验证](validation.md#examples-scripts-nash-md-py) | [部分验证](validation.md#examples-scripts-nash-md-py) |
| [探索式偏好优化（XPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | [部分验证](validation.md#examples-scripts-xpo-py) | [未验证](validation.md#examples-scripts-xpo-py) | [部分验证](validation.md#examples-scripts-xpo-py) |
| [模型输出评估](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals) | [未验证](validation.md#examples-scripts-evals) | [未验证](validation.md#examples-scripts-evals) | [未验证](validation.md#examples-scripts-evals) |
| [OpenEnv 环境训练](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv) | [部分验证](validation.md#examples-scripts-openenv) | [未验证](validation.md#examples-scripts-openenv) | [部分验证](validation.md#examples-scripts-openenv) |
| [NeMo Gym 环境训练](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym) | [部分验证](validation.md#examples-scripts-nemo-gym) | [未验证](validation.md#examples-scripts-nemo-gym) | [部分验证](validation.md#examples-scripts-nemo-gym) |

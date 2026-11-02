# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

部分验证仅覆盖已记录配置；未验证表示暂无充分证据。点击芯片状态查看详情。示例选取代表配置，不要求跑完所有脚本。

[验证记录](validation.md) · [验收标准与复现](testing.md#acceptance-criteria)

| 项目 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) |
| [二元分类偏好优化（BCO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | [未验证](validation.md#bco) | [未验证](validation.md#bco) | [未验证](validation.md#bco) | [未验证](validation.md#bco) |
| [对比偏好优化（CPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | [未验证](validation.md#cpo) | [未验证](validation.md#cpo) | [未验证](validation.md#cpo) | [未验证](validation.md#cpo) |
| [直接偏好优化（DPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py) | [未验证](validation.md#dpo) | [未验证](validation.md#dpo) | [未验证](validation.md#dpo) | [未验证](validation.md#dpo) |
| [运行环境检查](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py) | [未验证](validation.md#env) | [未验证](validation.md#env) | [未验证](validation.md#env) | [未验证](validation.md#env) |
| [训练数据准备](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets) | [未验证](validation.md#examples-datasets) | [未验证](validation.md#examples-datasets) | [未验证](validation.md#examples-datasets) | [未验证](validation.md#examples-datasets) |
| [模型输出评估](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals) | [未验证](validation.md#examples-scripts-evals) | [未验证](validation.md#examples-scripts-evals) | [未验证](validation.md#examples-scripts-evals) | [未验证](validation.md#examples-scripts-evals) |
| [NeMo Gym 环境训练](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym) | [未验证](validation.md#examples-scripts-nemo-gym) | [未验证](validation.md#examples-scripts-nemo-gym) | [未验证](validation.md#examples-scripts-nemo-gym) | [未验证](validation.md#examples-scripts-nemo-gym) |
| [OpenEnv 环境训练](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv) | [未验证](validation.md#examples-scripts-openenv) | [未验证](validation.md#examples-scripts-openenv) | [未验证](validation.md#examples-scripts-openenv) | [未验证](validation.md#examples-scripts-openenv) |
| [近端策略优化（PPO）](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo) | [未验证](validation.md#examples-scripts-ppo) | [未验证](validation.md#examples-scripts-ppo) | [未验证](validation.md#examples-scripts-ppo) | [未验证](validation.md#examples-scripts-ppo) |
| [广义知识蒸馏（GKD）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | [未验证](validation.md#gkd) | [未验证](validation.md#gkd) | [未验证](validation.md#gkd) | [未验证](validation.md#gkd) |
| [组相对策略优化（GRPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/grpo.py) | [未验证](validation.md#grpo) | [未验证](validation.md#grpo) | [未验证](validation.md#grpo) | [未验证](validation.md#grpo) |
| [组序列策略优化（GSPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | [未验证](validation.md#gspo) | [未验证](validation.md#gspo) | [未验证](validation.md#gspo) | [未验证](validation.md#gspo) |
| [Kahneman–Tversky 偏好优化（KTO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/kto.py) | [未验证](validation.md#kto) | [未验证](validation.md#kto) | [未验证](validation.md#kto) | [未验证](validation.md#kto) |
| [多模态混合偏好优化（MPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | [未验证](validation.md#mpo-vlm) | [未验证](validation.md#mpo-vlm) | [未验证](validation.md#mpo-vlm) | [未验证](validation.md#mpo-vlm) |
| [Nash-MD 偏好优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | [未验证](validation.md#nash-md) | [未验证](validation.md#nash-md) | [未验证](validation.md#nash-md) | [未验证](validation.md#nash-md) |
| [在线直接偏好优化](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | [未验证](validation.md#online-dpo) | [未验证](validation.md#online-dpo) | [未验证](validation.md#online-dpo) | [未验证](validation.md#online-dpo) |
| [优势比偏好优化（ORPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | [未验证](validation.md#orpo) | [未验证](validation.md#orpo) | [未验证](validation.md#orpo) | [未验证](validation.md#orpo) |
| [过程奖励模型训练](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | [未验证](validation.md#prm) | [未验证](validation.md#prm) | [未验证](validation.md#prm) | [未验证](validation.md#prm) |
| [奖励模型训练](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/reward.py) | [未验证](validation.md#reward) | [未验证](validation.md#reward) | [未验证](validation.md#reward) | [未验证](validation.md#reward) |
| [留一基线策略优化（RLOO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/rloo.py) | [未验证](validation.md#rloo) | [未验证](validation.md#rloo) | [未验证](validation.md#rloo) | [未验证](validation.md#rloo) |
| [监督微调（SFT）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/sft.py) | [未验证](validation.md#sft) | [未验证](validation.md#sft) | [未验证](validation.md#sft) | [未验证](validation.md#sft) |
| [vLLM 推理服务](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | [未验证](validation.md#vllm-serve) | [未验证](validation.md#vllm-serve) | [未验证](validation.md#vllm-serve) | [未验证](validation.md#vllm-serve) |
| [探索偏好优化（XPO）](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | [未验证](validation.md#xpo) | [未验证](validation.md#xpo) | [未验证](validation.md#xpo) | [未验证](validation.md#xpo) |

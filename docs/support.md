# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

Host：53 项通过、0 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试，不是数值或设备验收。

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

## 支持表

单测合并为一项，具体节点与执行范围见测试说明；选定节点通过只表示部分覆盖，不表示全套单测通过。example 按任务目录汇总；平铺的训练脚本按训练任务归组，模型与环境变体保留在源码记录中。

示例任务按事先选定的代表配置验收，不要求目录下所有脚本都运行。记录实际脚本、模型、精度和芯片；未选配置或硬件不足的配置保留未验证，不阻塞已选配置验收。表中的“部分”描述覆盖范围，不等于代表配置验收失败，已测结果也不外推到其他模型或芯片。

| 项目 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [bco](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [cpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [env](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/datasets](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/scripts/evals](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/scripts/nemo_gym](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/scripts/openenv](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv) | 未验证 | 未验证 | 未验证 | 未验证 |
| [examples/scripts/ppo](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gkd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [grpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/grpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [gspo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [kto](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/kto.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [mpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [nash_md](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [online_dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [orpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [prm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/reward.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [rloo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/rloo.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sft](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/sft.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [vllm_serve](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [xpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | 未验证 | 未验证 | 未验证 | 未验证 |

按[测试说明](testing.md)运行原始目标。以上是待执行的测试与示例，不是整库支持率。

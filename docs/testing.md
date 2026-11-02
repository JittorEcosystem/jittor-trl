# 测试与验证

[English](testing.en.md)

host 门禁只检查工具和元数据，不导入原生 Jittor：`python tools/run_host_tests.py`。

```bash
python -m pip install -r requirements/upstream.txt
python tools/run_upstream_tests.py --backend jittor --device cpu --suite smoke --evidence "$STATE/official-candidate.json"
# In an independent native PyTorch environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite smoke --evidence "$STATE/official-oracle.json"
```

`suite smoke` 选择官方 TestPad；`sft`、`dpo`、`grpo` 对应完整官方 trainer 测试文件，可能需要已缓存模型和可选依赖，不保证能离线跑全。可在命令尾部指定原始 pytest node。原件、断言、fixtures 不改写。执行前核对已安装 TRL 完整 Python 文件集合与哈希；仅把测试和配置复制到外部临时目录，不从 snapshot 导入 TRL。清除继承 pytest 插件与 addopts；显式启用原测试使用的 datadir 插件。

所有 skip/xfail 或仅收集不能通过 runner。支持导入要求每个节点完整 setup/call/teardown 通过、匹配源码/版本/设备/硬件、无回退。父进程探针不证明每个测试或子进程 placement；应逐节点审查。官方断言通过也不自动成为 L2 对拍或 L3 训练验收，需独立原生参考运行、相同输入/参数及比较规格。

[支持记录](../support/README.md) · [当前支持](support.md)

当前官方 runner 只产生 `host-execution`，即使有设备探针也一样。这类记录在所有设备上均被支持导入拒绝。未来专用验收 harness 必须实际证明每个节点 placement，再产生 `node-device-verified` 和 `node_devices`；手工改字段不构成证据。目前尚无这样的硬件验收。

原生参考实测：PyTorch 2.11.0+cpu 与固定配套版本在 CPU 上通过 9 个官方 TestPad 节点；log-probs 算子完成 1×8×32、预热 1 次、测量 2 次的微型入口检查。这些只证明原生入口可执行，不是有意义的性能数字或候选端支持。当前参考摘要与原始结果哈希保存在 support/results.json。

支持表将官方单测合并为一项。详细范围见[原始测试](../upstream/trl/tests)和[验证明细](validation.md#unit-tests)，实际执行范围保留在[执行摘要](validation.md#execution-results)中。

## 示例的代表配置

运行任务前选定脚本与配置：具体模型/checkpoint、输入规模、dtype、芯片、目标验收等级和容差，并使用相同配置的原生参考进行比较。选择当前硬件能跑的小模型即可；更大模型放不下，不算已选配置的运行失败。

分别记录通过、失败、阻塞和未验证的配置，以及实际命令和证据。选定配置满足对应等级即可完成该范围的验收，不要求目录内所有脚本都跑完。其他模型、精度和芯片组合继续标为未验证；支持表的“部分”覆盖标签不否定代表配置的验收结果。身份检查或仅节点断言的证据仍不能替代目标等级要求的数值/训练验证。

<a id="acceptance-criteria"></a>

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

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

支持表将官方单测合并为一项。详细范围见[原始测试](../upstream/trl/tests)和[逐目标记录](../support/scope.json)，实际执行范围保留在[结果记录](../support/results.json)中。

## 示例的代表配置

运行任务前选定脚本与配置：具体模型/checkpoint、输入规模、dtype、芯片、目标验收等级和容差，并使用相同配置的原生参考进行比较。选择当前硬件能跑的小模型即可；更大模型放不下，不算已选配置的运行失败。

分别记录通过、失败、阻塞和未验证的配置，以及实际命令和证据。选定配置满足对应等级即可完成该范围的验收，不要求目录内所有脚本都跑完。其他模型、精度和芯片组合继续标为未验证；支持表的“部分”覆盖标签不否定代表配置的验收结果。身份检查或仅节点断言的证据仍不能替代目标等级要求的数值/训练验证。

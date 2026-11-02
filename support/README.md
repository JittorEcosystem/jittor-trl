# 支持记录

[English](README.en.md)

`scope.json`：官方测试与可运行示例目标；`results.json`：当前验收；`upstream-suites.json`：原始测试选择；`case.template.json`：新增场景模板。只有真实候选端记录可以授予指定节点通过，原生参考和host测试不能。

```bash
python tools/support_matrix.py --record "$STATE/device-acceptance.json" --case official:test:tests/test_utils.py --device cpu --hardware HARDWARE_FROM_RECORD
python tools/support_matrix.py --update
```

硬件必须等于实测字段，来源/版本/全部节点生命周期必须匹配。示例目标如要导入测试证据，需补充审查过的原始测试映射。新条目未验证；保留旧证据与limitations；来源消失需显式审查删除，来源变化的已验收条目阻断刷新。普通CI拒绝缺行和过期表。示例的 limitations 会出现在验证文档；测试明细及限制保留在记录中，支持表仅汇总“单测”。原始日志留仓外；历史由Git管理。

当前官方 runner 只产生 `host-execution`，即使有设备探针也一样。这类记录在所有设备上均被支持导入拒绝。未来专用验收 harness 必须实际证明每个节点 placement，再产生 `node-device-verified` 和 `node_devices`；手工改字段不构成证据。目前尚无这样的硬件验收。

支持页按任务目录聚合示例；平铺的训练脚本按公开训练任务（如 SFT）归组，优先链接对应 CLI 入口。所有脚本变体与证据仍在 scope.json 中独立维护。

<a id="validation-template"></a>

## 验证模板

支持页仅保留简短状态说明、文档链接和矩阵。测试统计放验证文档，验收与复现规则放测试说明。`tasks.json` 只保存简短的中英文任务名，键必须与实际任务完全一致，不允许填写状态；设备结论仍以原有范围与执行记录为唯一来源。

`python tools/support_matrix.py --update` 同时生成中英文支持页与验证页。不带参数时，CI 拒绝任一生成页漂移；测试校验名称、锚点和证据边界。禁止手改生成状态、日期报告或随意追加流水账。其他仓复用结构，不复制本仓证据。

每个任务固定一个锚点和设备表：选定范围、结果、证据、未覆盖配置。计划可写在 backend 的 `selection` 中，但不授予通过；导入实际结果仍须满足原有严格源码、设备、节点校验。host 与原生参考结果独立展示，不充当 Jittor 验收。任务证据链接指向可读执行摘要，机器记录留在本维护目录中。

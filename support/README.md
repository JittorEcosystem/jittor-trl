# 支持记录

[English](README.en.md)

`scope.json`：官方测试与可运行示例目标；`results.json`：当前验收；`upstream-suites.json`：原始测试选择；`case.template.json`：新增场景模板。指定节点的通过状态须绑定真实候选端记录。

```bash
python tools/support_matrix.py --record "$STATE/device-acceptance.json" --case official:test:tests/test_utils.py --device cpu --hardware HARDWARE_FROM_RECORD
python tools/support_matrix.py --update
```

硬件必须等于实测字段，来源/版本/全部节点生命周期必须匹配。示例目标如要导入测试证据，需补充审查过的原始测试映射。新条目未验证；保留旧证据与limitations；来源消失需显式审查删除，来源变化的已验收条目阻断刷新。普通CI拒绝缺行和过期表。示例的 limitations 会出现在验证文档；测试明细及限制保留在记录中，支持表仅汇总“单测”。原始日志留仓外；历史由Git管理。

设备验收要求 `node-device-verified` 证据，见[测试说明](../docs/testing.md)。

支持页按具体任务目录聚合示例，不能把 scripts、notebooks 等容器目录当成一个任务。平铺脚本和 Notebook 按算法（如 SFT、DPO、GRPO）归组，链接实际存在的代表示例文件；同算法的模型变体保留在该项中。新增算法必须显式分类。所有脚本变体与证据仍在 scope.json 中独立维护。

<a id="validation-template"></a>

## 验证模板

支持页仅保留简短状态说明、文档链接和矩阵。测试统计放验证文档，验收与复现规则放测试说明。`tasks.json` 保存简短的中英文任务名，键必须与实际任务完全一致，不允许填写状态；设备结论仍以原有范围与执行记录为唯一来源。

`python tools/support_matrix.py --update` 同时生成中英文支持页与验证页。不带参数时，CI 拒绝任一生成页漂移；测试校验名称、锚点和证据边界。禁止手改生成状态、日期报告或随意追加流水账。

每个任务固定一个锚点和设备表：选定范围、结果、证据、未覆盖配置。计划写在 backend 的 `selection` 中；导入实际结果仍须满足原有严格源码、设备、节点校验。host、原生参考和候选端分别记录。任务证据链接指向可读执行摘要，机器记录留在本维护目录中。

`tasks.json` 的键顺序是人工任务优先级的唯一来源：单测第一，其余依次为常用核心任务、扩展、规模化与专项场景。双语支持页与验证页保持同序。新增任务须明确安排位置，不按名称或验证状态排序。

训练支持表展示 NVIDIA / CUDA、AMD / ROCm 和 Ascend。CPU 测试及已有 CPU 证据保留在验证记录中。示例不要求先通过 CPU 验收：可直接在目标设备执行选定配置，与相同硬件上的独立原生参考对拍，保持数值、梯度及零 fallback 验收要求。

验证页仅为已登记 CPU 配置、结果或执行证据显示 CPU 行，不为每个任务添加空的 CPU 验收项。

任务边界按具体场景维护；同场景的模型、芯片和启动配置合并。`tools/task_sources.py` 记录完整脚本归属，新脚本需先审查场景，再更新清单与双语名称。任务顺序以 `tasks.json` 为准：常用核心任务、扩展功能、规模化、专项与测速。

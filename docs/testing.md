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

所有 skip/xfail 或仅收集不能通过 runner。支持导入要求每个节点完整 setup/call/teardown 通过、匹配源码/版本/设备/硬件、无回退。逐节点和子进程审查设备放置；数值验收使用独立原生参考及相同输入/参数的比较规格。

[支持记录](../support/README.md) · [当前支持](support.md)

普通官方 runner 记录 `host-execution`。对无训练 worker 的官方 `TestPad`，可额外使用 `--verify-pad-device`：它将默认设备设为所选设备，逐节点检查 `torch.tensor` 结果及 `pad` 的输入、输出设备；Jittor 张量还会同步并核查实际驻留和后端派发。结束后恢复原默认设备。仅当每个收集的节点都有观测结果时才生成 `node-device-verified` 和 `node_devices`；原始测试和断言不修改。此选项只接受 `TestPad` 节点，不证明其他测试、Trainer、梯度或多进程 worker 的设备执行。数值和训练等级仍需独立的相同输入对照及专用证据。

原生参考实测：PyTorch 2.11.0+cpu 与固定配套版本在 CPU 上通过 9 个官方 TestPad 节点；log-probs 算子完成 1×8×32、预热 1 次、测量 2 次的微型入口检查。当前参考摘要与原始结果哈希保存在 support/results.json。

支持表将官方单测合并为一项。详细范围见[原始测试](../upstream/trl/tests)和[验证明细](validation.md#unit-tests)，实际执行范围保留在[执行摘要](validation.md#execution-results)中。

<a id="acceptance-criteria"></a>

## 验收标准与状态含义

未验证表示匹配证据缺失或不完整；不支持表示已知限制；阻塞表示前置条件阻止执行；失败记录违反断言的结果。不适用须说明场景理由。“部分”描述选定配置的实测覆盖范围。

| 层级 | 所需证据 |
|---|---|
| Host | 工具、fixture、元数据与打包契约。 |
| L1：可执行 | 官方 API 在声明设备上成功完成执行。 |
| L2：数值一致 | 独立原生 PyTorch 使用相同上游版本、checkpoint、全部参数/buffers、输入、seed、dtype 和设备。比较相关 TRL 输出/logits/log-probabilities/reward/loss 及所有有意义的输入梯度和参数梯度，包括 None/零/NaN/Inf 语义。逐 dtype 声明 atol/rtol。推理或不可微输入须说明 backward 不适用的理由。 |
| L3：可训练 | 在 L2 基础上核对多步 loss、参数与优化器状态轨迹；声明 checkpoint 能力时验证保存、恢复及继续训练。 |
| L4：性能验收 | 达到所需正确性深度后，以真实任务规模、同步预热测量、峰值内存、独立基线和预先声明的阈值验收。 |

### 代表配置验收

执行前选择当前硬件可运行的脚本与模型/checkpoint，记录脚本、checkpoint、输入形状、seed、dtype、设备、容差、目标等级及候选端/参考端命令，与同配置的独立原生 PyTorch 对照。

验收覆盖选定配置；其他模型、精度、设备和脚本保持未验证。超出显存的大模型可暂不选择，先验收可运行的小模型。“部分”覆盖保留代表配置已验收的结果。选定配置实际出现的失败须记录并解决。

各运行等级均要求工作负载逐节点及 worker 位于声明硬件，并且零 fallback。CPU、CUDA、ROCm、Ascend 分别使用相同物理硬件上的独立参考。通用 runner 记录父进程放置；设备验收还需逐节点和 worker 证据。

`bounded_pass` 记录列出节点的官方断言通过结果。

训练支持表展示 NVIDIA / CUDA、AMD / ROCm 和 Ascend。CPU 测试及已有 CPU 证据保留在验证记录中。示例不要求先通过 CPU 验收：可直接在目标设备执行选定配置，与相同硬件上的独立原生参考对拍，保持数值、梯度及零 fallback 验收要求。

验证页仅为已登记 CPU 配置、结果或执行证据显示 CPU 行，不为每个任务添加空的 CPU 验收项。

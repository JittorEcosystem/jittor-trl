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

### API 训练轨迹

`tools/training_parity.py`、`tools/training_vlm.py` 和 `tools/training_ppo.py` 使用未改写的官方 Trainer API，分别记录文本、图文及 PPO 的代表配置。它们不等于执行支持表链接中的示例脚本。两端独立进程共享导出的全部初始参数和 buffers；数据顺序固定，逐步记录输入、模型输出、loss、梯度、更新后参数和 SGD momentum。图文配置还检查像素输入梯度。每个工作张量检查 CUDA 放置，候选端检查实际驻留、派发和零回退。 图文轨迹缺少任一步的像素输入、模型 logits 或像素梯度都会拒绝导入；两端传给训练器计算 loss 的像素必须逐元素一致。

FP32 对照预先使用 `atol=1e-5, rtol=1e-4`。固定 rollout 与约束贪心生成分别注明，不据此声明随机采样、外部环境或服务训练已验收。随机微型模型和合成数据只验证实现；不验证预训练模型效果。每份记录绑定脚本哈希和数据摘要。

```bash
# In independent native/candidate environments on the same CUDA hardware:
python tools/training_parity.py --backend torch --algorithm sft --initial "$STATE/initial.npz" --output "$STATE/reference"
python tools/training_parity.py --backend jittor --algorithm sft --initial "$STATE/initial.npz" --output "$STATE/candidate"
python tools/training_evidence.py "$STATE/reference" "$STATE/candidate" --output "$STATE/api-acceptance.json"
python tools/support_matrix.py --training-record "$STATE/api-acceptance.json"
```

`api_bounded_pass` 与官方测试的 `bounded_pass` 使用独立证据协议和记录集合；支持表均显示部分验证，验证页明确 API 范围、未覆盖项、误差和训练步数。源码模式先导入 Jittor 的入口须显式启用 `jittor_trl.arm()`；本训练环境同时显式启用 Accelerate 导入所需的 `jittor_deepspeed.arm()`，不因此声明 DeepSpeed engine 已验证。

训练支持表展示 NVIDIA / CUDA、AMD / ROCm 和 Ascend。CPU 测试及已有 CPU 证据保留在验证记录中。示例不要求先通过 CPU 验收：可直接在目标设备执行选定配置，与相同硬件上的独立原生参考对拍，保持数值、梯度及零 fallback 验收要求。

验证页仅为已登记 CPU 配置、结果或执行证据显示 CPU 行，不为每个任务添加空的 CPU 验收项。

### 真实 Gemma 4 图文训练轨迹

`tools/real_model_vision_trajectory.py` 用于 Gemma 4 E2B 的三步 FP32 图文 DPO 或 MPO 对拍。参考端与候选端在同一个单 GPU Slurm 作业内依次运行，使用同一个本地 checkpoint，固定的图像及偏好样本，以及包含图像坐标修复的 TRL 0.29.1 源码和已审计的 Transformers 5.9.0。两端各自在 CUDA 上初始化生成式的五个音频和文本位置缓冲区。只训练视觉投影层，事先计算参考分数。`capture --help` 列出源码和结果路径参数，`compare` 检查初始参数、输入、logits、loss、梯度和 SGD 动量。将记录保存在仓库外。

### 环境与 CPU 工作流

`training_environment.py` 在独立的 OpenEnv Python 环境中启动真实 OpenSpiel Catch 服务，使用当前 CUDA 策略选择合法动作，再用终局奖励训练 GRPO。观测编码、环境 token 的 `env_mask`、正负奖励的 seed 选择及全部训练轨迹都属于限定配置；不由此声明原始示例、其它环境或任务质量通过。

当前 OpenEnv 的旧 OpenSpiel `reset()` 接口不会把 HTTP 请求中的 seed 传给游戏随机数生成器。验证 worker 因此显式调用原环境的 `seed()` 后再调用原 `reset()`；游戏状态转移、观测和奖励保持原实现。`check_openenv_seed.py` 先用 0、1、0、1 四次完整回合确认同 seed 的全部状态一致，再对拍两端训练。未传递 seed 的旧轨迹不能用作严格数值验收。

`training_nemo.py` 通过固定版本的官方 NeMo 示例 HTTP/解析函数连接真实 Gym 天气工具服务。其原生 vLLM Qwen3-0.6B 生成策略冻结，训练模型为随机初始化的小型 Qwen3；这是外部 rollout 接口与梯度轨迹验证，不是在线策略权重同步验收。Gym 固定为 `69a514999667cebee03d8fd8bd0aec996a54a504`；配置 JSON 必须给出 `gym_root`、`gym_commit`、`state_root`、`components_root`、`gym_cli`。服务依赖使用独立环境，不能把原生 vLLM 的 PyTorch 混入 Jittor 进程。OpenEnv/NeMo worker、rollout 代码及真实交互轨迹摘要均纳入对照。

严格对拍中的 vLLM 服务使用 `--max-num-seqs 1 --no-enable-prefix-caching --enforce-eager`，两端顺序连接同一冻结服务。先确认完整 rollout 的 token、log-probability、mask 和奖励一致，再比较训练数值。允许服务动态拼批或复用前缀缓存的旧运行曾产生不同的外部 log-probability，因此没有计为严格对拍通过。

`validate_dataset.py` 执行原始 UltraFeedback 转换；`validate_judge.py` 使用官方 `OpenAIPairwiseJudge` 连接显式配置的原生 vLLM 服务，客户端固定 `openai==1.109.1`。两者都是 CPU 工作流：数据转换没有 GPU 计算，评判客户端也不证明 Jittor GPU 推理。通过 `workflow_evidence.py --protocol dataset|judge` 对照两端结果，再由 `support_matrix.py --workflow-record` 导入独立的 `workflow_runs`；该协议拒绝授予 CUDA 状态。

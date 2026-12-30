# 测速

[English](benchmarks.en.md)

测量 TRL 原始常用算子的执行时延：`log-probs`（selective_log_softmax）、`entropy`（entropy_from_logits）、`pad`（批次padding）。

```bash
python tools/benchmark.py --backend jittor --device cpu --task log-probs \
  --batch-size 2 --sequence-length 128 --vocab-size 4096 \
  --warmup 3 --iterations 10 --output "$STATE/log-probs-candidate.json"
```

原生参考使用独立环境、`--backend torch` 和新输出路径。记录版本、安装源码、设备/硬件、seed、尺寸、预热、逐次时延与 positions/s；不测加载、输入创建、冷启动、反向或峰值显存。CPU Jittor 也同步，输出保持存活到同步完成；可用执行器采用 FP32，设备为 CPU 或 CUDA。

原始 JSON 写入仓库外的输出目录。

## 可选 CUDA 训练扩展

```python
# Start a fresh process using the Jittor torch shim.
from jittor_trl_cuda import enable
enable()
from trl import SFTTrainer, DPOTrainer
```

扩展随 jittor-trl 安装。在 Jittor 的 torch 兼容环境中，导入 Trainer 之前调用一次。未调用时保持原有行为。要关闭扩展，请使用新的进程。

- 适用于 TRL 0.29.1、单进程单卡、有限 logits 和一阶梯度。仅替换四个 Trainer 模块中的相关计算，不修改全局 torch 运算。模型不需要注册。
- SFT 和 DPO 支持目标词对数概率与无梯度熵。CPO 和 ORPO 支持因果语言建模的偏好分数。分数输入为三维 logits 与每个位置一个 int64 标签，支持 FP32、BF16 和 FP16。多目标索引、空张量和超出安全索引范围的输入走原函数。低精度归约和舍入顺序可能影响末位，尤其是 FP16 熵。
- SFT 对带 int64 标签和注意力掩码的普通 FP32 训练批次合并统计。评估、虚拟 token、辅助损失、预移位标签和 Liger 等配置保留原统计流程。
- 耗时与张量大小和硬件有关。比较时分别用独立进程运行 PyTorch、原始 Jittor、启用扩展的 Jittor。保持输入、初值、训练步骤和设备一致，检查数值和显存后再比较预热后的耗时。

### CUDA 基准对照

可选扩展还为 GRPO 和采用序列级重要性采样的 GSPO 提供目标词打分与无梯度熵计算。固定回答的训练仅计优化步骤，未计在线生成。独立投影实验与扩展分开运行。

Reward 默认保留原生 Linear，只替换已核对的冻结归一化算子。使用 `--plain-projections` 同时关闭归一化替换，使用 `--flat-expansions` 单独测试展平批次的投影。命中次数不代表加速或数值通过。

在 `tools/benchmark_reward.py` 中，`--solutions` 使用 PRM800K 的 30 条解题记录训练步骤分类头，`--preferences` 使用 30 对 UltraFeedback 样本训练回答分类头。两种输入互斥。冻结主干，单卡 FP32，前 5 步预热，后 10 步计时。

在 `tools/benchmark_preferences.py` 中，CPO 和 ORPO 可在 Jittor 端通过 `--cuda-extension` 启用扩展。使用 `--logit-scratch` 时请先运行原生参考，再在同一作业的私有临时目录中逐块核对完整词表输出。只保存摘要，离开作业时清理临时文件。仅更新最后的文本归一化权重，计时结果需同时核对数值和显存。

数据准备按分词器的模板渲染结果选择文本格式，按上游数据集的默认批大小逐批拆分偏好对。CPU 分词结果与 GPU 训练分别报告。

同一偏好训练入口也支持文本 DPO、MPO、KTO 和 BCO。DPO 和 MPO 对每对回答分别计算参考分数，训练每两次前向更新一次，前三步检查六份完整输出。这项计时不涵盖图像输入。KTO 和 BCO 从 30 对回答交替取正例和负例。参考分数在计时前计算，KTO 另存参考 KL 输入与训练器每步实际使用的 KL 估计值。CPO 和 ORPO 的 `--pair-batch 1` 将每次更新的两对样本分两次计算。

独立基准的 `--ordered-frozen` 选择冻结解码器的投影和归一化候选，按 Llama 算子类型识别，输出层需为无偏置的冻结线性层。`--flat-expansions` 按隐藏宽度寻找输出通道至少翻倍的冻结投影，供分类与偏好基准选择。两种策略互斥，均不修改全局模型类。没有对未测尺寸、其他精度或其他硬件的加速保证。

文本 SFT 使用 30 条选中回答，屏蔽提示词，检查每步的熵和准确率。独立入口 `tools/benchmark_distillation.py` 使用 15 条选中回答，提示词和回答各占 128 个位置。离线 GKD 的教师与学生共享冻结主干，仅学生末层归一化权重加 0.05 并更新。前 3 步对照双方完整输出、损失、梯度、动量和更新。

在 GKD 的 Jittor CUDA 对照中，若学生和教师的子模块在训练期间保持不变，可在 `--nonfla --cuda-extension --public-prefix` 上增加 `--public-walk`。它复用两个主干各自的模块遍历顺序。参数、缓冲区、回调及可训练状态仍逐次检查。任一主干未命中或发生回退都会使验证失败。

`tools/benchmark_online.py` 使用 PRM800K 的 15 条提示词，约束生成 Yes 或 No 再结束，由标签判定偏好。`--share-prefix` 仅用于检查过的确定性模型副本，要求共享冻结参数与缓冲区。仅在同一训练步内复用相同输入的末层归一化之前的结果。Online DPO 和 GKD 保留一份，XPO 和 Nash-MD 最多保留六份。两侧各自执行归一化。缓存生成和图像输入不参与复用。所有入口均用于筛查，不改变官方验收记录。

在线 DPO 和 RLOO 对不断变化的输入可选择 `--public-independent-rollout`。使用 `--nonfla --cuda-extension` 且实际执行生成时才可启用。公共接口 `jittor_trl_cuda.online_memory.independent_rollout(model.generate)` 返回包装后的调用和计数。仅在同步生成期间关闭自动图重放，退出时恢复。要求单线程独占 Jittor 运行时标志。可重复利用相同图的任务应先测量收益。

KTO 的 `--kl-eager` 仅在无梯度的 KL 调用中暂停外层自动重放探测，冻结块保持进入基准时的配置。`--ordered-scale` 对无梯度 FP32 输入做有序归约，再用计算图中的可训练权重缩放。只有缩放公式匹配的归一化层可以使用。离线 GKD 也可使用 `--share-prefix`。启用时分别记录命中次数和实际优化器步数。

`tools/benchmark_rloo.py` 和 `tools/benchmark_ppo.py` 都使用 PRM800K 的 15 道题。每道题生成两个受约束的回答，由标签给出相反奖励。PPO 额外训练价值头。RLOO 计入训练器步骤，PPO 从取到批次后计到更新结束。两者均记录前三步的完整输出、梯度、动量和更新。

`tools/benchmark_generation.py` 使用 30 条 UltraFeedback 提示词，分 15 批贪心生成，每次最多 16 个词元。记录分词、生成和解码三段用时。需另行核对两端全部词元和文本，再使用同一个本地裁判验证评分。生成时间不含裁判服务。

`tools/benchmark_environments.py` 在 OpenEnv Catch 中按历史和合法动作复用冻结主干特征，每次使用当前策略的末层归一化和输出层重新打分。NeMo Gym 使用独立冻结的推理模型和三个周期性请求，只在实测阶段预取下一条请求。在线策略变化或请求变化时不可使用这种预取。

RLOO 的 `--share-prefix` 支持同一策略在一步内复用确定性的冻结特征。`--static-rollout` 在训练期间固定模块列表并关闭自动图重放，退出后检查模块身份及顺序。仅适用于训练期间模块结构固定的单进程基准。

OpenEnv 的 `--tiled-readout` 在冻结的无偏置输出层反向传播中按列分块，保留每个样本的批次维度。分块最大宽度为 64，展开的单块权重按 FP32 限制在 128 MiB 内。该限制不包含输出、梯度和库工作区。NeMo Gym 的 `--rollout-readout` 在符合条件的短序列前向中分块计算词表输出，反向使用共享权重的批次矩阵乘法。这两个选项仅用于一阶梯度筛查。

生成阶段可用 `--grouped-decode` 将同一组的多个查询头合并成矩阵行，直接复用键和值。仅匹配已核对源文件的 Transformers eager 实现、单词元查询、分组头和 FP32 CUDA 推理。其他调用沿用原实现。显式选择该选项却没有命中时，基准报错。XPO 和 Nash-MD 的 `--static-rollout` 仅缓存固定模块列表，保持原有重放配置。

KTO 扩展对满足对齐要求的 FP32 词表归一化按输入长度、词表宽度和设备并行度选择交错求和分组。超过一个线程束支持的分组数时沿用单组计算。不同设备与其他版本的归约顺序仍可能不同。

固定参数的单进程 SGD 基准检查 Accelerate 1.10.1 的实现摘要。仅在没有 LOMO、梯度缩放和分布式执行时，对当前优化器实例避免重复检查可选依赖。保留梯度累积时的更新条件，有闭包或包装器改变时调用原实现。退出作用域时移除回调并恢复方法。OpenEnv 的缓存键包含实际输入，冻结参数或缓冲区版本变化时失效。GRPO 和 GSPO 按注意力和归一化算子实现选择已审查的冻结路径。

固定 PPO 基准中的 `--static-rollout` 仅在训练期间复用策略模型和参考模型的模块列表。训练后恢复原方法并检查遍历顺序。动态增删模块的模型不适用。

固定 PPO 基准的 `--reuse-critic` 允许参考模型和价值模型在一步内复用同一冻结主干的只读输出。仅适用于确定性计算。输入内容、参数归属、张量版本和步号必须匹配，两个输出头仍独立执行。实际命中见 `critic_reuse`。

## 训练归一化缩放权重

偏好训练和环境基准可以在 Jittor CUDA 组联合使用 `--nonfla --cuda-extension --public-scaled --public-train-scale`。这会为 scaled 公式启用公开的 `optimizations(..., train_scale=True)`，适用于输入冻结、缩放权重可训练的 FP32 归一化层。运行前关闭 TF32 和自动混合精度。需要支持 `scale_dot` 计数的 jittor-transformers。未实际执行缩放反向或反向时发生精度回退则验证失败。

### 未配对参考打分的特征复用

仅在主干冻结、前向确定、只训练最后归一化权重时，BCO 可以同时使用 `--public-reference-mode` 和 `--public-reference-features=32`。参考打分临时开启梯度以匹配训练计算路径。适配层在打分输出成功分离后才保存不带梯度的归一化前特征。首次训练匹配时重新计算并逐字节核对，差异会阻止后续命中。这个组合不支持参考合批和辅助打分。记录命中、拒绝及绕过次数，分别报告预计算、训练和总用时。

### Nash-MD 混合生成实验

在已启用成对预填充的 Nash-MD 任务中，可给 compact_completion_scores 传入 mixture_last=True。对应实验选项为 `--public-mixture-last`。仅支持 TRL 0.29.1 与 Transformers 5.9.0 的标准逐词采样。两个模型仍返回所有原始分数，模型钩子和训练打分保留完整输出。采样器只消费最后一个位置，因此仅对这个位置执行几何混合与归一化。单行输入或形状不匹配时保留全量混合。默认关闭，不适用于自定义生成、修改后的混合逻辑或需要观察混合器全部输出的调用方。compact_scores 下的 mixture_last、mixture_full 和 mixture_rows_saved 分别记录裁剪次数、未裁剪次数及省去的混合行数。尚未确认 CUDA 整步收益。

默认安装包固定使用 Transformers 4.56.2。Nash-MD 的可选参数 `--public-mixture-last` 要求单独的 Transformers 5.9.0 基准环境及原版采样器。默认环境请保持该选项关闭。在默认环境显式启用会报错，训练器和混合分布封装类保持原样。

### 缓存与外部状态

共享前缀和 PPO 评分缓存要求调用方通过 state_token 提供会影响计算的外部状态，包括精度、随机数状态和运行选项。仅在冻结部分确定且无副作用时启用。映射按插入顺序比较，区分布尔键和整数键，浮点数按二进制表示区分正负零。遇到不支持的映射键时走原始计算。仅改变关键字顺序也可能减少命中。状态标记不能使随机前向变为确定性计算。

离线 GKD 的共享前缀使用 `shared_prefix(..., stateful_calls=True)`。请在调用学生和教师模型之前进入该上下文。它会临时暂停 Jittor 自动图重放，避免跳过或重复执行 Python 缓存回调，退出时恢复原设置。首次配对独立计算并核对，不计作复用。

冻结层重放按值记录外部状态。请用简单标量、元组或普通字典描述配置变化。键的类型、正负零及字典顺序均参与比较。无法安全记录的状态会清除已有记录并执行原始前向。

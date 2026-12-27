# Jittor TRL

[English](README.en.md) · [使用文档](docs/index.md)

围绕固定版本的 **TRL**，提供 **Jittor + jittor-compat** 的官方测试、能力验收与常用任务工具，保持官方 trainer API。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| TRL | 0.29.1 |
| Transformers | 4.56.2 |
| Accelerate / Datasets / NumPy | 1.10.1 / 5.0.1 / 2.2.6 |
| Jittor / jittor-compat | 2.0.2 |
| jittor-trl | 2.0.0.dev1 |

已测代表性配置的数值、梯度与训练轨迹见[功能与芯片支持](docs/support.md)。结果按实际覆盖标为部分验证，不代表所有模型、精度或分布式配置。

当前固定的核心提交包含尚待上游合并的兼容修复，来源为 `osiaex/jittor`，上游基线为 `Jittor/jittor` 的 `2.0-refactor`。具体提交和来源记录在 `compatibility.json`；这不是新的官方稳定发行版。

## 开始使用

1. [安装固定依赖并启用前端](docs/quickstart.md)。
2. [参考固定版本官方 API 与教程](docs/upstream-guide.md)。
3. [测量常用官方工具算子](docs/benchmarks.md)。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装与使用 | [安装与使用](docs/quickstart.md) |
| 功能与芯片支持 | [功能与芯片支持](docs/support.md) |
| 运行测试与查看验收 | [测试与验证](docs/testing.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 开发与维护 | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_trl/     版本身份与最小适配层
upstream/       固定官方原件与来源校验
tests/          本仓工具负向测试
examples/       最小官方 API 示例
support/        能力范围、证据及模板
tools/          验证、测速和维护工具
docs/           使用者与维护者文档
```

每个下游项目独立维护一个仓库；通用计算修回 Jittor，Torch 公共语义修回 compat。

[许可证](LICENSE.txt) · [官方 TRL](https://github.com/huggingface/trl)

### 可选的批处理接口

安装包提供两个显式调用的辅助函数。它们不会自动接管训练器。普通 Dataset 的三列为 prompt、chosen、rejected 时，unpair_batch 返回按 TRL 默认分批顺序展开的列表。pad_tokens 支持一维或二维连续 CUDA int64 输入，批内维数须一致。二维时仅沿第一维左右补齐，列向右补至批内最大列数。第一维默认右补齐到 8 的倍数。其他布局调用 TRL 原实现。

```python
from jittor_trl_cuda.data import unpair_batch
from jittor_trl_cuda.padding import pad_tokens

rows = unpair_batch(dataset)
padded = pad_tokens(batch, torch=torch, padding_side="left", pad_to_multiple_of=8)
```

PPO 可显式调用 `jittor_trl_cuda.critic.critic_cache(reference, critic, step=..., state_token=...)`。传入同一个确定性冻结主干和两个无参数函数，分别返回当前步骤和外部状态（含随机性及精度）。只允许在同一步内只读复用隐藏状态。两个输出头仍独立执行。无法保证确定性、版本跟踪或只读使用时请勿启用。 仅允许复用没有外层采集任务的 Transformers 内置子层输出记录钩子。记录钩子变化会使缓存失效，其他钩子会阻止复用。

独立的兼容基线进程可用 `jittor_trl_cuda.enable_score_compatibility(task="dpo")` 对 DPO 和 MPO 的 FP32 指定词元评分使用向量化 Torch 运算，避免逐行堆叠。默认任务仍为 GRPO。不要在同一进程与 `enable()` 混用。

CPO、BCO、KTO 可在导入训练器前调用 `jittor_trl_cuda.enable_score_compatibility(task="kto")`，按实际任务传入小写名称。兼容进程对符合条件的 FP32 CUDA 词元评分使用普通向量化运算，保留上游标签移位、忽略掩码和序列归约。在独立进程中调用 `enable()`。

非 FLA 的 CPO、ORPO、BCO、KTO、PPO 兼容组报告记录训练前后核对过的评分函数所属模块。检查器按固定 15 步配置核对向量评分次数，拒绝兼容组中的可选加速算子。

同一兼容入口也接受 `orpo`、`sft` 和 `ppo`。ORPO 保留自动混合精度下原有的 FP32 赔率计算。SFT 仅在 DFT 损失中使用该评分函数。PPO 只在独立兼容进程中替换逐词元评分，保留训练统计及单样本方差原有行为。请勿与 PPO 回答行反向优化混用。

学生和教师仅在最后的归一化不同、主干共享同一组冻结参数和缓冲区时，可显式使用 `jittor_trl_cuda.prefix.shared_prefix`。传入两个主干、各自的末层归一化、步骤函数和外部状态函数。仅用于前缀计算确定且与训练模式无关的文本场景，每次命中重新执行末层归一化。启用生成缓存、图像输入或额外输出时不复用。

非 FLA 对照使用独立的 `--trajectory` 记录 15 步。对照三组使用同一记录模式，分组训练还需指定 `--logit-scratch`。完整记录仅判数值，禁止用其耗时报告提速。

在启用 CUDA 评分后，可将 `jittor_trl_cuda.metrics.packed_metrics(trainer)` 返回的函数赋给单个 BCO 或 KTO 训练器的 `get_batch_loss_metrics`。适用于单设备、已预计算 FP32 参考分数的解码器训练。保留训练器损失，按设备和类型合并统计值读取。BCO 原版解码器在每类标签各自连续时用切片拆分输出，交错排列、重写前向或 KTO 沿用训练器前向。其他受支持模式使用原方法。

前缀共享和价值网络复用在启用一次遍历前核对局部注册信息与参数、缓冲区公开视图。注册接口缺失或顺序不一致时保留原递归校验，分别计数。

`jittor_trl_cuda.prefix.rollout_history(backbone, final_norm, state_token=..., capacity=16)` 只在确定性推理且关闭求导时复用最终归一化之前的文本特征。状态标识需包含分词、精度和外部随机状态。训练及开启求导的调用保持原路径。每次仍执行最终归一化和输出层。

`jittor_trl_cuda.overlap.FixedRolloutOverlap` 仅适用于独立冻结策略、预先固定的周期请求、单一所有者的请求字典和可在工作线程执行的异步函数。须提供实时状态标识并在每步追加记录后调用 after_record。状态或请求改变时拒绝消费预取结果，退出等待线程并恢复绑定。 工作线程也会在请求前后读取状态标识。请使用线程安全的读取函数和单调递增的版本号，以识别两次检查之间发生又撤回的修改。

对明确支持整数 `logits_to_keep` 并保持相同因果序列语义的模型，可显式使用 `with jittor_trl_cuda.suffix.preference_suffix(trainer) as stats`。适用于单卡、预计算参考分数的 DPO 训练，包括 sigmoid、bco_pair 和 sft 的组合。整个提示词仍参与注意力，输出层从首个有效标签的前一个位置开始投影。返回完整输出、缺少明确参数、没有可跳过位置或不支持的损失时沿用原路径。使用期间应独占该训练器。

RLOO 可在独立进程用 `jittor_trl_cuda.enable_score_compatibility(task="rloo")` 启用普通 FP32 向量化评分。可选 CUDA 入口 `enable()` 也覆盖 RLOO 的指定词元评分。两种路径均保留训练器的采样和奖励计算。

`shared_prefix(..., capacity=2)` 可在同一步中保留两个交错的冻结前缀。容量是正整数条目数，默认 1。每个条目占用一份隐藏状态的显存。输入、步骤、参数版本和外部状态仍逐次检查。

在单设备训练完成模型包装和适配器安装后，可显式使用
`jittor_trl_cuda.training.stable_gradient_clear(model, fixed_topology=True)`
上下文。仅限作用域内参数对象和模块结构保持固定的模型。它缓存参数列表，
每次仍检查所有参数当前的梯度，含冻结参数。解冻无需重建列表。
动态增删或替换参数时，改用 `topology_version` 回调，返回每次变更后递增的整数。
版本改变后回退。无法保证该约定时请勿启用。退出时的检查只能发现违规，不能撤销训练。

独立兼容基线对无需梯度的连续 FP32 大型参考分数分批执行 torch 归约，每批最多处理约 64 MiB 输入，至少保留一整行。不会改变训练梯度路径。

在单进程、未分片、参数身份及形状固定的 TRL 训练中，可以单独选用
`jittor_trl_cuda.training.stable_trainer(trainer, fixed_topology=True)`。
该入口包含梯度清理，复用梯度范数的参数列表和去掉嵌入层的总参数量。
每步仍读取当前梯度和词元数。裁剪结果、仅统计可训练参数的调用和自定义方法保留原语义。
动态结构、替换参数和调整词表大小时请退出作用域。

DPO 兼容基线逐块执行上游的熵统计，按词表大小限制无梯度 FP32 中间张量的大小。

兼容基线对需要梯度的大型连续 FP32 分数使用逐行偏移索引，先核对每个词元均在本行词表范围内。

单进程 CUDA DPO 可显式使用 `jittor_trl_cuda.paired.paired_statistics(trainer)`。仅支持有限 FP32 输出、合法词元、二值掩码、预计算参考分数及单一反向 KL sigmoid 损失的一阶训练。成对数据前半为选择项，后半为拒绝项。其他损失沿用原路径。

实验选项 `jittor_trl_cuda.paired.reference_mode(trainer, grad_independent=True)` 仅用于单进程 CUDA DPO 训练前显式调用 `compute_ref_log_probs` 的作用域。调用者须确认独立的固定评估模型在两种梯度模式下数学语义一致，且允许临时保留前向激活。参考输出会立即分离。不可与冻结块模式覆盖同时使用。

仅在单进程 CUDA BCO/KTO 首次用同一模型预计算参考分数时，可用 `jittor_trl_cuda.paired.unpaired_reference_mode(trainer, grad_independent=True)` 包住首次 `get_train_dataloader()`。须确认前向数学语义与梯度记录开关无关。可用 `observers` 显式声明同样满足该条件的只读前向钩子。逐次分离输出，可能暂时增加显存。独立参考模型、PEFT、分片及其他钩子走原路径。

KTO 在每步训练中还单独计算 KL 分数。满足上述同一模型与只读钩子约束时，可另用 `jittor_trl_cuda.paired.kto_kl_mode(trainer, grad_independent=True)` 包住训练。只在 KL 前向开启记录并立即分离输出，正常策略梯度路径保持不变。

对单进程、无参考模型且 beta 为零的 CUDA RLOO，可在训练时使用 `jittor_trl_cuda.paired.rollout_score_mode(trainer, grad_independent=True)`。仅对训练中旧策略的打分前向启用梯度记录并分离输出，生成和当前策略的反向传播保持原路径。调用者须确认前向与显式传入的只读观察钩子不依赖梯度模式。

独立 XPO 兼容基线可使用 `jittor_trl_cuda.enable_score_compatibility(task="xpo")`。对连续可导 FP32 回答切片，检查词元边界后用扁平索引取值，再减去逐行 logsumexp。保留完整前向与原始奖励计算。请与 `enable()` 分进程使用。

蒸馏基准使用 shared_prefix(..., verify_pair=True)。不同所有者首次命中时独立执行，逐字节检查归一化前的隐藏状态。若不一致，本次作用域停止复用。首次验证含主机拷贝，不能替代对确定性与模式无关性的要求。

Nash-MD 可在独立兼容进程使用 enable_score_compatibility(task="nash_md")，与 XPO 共用回答切片评分。每轮只对策略回答分别用当前模型与参考模型打分，保留原混合生成与损失。


离线蒸馏在启用 training_features 分组且教师冻结时，先逐位比较学生单批、学生分组切片和独立教师的归一化前特征。group_probes 记录额外教师前向，包含在首组耗时中。仅后续实际消费缓存的调用计为 hits。校验失败时停止共享。

离线蒸馏指定冻结教师时，training_features 的 size=1 模式只读取当前更新的输入，保留原批量和掩码，不替换投影。可与冻结层回放组合，仍需稳定、确定的无副作用计算。首次使用仍分别校验学生和教师。

离线师生分组窗口遇到带补齐的单样本时，逐条保留原输入和掩码执行冻结主干，只合并已计算的特征。singleton_forwards 记录逐条提取次数。报告完整窗口耗时，不能把窗口内命中的单步中位数当成整体吞吐。
在独立基线和加速进程中均可用 jittor_trl_cuda.paired.online_pair_slices(trainer) 包裹 Online DPO 训练。仅对锁定版本的训练步骤中两组等长的 CUDA 一维得分（FP32、FP16 或 BF16）使用等价切片。其余输入沿用 split，不改全局 torch。

jittor_trl_cuda.online_memory 提供两个仅用于锁定版训练器的可选上下文。ppo_independent_forwards 在训练作用域内关闭自动图重放，保留原始温度缩放与梯度计算。independent_reference 仅在 Online DPO 独立参考模型无梯度评分时关闭自动图重放，退出恢复原状态。

compact_completion_scores(trainer) 可在 XPO 和 Nash-MD 评分期间关闭自动图重放。它复制 CUDA FP32 回答切片，并在下一次前向之前同步选中词元的分数。此选项以额外同步换取更短的临时张量保留时间，需单独测量开销。

单模型确定性评分可显式设置 owner_metadata=True。仅复用模型同名属性持有的只读整数输出，逐次核对对象、版本、形状和内容。跨模型不启用。

XPO 和 Nash-MD 可用 shared_prefix(..., enabled=lambda: scoring_active(trainer)) 将前缀复用限制在 compact_completion_scores 的评分阶段。生成期间直接执行原模型并清除缓存。评分时仍逐次检查状态。scoring_active 来自 jittor_trl_cuda.online_memory。

jittor_trl_cuda.training.stable_module_walk(model, fixed_topology=True) 在单一所有者且结构固定时缓存标准 modules() 的遍历顺序。每次返回新的列表。动态结构需改传 topology_version 回调，增删、重排或替换模块时必须递增版本，首次变化后恢复原遍历。

逐词选择对数概率在 FP32、词表宽度至少 8192 且可四路分组时使用分组归约。非移位调用按连续行取值，不允许 -100 作为索引。移位的因果标签保留原忽略规则。低精度和 log_softmax 接口保留原路径。

对独立评估参考模型和预计算 DPO，可同时向 paired_statistics 和 reference_mode 传入 ordered=True。此选项要求有效词元、二值掩码、不使用长度折扣，且参考前向与梯度开关无关。分组重算额外扫描词表，需单独计时。

KTO 的 packed_metrics 在原版解码器训练器中按连续标签切片，保留 KL 调用顺序。标签交错或 forward 已被替换时沿用训练器前向。


jittor_trl_cuda.prefix.frozen_features 仅在调用方显式声明确定性且提供外部状态标记后跨步复用冻结文本特征。要求末层缩放不在前缀中共享，无随机操作、未跟踪的修改或外部可训练参数。每次均重新计算末层归一化、输出和梯度。固定输入的高命中结果必须与不同输入的常规训练分开报告。

可显式使用 stable_trainer(trainer, fixed_topology=True, fixed_trainability=True) 仅对可训练参数清空梯度和计算梯度范数。调用方须保证作用域内训练标记不变，冻结参数始终没有梯度。动态解冻或手工写入梯度时保留默认选项。退出检查无法检测临时变更。

在模块树及其遍历方法固定的单设备训练中，stable_trainer 可选 fixed_children=True。只缓存标准 children 和 dfs 实现的直接子模块顺序，仍执行原有 train 方法。动态模块树须保持关闭。

在标准 Jittor 模块树和方法固定、训练标志无自定义写入副作用时，可对 stable_trainer 显式设置 stable_mode=True。仅处理完全使用标准实现的子树，保留外层自定义调用和容器遍历方法。每次读取子树中所有模块的实际训练标志，仅在已满足目标状态时跳过重复设置。自定义 train 或实际模式变更仍走原实现。

偏好训练和分组训练的验证脚本同时指定 --public-gates 与 --public-expansions 时，调用支持 packed=True 的 jittor-transformers 安装包。仅合并已匹配门控层的两个投影，其余投影保持原状。输出层开关独立。不得仅凭传入开关认定命中。

### 组合 CUDA 优化

在独立的 Jittor torch 进程中，完成模型和适配器设置后，可通过安装包显式选择优化。以下示例要求单设备、模块拓扑固定，且训练期间没有改变训练标志写入行为的自定义副作用。

```python
from jittor_trl_cuda.training import optimizations

with optimizations(trainer.model, trainer=trainer, fixed_topology=True,
                   stable_mode=True, readout=True) as counts:
    trainer.train()
print(counts)
```

所有开关默认关闭。模型算子需要兼容的 jittor-transformers CUDA 扩展。打开 gates 和 expansions 时只打包匹配的冻结门控对，其他扩展投影保持原样。只选 expansions 时可处理独立的冻结宽投影。请遵守对应算子的精度、梯度及存储限制。开启前后应按实际输入复核数值、显存和速度，命中不保证加速。该接口不改变 DeltaNet、采样或数据，也不代替评分算子的注册。作用域内须独占模型及相关方法。

图文偏好附加测试可通过 `tools/benchmark_image_pair.py --model gemma --nonfla --position-source PATH` 指定 TRL 0.29.1 的独立源码目录（提交 `0ceb18eaef59c98740ffe74601eb80e99fad64c3`，需在导入路径首位）。该版本仅在两处转发图像位置。三组须使用同一版本及相同图像尺寸，例如 `--image-shape 96 144`。仅评分与回答后缀入口接受该额外源码摘要。初筛不代表完整训练验收。

独立进程的训练计时复测可在三组都设置 `TRL_BENCH_DEFER_LOGITS=1`，使用同一个空的临时目录作为 `--logit-scratch`，输出到同一父目录下的 native、base、jittor。三组可任意轮换。结束后先执行 `python tools/logit_comparison.py SCRATCH OUTPUT_PARENT`，再运行原有检查。此模式会同时保留三组 FP32 输出，须提前检查临时空间，只适用于调用 record_logits 的测试。参考组始终为原生 PyTorch。

在已启用 CUDA 扩展的独占 Online DPO 训练中，可在其他训练器包装之前进入
`jittor_trl_cuda.online_memory.online_suffix(trainer, causal_suffix=True)`。
仅当策略与独立参考模型都保证整数 `logits_to_keep` 返回完全对应的末尾位置时使用。
纯文本评分保留完整上下文，只投影回答长度加一的末尾位置，再去掉最后一项完成因果对齐。
不会修改生成。视觉输入、截断后提示词不足两个或接口不匹配时保留完整投影。
改变投影行数可能改变浮点舍入。需要全位置输出的观察者不应开启此选项。

CUDA CPO（TRL 0.29.1）单进程、仅解码器、无辅助损失且 cpo_alpha 非零时，符合条件的 FP32 路径将优选回答的对数概率总和复用于交叉熵。按全部有效优选词元数归一化，保留 IPO 和 SimPO 的逐行平均及完整输出。计数为 cpo_shared_nll。

无键值缓存的配对生成可选用 `PairedPrefill(implicit_positions_only=True)`，只在模型自行确定位置时共享。显式传入位置编号或额外位置参数会清空本次生成缓存并执行原前向。该选项默认关闭，适用于独立生成提供位置编号、配对调用省略位置编号的场景。不会改写位置或合并不同输入。

生成缓存、打分开关和 CUDA 调用计数仅在当前线程、当前 asyncio 任务和本次调用范围内有效。子任务应建立独立的作用域。退出后，复制的上下文不能再次使用原缓存。这些检查不提供同一模型并发执行或全局运行时开关的线程安全保证。

### 冻结特征的函数式 L2 归一化

在安装配套 jittor-transformers CUDA 扩展的环境中，可用 `with jittor_trl_cuda.training.optimizations(model, functional_l2=True) as stats:` 显式开启布局处理。默认关闭。该选项在模型类定义所在的 Python 模块中识别严格匹配的辅助函数。若教师与学生共享该模块，只开启一次。作用域覆盖同线程和同一异步任务中通过这些模块绑定发起的调用，避免并发修改和嵌套开启。

仅对符合条件的冻结 FP32 CUDA 非连续输入整理平方结果的布局，短末轴宽度为 2 至 128。未匹配的公式、需要梯度的输入、自动混合精度等保持原路径。`stats["functional_l2"]` 记录绑定、选中和回退次数。额外拷贝的代价和归约后的数值需要分别验证。

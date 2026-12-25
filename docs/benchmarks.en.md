# Benchmarks

[中文](benchmarks.md)

Measure the execution latency of original TRL utilities: log-probs (selective_log_softmax), entropy (entropy_from_logits), and pad (batch padding).

```bash
python tools/benchmark.py --backend jittor --device cpu --task log-probs \
  --batch-size 2 --sequence-length 128 --vocab-size 4096 \
  --warmup 3 --iterations 10 --output "$STATE/log-probs-candidate.json"
```

Use an independent native reference environment with --backend torch and a new output path. Results record versions, installed sources, device/hardware, seed, shapes, warmup, individual latencies and positions/s. Loading, input creation, cold start, backward and peak memory are excluded. Jittor CPU also synchronizes; outputs stay alive through synchronization. Available runners use FP32 on CPU or CUDA.

Write raw JSON to an output directory outside the checkout.

## Optional CUDA training extension

```python
# Start a fresh process using the Jittor torch shim.
from jittor_trl_cuda import enable
enable()
from trl import SFTTrainer, DPOTrainer
```

The extension ships with jittor-trl. Call it once before importing trainers under the Jittor torch shim. The original behavior is the default. Use a new process to disable the extension.

- Use TRL 0.29.1, one process and device, finite logits and first-order gradients. Only trainer-local computations are patched. Models require no registration.
- SFT and DPO support selected log probabilities and detached entropy. CPO and ORPO support causal preference scores. Scores use rank-three logits and one int64 target per position in FP32, BF16 or FP16. Multi-target indices, empty tensors and inputs beyond safe indexing limits retain the original function. Reduction and rounding order can affect low-precision results, particularly FP16 entropy.
- SFT combines metrics for ordinary FP32 training batches with int64 labels and attention masks. Evaluation, virtual tokens, auxiliary losses, pre-shifted labels and Liger retain the original metric flow.
- Timing depends on hardware and shape. Compare PyTorch, Jittor and Jittor with the extension in separate processes on the same device with matching inputs, initialization and training steps. Check numerical agreement and memory before comparing warmed-up timings.

### CUDA benchmark controls

The opt-in extension also routes GRPO and its sequence-level GSPO configuration through trainer-local token scoring and detached entropy. Training with fixed completions measures optimizer steps and excludes online generation. Keep the extension separate from the standalone projection experiments.

Reward keeps native Linear by default and only substitutes verified frozen normalization operators. Use `--plain-projections` to disable normalization changes as well, or `--flat-expansions` to evaluate flattened projections. Hit counts do not establish speed or numerical parity.

In `tools/benchmark_reward.py`, use either `--solutions` for step classification on 30 PRM800K solutions or `--preferences` for response classification on 30 UltraFeedback pairs. Freeze the backbone and use FP32 on one GPU with five warmup steps and ten timed steps.

In `tools/benchmark_preferences.py`, enable `--cuda-extension` on the Jittor side for CPO or ORPO. With `--logit-scratch`, run the native reference first and compare full vocabulary outputs in chunks using a private temporary directory shared within the job. Retain summaries and clean up temporary files at job exit. Only the final text normalization weight is trained. Check numerics and memory alongside timings.

Data preparation probes the tokenizer's rendered chat template and expands preferences within each upstream default map batch. Report CPU tokenization separately from GPU training.

The preference entry point also runs text DPO, MPO, KTO and BCO. DPO and MPO precompute reference scores per pair and accumulate two forwards per update. The first three updates check six full outputs. Timing excludes image inputs. KTO and BCO alternate positive and negative examples from 30 pairs. Reference scoring precedes timed training. KTO additionally records both KL reference inputs and each KL estimate used by the trainer. For CPO and ORPO, `--pair-batch 1` splits the two pairs per update across two forwards.

In the standalone benchmarks, `--ordered-frozen` selects projection and normalization candidates by Llama operator type and requires a frozen bias-free readout. The classification and preference option `--flat-expansions` targets frozen projections that at least double the decoder hidden width. The two strategies are mutually exclusive and leave global model classes unchanged. Speedups on other shapes, precisions or hardware remain unverified.

Text SFT masks the prompts of 30 chosen responses and checks entropy and accuracy at each step. The standalone `tools/benchmark_distillation.py` uses 15 chosen responses with 128 positions each for prompt and answer. Offline GKD shares a frozen backbone between teacher and student. Only the student's final norm weight receives a 0.05 offset and updates. The first three steps compare full teacher and student outputs, loss, gradients, momentum and updates.

For GKD on Jittor CUDA, add `--public-walk` to `--nonfla --cuda-extension --public-prefix` only when both the student and teacher keep their module trees fixed throughout training. Each backbone reuses its own traversal order. Parameter, buffer, hook and trainability checks still run on every lookup. Validation fails if either backbone has no hits or falls back.

`tools/benchmark_online.py` constrains generation to Yes or No followed by EOS on 15 PRM800K prompts and judges preferences by label. The optional `--share-prefix` requires verified deterministic copies sharing frozen parameters and buffers. It reuses pre-norm states for identical inputs within one step. Online DPO and GKD retain one entry, XPO and Nash-MD up to six. Each side applies its own final norm. Cached generation and image inputs bypass reuse. These screens leave official acceptance records unchanged.

For varying prompts, Online DPO and RLOO offer `--public-independent-rollout` with live generation and `--nonfla --cuda-extension`. The public API `jittor_trl_cuda.online_memory.independent_rollout(model.generate)` returns a callable and counters. Only the synchronous generation call disables automatic graph replay and restores the previous setting on exit. Use one thread with exclusive access to Jittor runtime flags. Benchmark first if graphs can be reused.

KTO's `--kl-eager` suppresses outer replay discovery only during the no-gradient KL call. Frozen blocks keep the replay setting from benchmark entry. With `--ordered-scale`, a frozen FP32 input undergoes ordered reduction before multiplication by a trainable weight in the graph. Only norms with matching scale semantics qualify. Offline GKD also supports `--share-prefix`. Reuse counters and optimizer steps are separate measurements.

Both `tools/benchmark_rloo.py` and `tools/benchmark_ppo.py` use 15 PRM800K problems with two constrained completions per prompt and opposite label rewards. PPO also trains a value head. RLOO times trainer steps. PPO measures from batch delivery through the update. Both record full outputs, gradients, momentum and updates for the first three steps.

`tools/benchmark_generation.py` generates up to 16 tokens greedily for 30 UltraFeedback prompts in 15 batches. Tokenization, generation and decoding have separate timers. Compare every generated token and decoded answer before checking verdicts from the same local judge. Generation timing excludes the judge service.

In OpenEnv Catch, `tools/benchmark_environments.py` reuses frozen features by history and legal actions, then scores with the current final norm and readout. NeMo Gym uses a separate frozen rollout policy and three periodic requests. It prefetches one request at a time within measurement. Changing policies or requests invalidate this approach.

RLOO supports `--share-prefix` to reuse deterministic frozen features within a step of the same policy. The `--static-rollout` flag snapshots the module list and disables automatic graph replay during training. It checks module identities and order on exit. Use this only for single-process benchmarks with a fixed module tree.

OpenEnv's `--tiled-readout` preserves the batch dimension and partitions the frozen bias-free output layer's input gradient by column. Tiles use at most 64 columns and cap the expanded FP32 weight per tile at 128 MiB. This excludes outputs, gradients and library workspaces. NeMo Gym's `--rollout-readout` tiles vocabulary outputs on eligible short sequences and uses shared-weight batched matrix multiplication for backward. Both flags are for first-order gradient screening only.

During generation, `--grouped-decode` packs query heads into rows to reuse keys and values. It targets source-verified eager implementations in Transformers, single-token queries, grouped heads and FP32 CUDA inference. Other calls retain the original implementation. An explicitly requested benchmark fails if no calls qualify. For XPO and Nash-MD, `--static-rollout` caches a fixed module list without changing the existing replay configuration.

For aligned FP32 vocabulary normalization, the KTO extension selects interleaved reduction groups based on input length, vocabulary size and device parallelism. It retains single-group summation when the requested group count exceeds a warp. Other devices and releases may use different reduction orders.

The fixed-parameter single-process SGD benchmark checks the source digest of Accelerate 1.10.1. With no LOMO, gradient scaling or distributed execution, it avoids repeated optional dependency checks on the current optimizer instance. It preserves the gradient accumulation gate and uses the original method for closures or a changed wrapper. Scope exit removes the callback and restores the method. OpenEnv keys cached features by actual inputs and invalidates them on frozen parameter or buffer version changes. GRPO and GSPO select reviewed frozen paths by attention and normalization implementation.

In the fixed PPO fixture, `--static-rollout` reuses a snapshot of the actor and reference module lists only within training. The original methods are restored and their traversal order is checked before accepting results. Do not use it with changing module graphs.

In the pinned PPO fixture, `--reuse-critic` allows a frozen, deterministic reference and value model to share read-only backbone outputs within one step. Both heads still run. Inputs, owner identity, tensor versions and step must match. Check `critic_reuse` for actual hits.

## Training normalization scales

The preference and environment benchmarks accept `--nonfla --cuda-extension --public-scaled --public-train-scale` on Jittor CUDA. This enables public `optimizations(..., train_scale=True)` for the scaled formula with frozen inputs and trainable FP32 normalization scales. Disable TF32 and autocast. Use a jittor-transformers build that reports `scale_dot`. Validation fails on missing scale backward execution or a precision fallback during backward.

### Feature reuse during unpaired reference scoring

For a deterministic frozen backbone with only the final normalization weight trainable, BCO can combine `--public-reference-mode` with `--public-reference-features=32`. Reference scoring temporarily enables gradients to follow the training path. Only gradient-free inputs to the final normalization are stored, after scoring successfully detaches the logits. The first training match is recomputed and checked byte for byte. A mismatch prevents further hits. This combination excludes grouped reference passes and auxiliary scoring. Report hits, rejections and bypasses alongside separate reference, training and combined times.

### Experimental Nash-MD mixture

For Nash-MD with paired prefill, pass mixture_last=True to compact_completion_scores or use `--public-mixture-last`. This opt-in path targets the standard single-token sampler in TRL 0.29.1 and Transformers 5.9.0. Both models still produce their original outputs for hooks and scoring. Only the final position enters the geometric mixture and normalization inside sampling. Single-row or mismatched shapes retain the full computation. Leave it off for custom generation, modified mixture logic and observers of all mixed rows. The compact_scores fields mixture_last, mixture_full and mixture_rows_saved count reduced calls, full calls and omitted mixture rows. End-to-end CUDA performance remains unverified.

The default package pins Transformers 4.56.2. The optional Nash-MD `--public-mixture-last` path requires the separate Transformers 5.9.0 benchmark environment and the original sampler. Leave the option off in the default environment. Explicit requests there raise an error before changing the trainer or mixture wrapper.

### External state for cached computations

Shared prefixes and cached PPO critic outputs require a state_token covering external inputs such as precision, random state and execution options. Use these scopes only with deterministic, side-effect-free frozen computations. Cache keys preserve mapping order, distinguish boolean and integer keys and preserve the sign of floating-point zero. Unsupported mapping keys bypass reuse. Reordering keyword arguments can reduce hits. A token does not make a stochastic forward deterministic.

Offline GKD uses `shared_prefix(..., stateful_calls=True)`. Enter this context before calling the student and teacher. It suspends automatic Jittor graph replay to avoid skipping or repeating Python cache callbacks and restores the prior setting on exit. The first pair is computed independently for comparison and does not count as reuse.

Frozen layer replay snapshots external state by value. Use simple scalars, tuples or plain dictionaries for configuration changes. Key types, signed zero and dictionary order are significant. An unsupported state clears prior recordings and runs the original forward.

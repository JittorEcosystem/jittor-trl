# Jittor TRL

[中文](README.md) · [Documentation](docs/index.en.md)

Validate a pinned **TRL** release with **Jittor + jittor-compat**, retaining official trainer APIs. This repository owns source-bound tests, capability tracking and workloads.

## Versions and status

| Component | Compatible version |
|---|---|
| TRL | 0.29.1 |
| Transformers | 4.56.2 |
| Accelerate / Datasets / NumPy | 1.10.1 / 5.0.1 / 2.2.6 |
| Jittor / jittor-compat | 2.0.2 |
| jittor-trl | 2.0.0.dev1 |

Measured representative numerical, gradient and training trajectories are listed in [feature and hardware support](docs/support.en.md). Results remain partial verification and do not cover every model, precision or distributed configuration.

The pinned core commit includes compatibility fixes awaiting upstream integration. Its source is `osiaex/jittor`, based on `Jittor/jittor`'s `2.0-refactor`. Exact provenance and commits are recorded in `compatibility.json`; this is not a new official stable release.

## Getting started

1. [Install pinned dependencies and enable the frontend](docs/quickstart.en.md).
2. [Follow pinned official APIs and tutorials](docs/upstream-guide.en.md).
3. [Measure common official utility workloads](docs/benchmarks.en.md).

## Documentation

| Task | Guide |
|---|---|
| Installation | [quickstart](docs/quickstart.en.md) |
| Feature and hardware support | [support](docs/support.en.md) |
| Testing and acceptance | [testing](docs/testing.en.md) |
| Latency and throughput | [benchmarks](docs/benchmarks.en.md) |
| Development | [development](docs/development.en.md) |

## Repository layout

```text
jittor_trl/     Version identity and minimal adapters
upstream/       Pinned official originals and provenance
tests/          Tool negative controls
examples/       Minimal official API examples
support/        Capabilities, evidence and template
tools/          Validation, benchmark and maintenance tools
docs/           User and maintainer documentation
```

One repository per downstream project. General computation belongs in Jittor; public Torch semantics belong in compat.

[License](LICENSE.txt) · [Official TRL](https://github.com/huggingface/trl)

### Optional batch helpers

These installed functions require explicit calls. They do not override trainers. For an ordinary Dataset with prompt, chosen and rejected columns, unpair_batch returns a list in TRL's default batch order. For contiguous CUDA int64 inputs of the same rank (one or two), columns of matrices are padded on the right to the batch maximum. Along the first dimension, pad_tokens defaults to right padding to a multiple of eight. Other layouts use the original TRL implementation.

```python
from jittor_trl_cuda.data import unpair_batch
from jittor_trl_cuda.padding import pad_tokens

rows = unpair_batch(dataset)
padded = pad_tokens(batch, torch=torch, padding_side="left", pad_to_multiple_of=8)
```

For PPO, `jittor_trl_cuda.critic.critic_cache(reference, critic, step=..., state_token=...)` accepts one shared deterministic frozen backbone and two callables returning the current step and external state including randomness and precision. Only read-only hidden states can be reused within one step. Both heads still execute independently. Leave disabled if determinism, version tracking or read-only use cannot be guaranteed. Only built-in Transformers child output recorders without an enclosing collector are allowed. Changing these recorders invalidates the cache. Other hooks prevent reuse.

In a separate baseline process, use `jittor_trl_cuda.enable_score_compatibility(task="dpo")` for vectorized FP32 DPO and MPO token scoring without row stacking. The default task remains GRPO. Use a separate process for `enable()`.

For CPO, BCO and KTO, call `jittor_trl_cuda.enable_score_compatibility(task="kto")` with the corresponding lowercase task name before importing the trainer. This separate compatibility process uses ordinary vectorized operations for eligible FP32 CUDA token scores. It keeps the upstream label shift, ignore mask, and sequence reduction. Run `enable()` in a different process.

For non-FLA CPO, ORPO, BCO, KTO and PPO, the compatibility report identifies the trainer module whose scorer was checked before and after training. The verifier checks the vector score count against the fixed 15-step configuration and rejects optional acceleration calls in this group.

The same compatibility API accepts `orpo`, `sft` and `ppo`. ORPO preserves the existing FP32 odds calculation under autocast. SFT uses the score function for DFT loss. PPO only replaces per-token scoring in the separate compatibility process. It leaves training statistics, including singleton sample variance, unchanged. Do not combine this API with PPO response-row backward.

For deterministic, mode-independent text backbones differing only in the last normalization, use `jittor_trl_cuda.prefix.shared_prefix` with two backbones, their final norms, a step reader and an external-state reader. Parameters and buffers before that norm must be shared and frozen. Each hit runs the appropriate final norm again. Generation caches, image inputs and extra outputs are excluded.

For non-FLA comparisons run `--trajectory` separately for all three arms to record 15 steps. Group training also requires `--logit-scratch`. This mode only evaluates numerical agreement. Never use its timings for throughput.

After enabling CUDA scores, assign the callable from `jittor_trl_cuda.metrics.packed_metrics(trainer)` to the individual BCO or KTO trainer’s `get_batch_loss_metrics`. It batches metric transfers by device and type for single-device decoder training with precomputed FP32 references, retaining trainer losses. The original BCO decoder path slices outputs when each label group is contiguous. Interleaved groups, custom forwards and KTO use the trainer forward. Other supported modes use the original method.

Shared prefix and critic scopes compare the local tensor registry with public parameter and buffer views before selecting single-pass validation. A missing or inconsistent registry retains recursive validation. Call counters distinguish both paths.

`jittor_trl_cuda.prefix.rollout_history(backbone, final_norm, state_token=..., capacity=16)` caches bounded text features before final normalization during deterministic evaluation under no_grad. Keep tokenization, precision and any external randomness in the state token. Training and gradient-enabled calls run normally. Final normalization and output heads always run.

`jittor_trl_cuda.overlap.FixedRolloutOverlap` requires an independent frozen policy, periodic fixed requests, an isolated binding dictionary, a thread-safe coroutine and a live state token. Call after_record after each appended response. State or request changes invalidate consumption. Scope exit waits for the worker and restores the binding. The worker also reads the state token immediately before and after the request. Use a thread-safe reader and a monotonic revision to detect changes reverted between checks.

For models that support integer `logits_to_keep` with causal suffix semantics, use `with jittor_trl_cuda.suffix.preference_suffix(trainer) as stats` with exclusive trainer ownership. This applies to single-device DPO training with precomputed references and combinations of sigmoid, bco_pair and sft. Attention retains the entire prompt. Projection starts one position before the first supervised token. Requests for full outputs, missing explicit support, no skippable prefix and unsupported losses retain the original path.

Use `jittor_trl_cuda.enable_score_compatibility(task="rloo")` in a separate baseline process for plain FP32 vector scoring. The optional CUDA entry point `enable()` also covers RLOO token scoring. Both preserve trainer sampling and rewards.

`shared_prefix(..., capacity=2)` retains two interleaved frozen prefixes within a step. Capacity is a positive entry count and defaults to one. Each entry retains one hidden state. Inputs, step, parameter versions and external state are still checked on each call.

After wrapping and installing adapters for single-device training, use
`jittor_trl_cuda.training.stable_gradient_clear(model, fixed_topology=True)`
only when parameter objects and module topology stay fixed for the entire scope.
The roster is cached, but every call still checks current gradients of all
parameters, including frozen ones. Unfreezing needs no refresh. For dynamic
addition, removal or replacement use a monotonic integer `topology_version`
callback instead. A changed version disables reuse. Leave this off if neither
contract holds. The exit audit detects violations and cannot undo training.

The independent compatibility baseline bounds contiguous FP32 reference reductions without gradients to roughly 64 MiB of input per chunk, with at least one complete row. Differentiable scoring is unchanged.

For an unsharded single-process TRL trainer with fixed parameter identities and shapes,
`jittor_trl_cuda.training.stable_trainer(trainer, fixed_topology=True)` includes gradient
clearing, reuses the parameter roster for gradient norms and caches the non-embedding
parameter count. Gradients and token counts remain live. Precomputed clipping results,
trainable-only counts and custom methods retain their original paths.
Exit the scope before replacing parameters, changing topology or resizing embeddings.

The DPO compatibility baseline evaluates upstream entropy in bounded tiles for large detached FP32 logits.

The compatibility baseline selects large contiguous differentiable FP32 scores using row offsets after validating token indices against the vocabulary.

The optional `jittor_trl_cuda.paired.paired_statistics(trainer)` context targets single-process CUDA DPO with finite FP32 logits, valid token ids, binary masks, precomputed references and a single reverse-KL sigmoid loss. Use first-order training and chosen-first paired batches. Other loss types retain the original path.

Experimental `jittor_trl_cuda.paired.reference_mode(trainer, grad_independent=True)` scopes explicit pre-training `compute_ref_log_probs` calls on a single CUDA DPO process. The caller must verify that a separate, fixed evaluation model has the same mathematical semantics with and without gradient recording. Forward activations may be retained temporarily. Logits are detached immediately. Do not combine with frozen block overrides.

For the initial shared-model CUDA BCO/KTO precomputation on one process, wrap the first `get_train_dataloader()` call in `jittor_trl_cuda.paired.unpaired_reference_mode(trainer, grad_independent=True)`. Verify that gradient recording does not affect forward semantics, including any read-only forward hooks explicitly passed in `observers`. Outputs are detached immediately. Temporary memory may increase. Separate references, PEFT, sharding and other hooks use the original path.

KTO also computes KL scores during training. Under the same shared-model and read-only observer constraints, wrap training separately in `jittor_trl_cuda.paired.kto_kl_mode(trainer, grad_independent=True)`. Only the KL forward enables recording and immediately detaches its output. The ordinary policy gradient path is unchanged.

For single-process CUDA RLOO with zero beta and no reference model, `jittor_trl_cuda.paired.rollout_score_mode(trainer, grad_independent=True)` records and immediately detaches only the old-policy scoring forward during training. Generation and policy backpropagation are unchanged. Verify that model math and any explicitly supplied read-only observers are independent of gradient mode.

For a separate XPO baseline, call `jittor_trl_cuda.enable_score_compatibility(task="xpo")`. Contiguous differentiable FP32 completion slices use bounds-checked flat indices and row-wise logsumexp. The full forward and reward calculation are unchanged. Run separately from `enable()`.

The distillation benchmark uses shared_prefix(..., verify_pair=True). The first matching pair from distinct owners runs independently and compares pre-normalization activations byte for byte on the host. A mismatch disables reuse for the scope. Deterministic mode-independent computation remains required.

When training_features groups offline distillation batches with a frozen teacher, the first student slice is checked bitwise against a single student batch and an independent teacher forward. The first group pays for that teacher call, recorded as group_probes. Only live cache consumption counts toward hits. A failed pair check disables sharing.

With a frozen offline teacher, training_features accepts size=1 to read only the current update and preserve the batch, mask and projections. This mode permits frozen layer replay for deterministic, stable, side-effect-free layers. Independent student and teacher checks still precede first use.

For padded singleton inputs in offline student/teacher windows, run the frozen backbone separately with each original mask and pack only the extracted features. singleton_forwards counts these extractions. Report whole-window time because median cache-hit latency does not measure total throughput.

In an independent baseline process, enable_score_compatibility(task="nash_md") shares XPO completion-view scoring. Nash-MD scores one policy completion under both models and retains mixture generation and the original loss.

Wrap Online DPO training in jittor_trl_cuda.paired.online_pair_slices(trainer) in either process. Only the pinned training step uses slices for two equal groups of one-dimensional CUDA scores (FP32, FP16 or BF16). Other inputs retain split. Global torch functions are unchanged.

jittor_trl_cuda.online_memory exposes two optional scopes for pinned trainers. ppo_independent_forwards disables automatic graph replay during training while preserving the original temperature scaling and gradients. independent_reference disables automatic replay only while scoring a separate Online DPO reference without gradients and restores the previous setting.

compact_completion_scores(trainer) disables automatic graph replay within XPO and Nash-MD scoring. It copies the CUDA FP32 completion slice and synchronizes selected scores before the next forward. Measure the cost of this explicit synchronization separately.

Single-owner deterministic scoring can opt into owner_metadata=True for read-only integer outputs held by the same named backbone attributes. Reuse checks identity, version, shape and contents. Cross-owner reuse is disallowed.

For XPO and Nash-MD, shared_prefix(..., enabled=lambda: scoring_active(trainer)) restricts reuse to scoring inside compact_completion_scores. Generation clears entries and runs the original model. All scoring checks remain active. Import scoring_active from jittor_trl_cuda.online_memory.

jittor_trl_cuda.training.stable_module_walk(model, fixed_topology=True) caches the standard modules() order for single-owner fixed trees. Each call returns a fresh list. For dynamic trees supply topology_version instead and increment on every insertion, removal, reordering or replacement. Changes restore the original traversal.

FP32 token selection uses grouped reduction for vocabulary widths of at least 8192 divisible by four. Direct indices address contiguous rows and reject -100. Shifted labels keep their ignore semantics. Low precision and log_softmax keep their previous implementation.

For DPO with precomputed scores and a separate evaluation reference, pass ordered=True to both paired_statistics and reference_mode. Requires valid tokens, binary masks, no length discount and a grad-independent reference. Measure the extra vocabulary pass separately.

KTO packed_metrics slices contiguous label groups on the stock decoder-only trainer, preserving KL call order. Interleaved labels or a replaced forward keep the trainer forward.


jittor_trl_cuda.prefix.frozen_features requires explicit deterministic=True and a state_token covering external state. The frozen prefix must be pure, with no use of the live final scale, external trainable captures or untracked mutations. Each hit reruns normalization, projection and scoring. Report repeated-input speed separately from changing-input training.

Use stable_trainer(trainer, fixed_topology=True, fixed_trainability=True) to clear and measure gradients only on trainable parameters. The caller must keep trainability constant and frozen gradients absent throughout. Keep the default for dynamic unfreezing or manual gradient writes. Exit checks cannot detect transient changes.

For a fixed single-device module tree with immutable traversal methods, stable_trainer accepts fixed_children=True. It caches direct child order for standard children and dfs methods and keeps all train calls. Leave it disabled for dynamic trees.

For fixed Jittor trees with immutable methods and no custom training flag side effects, opt into stable_mode=True on stable_trainer. Only wholly standard subtrees are eligible, preserving outer custom calls and container traversal methods. Live flags within each subtree must already match the requested mode to skip repeated assignments. Custom train methods and actual transitions retain the original behavior.

In preference and group verification, combining --public-gates with --public-expansions requests packed=True from an installed jittor-transformers build supporting it. Only matched gate pairs are packed. Unmatched expansions stay unchanged. Readout selection remains independent. Verify actual hit counters.

### Composing CUDA optimizations

In an isolated Jittor torch process, explicitly select scopes after setting up the model and adapters. This example assumes a fixed single-device module tree without custom side effects on training flag writes.

```python
from jittor_trl_cuda.training import optimizations

with optimizations(trainer.model, trainer=trainer, fixed_topology=True,
                   stable_mode=True, readout=True) as counts:
    trainer.train()
print(counts)
```

All switches default to off. Model operators require a compatible jittor-transformers CUDA extension. Selecting gates and expansions together packs matched frozen gate pairs only. Selecting expansions alone also handles standalone frozen wide projections. Respect the precision, gradient and storage restrictions of each operator. Compare numerical results, memory and time on actual inputs. Hits do not guarantee acceleration. This interface leaves DeltaNet, sampling and data unchanged. Register scoring separately. Keep exclusive ownership of the model and related methods during the scope.

For supplementary image preference screens, use `tools/benchmark_image_pair.py --model gemma --nonfla --position-source PATH` with a clean TRL 0.29.1 checkout at `0ceb18eaef59c98740ffe74601eb80e99fad64c3` first on the import path. This profile only forwards image positions at two call sites. All arms require the same profile and shape, e.g. `--image-shape 96 144`. Only scoring and answer suffix dispatch accept this additional source digest. Screening does not establish full training support.

To rotate independent training timing runs, set `TRL_BENCH_DEFER_LOGITS=1` in all three processes. Share a fresh empty `--logit-scratch` directory and use native, base and jittor output directories under one parent in any order. Run `python tools/logit_comparison.py SCRATCH OUTPUT_PARENT` before the regular checks. Budget temporary space for all three FP32 dumps. This only applies to benchmarks using record_logits. Native PyTorch remains the reference.

For single-owner Online DPO with CUDA extensions enabled, enter
`jittor_trl_cuda.online_memory.online_suffix(trainer, causal_suffix=True)`
before other trainer wrappers. Both the policy and the independent reference must
honor integer `logits_to_keep` as an exact suffix. Text scoring keeps the entire
context, projects the last completion length plus one positions, and drops the
last position for causal alignment. Generation is unchanged. Vision inputs,
fewer than two retained prompt tokens and unsupported signatures use full projection.
Changing projection row counts may change rounding. Keep this option off when
observers require full position outputs.

For single-process decoder-only CPO in TRL 0.29.1 with nonzero cpo_alpha and no auxiliary loss, eligible CUDA FP32 batches reuse chosen log probabilities for cross entropy. The denominator counts valid chosen tokens across the batch. IPO and SimPO still average per row. Full logits are preserved. The counter is cpo_shared_nll.

For cache-free paired generation, `PairedPrefill(implicit_positions_only=True)` limits sharing to calls that let the model assign positions. Explicit position IDs or extra positional arguments clear the generation cache and run the original forward. The default remains off. Use this only when the separate rollout supplies positions and the paired calls omit them. The option never changes positions or merges distinct inputs.

Generation caches, scoring flags and CUDA call counts apply only within the current thread, asyncio task and active call. Child tasks should open their own scopes. Copied contexts cannot reuse a cache after exit. These checks do not make concurrent model execution or global runtime flags thread-safe.

### Functional L2 normalization for frozen features

With a matching jittor-transformers CUDA extension installed, opt in using `with jittor_trl_cuda.training.optimizations(model, functional_l2=True) as stats:`. The default is off. This selects exact helper formulas in the Python module defining the model class. Enable once for a student and teacher that share the module. Calls through those bindings on the owning thread and asyncio task are in scope. Avoid concurrent module edits and nesting.

The helper packs squared values for eligible frozen noncontiguous FP32 CUDA inputs with last width 2 through 128. Unmatched formulas, inputs requiring gradients and autocast keep the original path. Inspect `stats["functional_l2"]` for binding, selection and fallback counts. Check copying cost and reduction accuracy separately.

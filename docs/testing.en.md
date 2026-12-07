# Testing

[中文](testing.md)

Host gates validate tools and metadata without importing native Jittor: `python tools/run_host_tests.py`.

```bash
python -m pip install -r requirements/upstream.txt
python tools/run_upstream_tests.py --backend jittor --device cpu --suite smoke --evidence "$STATE/official-candidate.json"
# In an independent native PyTorch environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite smoke --evidence "$STATE/official-oracle.json"
```

The smoke suite selects original TestPad; sft/dpo/grpo select complete official trainer test files and may require cached models or optional dependencies. Original pytest node IDs can follow the options. Assertions and fixtures remain unchanged. The runner verifies the installed TRL complete Python file inventory and hashes, then copies only tests/configuration into an external temporary tree. Inherited pytest plugins/addopts are cleared; the upstream datadir plugin is explicitly enabled.

All-skip/xfail or collection-only runs fail. Support import requires every node to pass setup/call/teardown, matching sources/versions/device/hardware and zero fallback delta. Review placement for each test and subprocess. Numerical acceptance uses an independent native reference and a comparison specification for identical inputs and parameters.

[Support records](../support/README.en.md) · [Current support](support.en.md)

The ordinary official runner records `host-execution`. For the official `TestPad` tests, which have no training workers, `--verify-pad-device` sets the selected default device and observes each node's `torch.tensor` results and `pad` inputs and outputs. Jittor tensors are also synchronized and checked for physical residency and dispatch backend. The previous default device is restored afterward. It produces `node-device-verified` and `node_devices` only when every collected node was observed; original tests and assertions are unchanged. This option accepts only `TestPad` nodes and does not establish device execution for other tests, trainers, gradients, or multiprocessing workers. Numerical and training levels still require independent same-input comparisons and dedicated evidence.

Native reference check: PyTorch 2.11.0+cpu with the pinned companion versions passed the 9 original TestPad nodes on CPU. The log-probs utility benchmark also completed a tiny 1×8×32, warmup=1, iterations=2 smoke. The current reference summary and raw-result hash are in support/results.json.

The support table groups official unit tests into one item. Browse the [original tests](../upstream/trl/tests) and [validation details](validation.en.md#unit-tests) for details; [execution summary](validation.en.md#execution-results) retain the recorded coverage.

<a id="acceptance-criteria"></a>

## Acceptance criteria and status meanings

Unverified means matching evidence is missing or incomplete. Unsupported identifies a known restriction; blocked identifies a prerequisite preventing execution. Failure records a violated assertion. Not applicable requires a scenario-specific reason. Partial describes the measured coverage of selected configurations.

| Level | Required evidence |
|---|---|
| Host | Tooling, fixtures, metadata and packaging contracts. |
| L1 — executes | The official API completes successfully on the declared device. |
| L2 — numerical agreement | Independent native PyTorch with the same upstream version, checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare relevant TRL outputs/logits/log-probabilities/rewards/loss and all meaningful input and parameter gradients, including None/zero/NaN/Inf semantics. Declare dtype-specific atol/rtol. For inference or non-differentiable inputs, document why backward is not applicable. |
| L3 — trains | L2 plus multi-step loss, parameter and optimizer-state trajectories; verify checkpoint save/restore continuation where claimed. |
| L4 — performance | Required correctness depth plus realistic workload dimensions, synchronized warm measurements, peak memory, an independent baseline and declared acceptance thresholds. |

### Representative configuration acceptance

Before execution, select a runnable script and model/checkpoint for the available hardware. Record the script, checkpoint, input shape, seed, dtype, device, tolerances, target level and both candidate/reference commands. Compare the same configuration in an independent native PyTorch environment.

Acceptance covers the selected configuration. Other models, precisions, devices and scripts remain unverified. A model exceeding available memory can be left unselected while a smaller representative is validated. Partial coverage preserves the accepted representative result. Record and resolve failures observed in the selected configuration.

Every runtime level requires actual per-node and worker placement on the declared hardware and zero fallback. CPU, CUDA, ROCm and Ascend use independent reference runs on matching physical hardware. The generic runner records parent-process placement; device acceptance additionally requires per-node and worker evidence.

`bounded_pass` records successful official assertions for the listed nodes.

### API training trajectories

`tools/training_parity.py`, `tools/training_vlm.py` and `tools/training_ppo.py` exercise unmodified official Trainer APIs for text, image and PPO representative configurations. They do not execute the example scripts linked by the support table. Independent backend processes share exported initial parameters and buffers. They fix data order and capture inputs, model outputs, loss, gradients, updated parameters and SGD momentum at each step. Image fixtures also capture pixel-input gradients. Workload tensors are checked for CUDA placement; the candidate additionally checks physical residency, dispatch and zero fallback. Import rejects a multimodal trajectory that omits a step’s pixel input, model logits, or pixel gradients. The pixels consumed by the trainer’s loss calculation must match elementwise.

The declared FP32 tolerances are `atol=1e-5, rtol=1e-4`. Fixed rollouts and constrained greedy generation are explicitly scoped and do not establish stochastic sampling, environment or service-training acceptance. Tiny random models and synthetic data test implementation, not pretrained task quality. Each record binds the capture-script hash and artifact digests.

```bash
# In independent native/candidate environments on the same CUDA hardware:
python tools/training_parity.py --backend torch --algorithm sft --initial "$STATE/initial.npz" --output "$STATE/reference"
python tools/training_parity.py --backend jittor --algorithm sft --initial "$STATE/initial.npz" --output "$STATE/candidate"
python tools/training_evidence.py "$STATE/reference" "$STATE/candidate" --output "$STATE/api-acceptance.json"
python tools/support_matrix.py --training-record "$STATE/api-acceptance.json"
```

`api_bounded_pass` uses a separate evidence protocol and collection from official-test `bounded_pass`. Both display partial verification; validation records distinguish API scope, exclusions, numerical error and training steps. Source launchers that import native Jittor first must explicitly call `jittor_trl.arm()`. This training environment also calls `jittor_deepspeed.arm()` for Accelerate's dependency import, without claiming DeepSpeed-engine acceptance.

The training support matrix displays NVIDIA / CUDA, AMD / ROCm and Ascend. CPU testing and recorded CPU evidence remain available in validation. Examples do not require CPU-first acceptance: run the selected configuration directly on its target device against an independent native reference on matching hardware, with the required numerical and gradient comparisons and zero fallback.

Validation shows CPU rows only for recorded CPU selections, results or execution evidence; it does not add an empty CPU checklist to every task.

### Real Gemma 4 image-training trajectories

`tools/real_model_vision_trajectory.py` pairs three FP32 vision DPO or MPO steps on Gemma 4 E2B. Run the reference and candidate sequentially in the same single-GPU Slurm allocation with the same local checkpoint, image and preference example. The profile requires the image-position backport on TRL 0.29.1 and the audited Transformers 5.9.0 wheel. Both backends initialize the five generated audio and text position buffers independently on CUDA. It trains only the vision projection and precomputes the reference scores. See `capture --help` for source and result paths. `compare` checks initial state, inputs, logits, losses, gradients and SGD momentum. Store captures outside the repository.

### Environments and CPU workflows

`training_environment.py` starts a real OpenSpiel Catch service in an independent OpenEnv Python environment. The current CUDA policy selects legal actions, and terminal rewards train GRPO. Observation encoding, environment-token `env_mask`, seed selection for both reward branches and complete training trajectories define a bounded fixture; this does not certify the original examples, other environments or task quality.

The legacy OpenSpiel `reset()` interface in this OpenEnv version does not forward the HTTP seed to the game's random-number generator. The validation worker explicitly calls the original environment's `seed()` before its original `reset()`; transitions, observations and rewards retain their original implementation. `check_openenv_seed.py` checks four complete episodes with seeds 0, 1, 0, 1 for identical repeated-seed states before the paired training runs. Earlier trajectories without seed forwarding cannot establish strict numerical acceptance.

`training_nemo.py` connects the pinned upstream NeMo example's HTTP/parser functions to real Gym weather-tool services. Its native vLLM Qwen3-0.6B rollout policy is frozen, while a tiny random Qwen3 is trained. This validates external-rollout integration and gradient trajectories, not on-policy weight synchronization. Gym is pinned to `69a514999667cebee03d8fd8bd0aec996a54a504`; its configuration JSON must provide `gym_root`, `gym_commit`, `state_root`, `components_root` and `gym_cli`. Service dependencies use separate environments; native vLLM's PyTorch must never enter the Jittor process. Worker/rollout sources and actual interaction-trace digests are included in the comparison.

The strict paired run uses `--max-num-seqs 1 --no-enable-prefix-caching --enforce-eager`; both backends sequentially connect to the same frozen service. Complete rollout tokens, log-probabilities, masks and rewards must match before comparing training values. Earlier runs allowing dynamic batching or prefix reuse returned different external log-probabilities and were not accepted as strict numerical comparisons.

`validate_dataset.py` executes the original UltraFeedback transformation. `validate_judge.py` uses the official `OpenAIPairwiseJudge` against an explicitly configured native vLLM service with client `openai==1.109.1`. Both are CPU workflows: data preparation has no GPU computation, and the judge client does not prove Jittor GPU inference. Compare both backends with `workflow_evidence.py --protocol dataset|judge`, then import separate `workflow_runs` with `support_matrix.py --workflow-record`. This protocol cannot grant CUDA acceptance.

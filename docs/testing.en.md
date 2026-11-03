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

The training support matrix displays NVIDIA / CUDA, AMD / ROCm and Ascend. CPU testing and recorded CPU evidence remain available in validation. Examples do not require CPU-first acceptance: run the selected configuration directly on its target device against an independent native reference on matching hardware, with the required numerical and gradient comparisons and zero fallback.

Validation shows CPU rows only for recorded CPU selections, results or execution evidence; it does not add an empty CPU checklist to every task.

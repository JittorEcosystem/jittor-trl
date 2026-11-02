# Testing

[中文](testing.md)

Host gates validate tools and metadata without importing native Jittor: `python tools/run_host_tests.py`.

```bash
python -m pip install -r requirements/upstream.txt
python tools/run_upstream_tests.py --backend jittor --device cpu --suite smoke --evidence "$STATE/official-candidate.json"
# In an independent native PyTorch environment:
python tools/run_upstream_tests.py --backend torch --device cpu --suite smoke --evidence "$STATE/official-oracle.json"
```

The smoke suite selects original TestPad; sft/dpo/grpo select complete official trainer test files and may require cached models or optional dependencies. Full offline success is not promised. Original pytest node IDs can follow the options. Assertions and fixtures remain unchanged. The runner verifies the installed TRL complete Python file inventory and hashes, then copies only tests/configuration into an external temporary tree. It never imports TRL from the snapshot. Inherited pytest plugins/addopts are cleared; the upstream datadir plugin is explicitly enabled.

All-skip/xfail or collection-only runs fail. Support import requires every node to pass setup/call/teardown, matching sources/versions/device/hardware and zero fallback delta. A parent probe cannot establish placement for every test/subprocess; review each node. Official assertion success is not automatically L2 parity or L3 training acceptance: independent native reference execution and identical input/parameter comparison specifications are required.

[Support records](../support/README.en.md) · [Current support](support.en.md)

The current official runner emits `host-execution`, even with a device probe. Such records are deliberately rejected by support import on every device. A future dedicated acceptance harness must emit `node-device-verified` with `node_devices` proving actual placement for every claimed test; editing these fields by hand is not evidence. No such hardware acceptance has been performed.

Native reference check: PyTorch 2.11.0+cpu with the pinned companion versions passed the 9 original TestPad nodes on CPU. The log-probs utility benchmark also completed a tiny 1×8×32, warmup=1, iterations=2 smoke. These verify reference entry points, not useful performance numbers or candidate support. The current reference summary and raw-result hash are in support/results.json.

The support table groups official unit tests into one item. Browse the [original tests](../upstream/trl/tests) and [validation details](validation.en.md#unit-tests) for details; [execution summary](validation.en.md#execution-results) retain the recorded coverage.

## Representative example configurations

Select the scripts and configurations before running a task: exact model/checkpoint, input size, dtype, chip, target acceptance level and tolerances. Compare against the native reference under the same configuration. A smaller runnable model is a valid representative; a larger model that does not fit is not a failed run of the chosen configuration.

Record passed, failed, blocked and unverified configurations separately, with the actual commands and evidence. Completing the selected configuration at its required acceptance level is sufficient for that scoped acceptance; running every script is not required. Keep other model, precision and hardware combinations unverified. The support table's partial coverage label does not invalidate a passing representative configuration. Runtime identity or node-only evidence still cannot replace the numerical or training checks required by the selected level.

<a id="acceptance-criteria"></a>

## Acceptance criteria and status meanings

**Unverified** means matching evidence is absent or does not reach the required depth; it does not mean unsupported. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim). These definitions do not add achieved levels or new stored statuses.

| Depth | Required evidence |
|---|---|
| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |
| L1: execution | The actual official API completes without errors on the claimed device. Import/collection alone is insufficient; successful execution does not establish numerical agreement. |
| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare TRL forward outputs, logits, log-probabilities, rewards and loss as applicable. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |
| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |
| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |

**Device placement and zero fallback are mandatory at every applicable level**, not a final badge. Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. A parent-process device probe cannot prove every node or subprocess placement. Host-only checks cannot claim any device level.

`bounded_pass` means only the recorded nodes passed their official assertions. It is not automatically L2/L3, full model-family coverage or support for every configuration. Existing evidence keeps its original scope; the criteria above do not upgrade past results.

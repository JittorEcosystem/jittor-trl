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

The support table groups official unit tests into one item. Browse the [original tests](../upstream/trl/tests) and [per-target records](../support/scope.json) for details; [execution results](../support/results.json) retain the recorded coverage.

## Representative example configurations

Select the scripts and configurations before running a task: exact model/checkpoint, input size, dtype, chip, target acceptance level and tolerances. Compare against the native reference under the same configuration. A smaller runnable model is a valid representative; a larger model that does not fit is not a failed run of the chosen configuration.

Record passed, failed, blocked and unverified configurations separately, with the actual commands and evidence. Completing the selected configuration at its required acceptance level is sufficient for that scoped acceptance; running every script is not required. Keep other model, precision and hardware combinations unverified. The support table's partial coverage label does not invalidate a passing representative configuration. Runtime identity or node-only evidence still cannot replace the numerical or training checks required by the selected level.

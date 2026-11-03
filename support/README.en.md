# Support records

[中文](README.md)

scope.json holds official tests and runnable example targets; results.json holds current acceptance; upstream-suites.json selects original tests; case.template.json starts a scenario. Listed-node success requires matching candidate execution evidence.

```bash
python tools/support_matrix.py --record "$STATE/device-acceptance.json" --case official:test:tests/test_utils.py --device cpu --hardware HARDWARE_FROM_RECORD
python tools/support_matrix.py --update
```

Hardware must equal the measured field and all source/version/node lifecycle checks must match. Example targets need reviewed original test mappings before importing test evidence. New rows start unverified; existing evidence/limitations remain. Disappearing entries require explicit review/removal; changed accepted sources block refresh. CI rejects missing rows and stale tables. Example limitations appear in the validation document; test limitations stay in the records while the support page summarizes unit tests in one row. Keep raw logs outside the checkout; Git stores history.

Device acceptance requires `node-device-verified` evidence; see [testing](../docs/testing.en.md).

Group examples by concrete task directory, never by container folders such as scripts or notebooks. Group flat scripts and notebooks by algorithm (such as SFT, DPO or GRPO), linking an existing representative example file. Model variants of the same algorithm stay together; new algorithms require explicit classification. All script variants and their evidence remain separate in scope.json.

<a id="validation-template"></a>

## Validation template

Keep support pages to a short status explanation, links and a matrix. Test statistics belong in validation; acceptance/reproduction rules belong in testing. `tasks.json` stores concise Chinese/English task names and their editorial order, with exactly the discovered task keys and no statuses. Scope and execution records remain the single source for device claims.

`python tools/support_matrix.py --update` generates both bilingual support and validation pages. Without the flag, CI rejects drift in either page; tests verify names, anchors and evidence boundaries. Never hand-edit generated statuses, add dated reports or append narratives.

Each task has one stable anchor and a device table: selected scope, result, evidence and uncovered configurations. Record plans as backend `selection`. Existing execution import requires the original strict source/device/node checks. Host, native-reference and candidate results have separate records. Task evidence links lead to readable execution summaries; machine records remain in this maintainer directory.

The key insertion order in `tasks.json` is the sole manual task priority: unit tests first, then core workflows, extensions, scaling and specialized tasks. Both languages and both pages follow it. Place new tasks explicitly; do not sort by name or validation status.

The training support matrix displays NVIDIA / CUDA, AMD / ROCm and Ascend. CPU testing and recorded CPU evidence remain available in validation. Examples do not require CPU-first acceptance: run the selected configuration directly on its target device against an independent native reference on matching hardware, with the required numerical and gradient comparisons and zero fallback.

Validation shows CPU rows only for recorded CPU selections, results or execution evidence; it does not add an empty CPU checklist to every task.

Task boundaries follow concrete workflows; model, device and launcher variants stay together. `tools/task_sources.py` records complete script ownership. Review a new script’s workflow before updating this inventory and bilingual names. `tasks.json` orders core workflows, extensions, scaling, then specialist tasks and benchmarks.

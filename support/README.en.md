# Support records

[中文](README.md)

scope.json holds official tests and runnable example targets; results.json holds current acceptance; upstream-suites.json selects original tests; case.template.json starts a scenario. Only real candidate evidence can grant listed-node success; reference and host tests cannot.

```bash
python tools/support_matrix.py --record "$STATE/device-acceptance.json" --case official:test:tests/test_utils.py --device cpu --hardware HARDWARE_FROM_RECORD
python tools/support_matrix.py --update
```

Hardware must equal the measured field and all source/version/node lifecycle checks must match. Example targets need reviewed original test mappings before importing test evidence. New rows start unverified; existing evidence/limitations remain. Disappearing entries require explicit review/removal; changed accepted sources block refresh. CI rejects missing rows and stale tables. Example limitations appear in the validation document; test limitations stay in the records while the support page summarizes unit tests in one row. Keep raw logs outside the checkout; Git stores history.

The current official runner emits `host-execution`, even with a device probe. Such records are deliberately rejected by support import on every device. A future dedicated acceptance harness must emit `node-device-verified` with `node_devices` proving actual placement for every claimed test; editing these fields by hand is not evidence. No such hardware acceptance has been performed.

The support page groups examples by task directory. Flat trainer scripts are grouped by public training task (for example SFT); links prefer its CLI entry. All script variants and their evidence remain separate in scope.json.

<a id="validation-template"></a>

## Validation template

Keep support pages to a short status explanation, links and a matrix. Test statistics belong in validation; acceptance/reproduction rules belong in testing. `tasks.json` stores only concise Chinese/English task names, with exactly the discovered task keys and no statuses. Scope and execution records remain the single source for device claims.

`python tools/support_matrix.py --update` generates both bilingual support and validation pages. Without the flag, CI rejects drift in either page; tests verify names, anchors and evidence boundaries. Never hand-edit generated statuses, add dated reports or append narratives. Reuse the layout, not this repository's evidence.

Each task has one stable anchor and a device table: selected scope, result, evidence and uncovered configurations. Plans may be recorded as backend `selection`, but never grant a pass. Existing execution import requires the original strict source/device/node checks. Host and native-reference results remain separate from Jittor acceptance. Task evidence links lead to readable execution summaries; machine records remain in this maintainer directory.

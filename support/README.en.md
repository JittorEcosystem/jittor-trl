# Support records

[中文](README.md)

scope.json holds official tests and runnable example targets; results.json holds current acceptance; upstream-suites.json selects original tests; case.template.json starts a scenario. Only real candidate evidence can grant listed-node success; reference and host tests cannot.

```bash
python tools/support_matrix.py --record "$STATE/device-acceptance.json" --case official:test:tests/test_utils.py --device cpu --hardware HARDWARE_FROM_RECORD
python tools/support_matrix.py --update
```

Hardware must equal the measured field and all source/version/node lifecycle checks must match. Example targets need reviewed original test mappings before importing test evidence. New rows start unverified; existing evidence/limitations remain. Disappearing entries require explicit review/removal; changed accepted sources block refresh. CI rejects missing rows and stale tables. Example limitations appear in their rows; test limitations stay in the records while the support page summarizes unit tests in one row. Keep raw logs outside the checkout; Git stores history.

The current official runner emits `host-execution`, even with a device probe. Such records are deliberately rejected by support import on every device. A future dedicated acceptance harness must emit `node-device-verified` with `node_devices` proving actual placement for every claimed test; editing these fields by hand is not evidence. No such hardware acceptance has been performed.

The support page groups examples by task directory. Flat trainer scripts are grouped by public training task (for example SFT); links prefer its CLI entry. All script variants and their evidence remain separate in scope.json.

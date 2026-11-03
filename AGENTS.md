# Repository rules

- Own only this downstream integration. General tensor semantics belong in Jittor or jittor-compat.
- Synchronize before editing; preserve local changes and record the source baseline.
- Retain source/version guards and rollback/ownership negative tests.
- Run tools/run_host_tests.py and tools/check_package.py for integration or packaging edits.
- Host contracts do not establish numerical/device support; device claims need real execution.
- Keep Chinese and English user documentation paired. Raw logs, caches and models stay outside this checkout.
- Stage explicit task paths. Do not publish credentials.

- Follow `support/README.md#validation-template`. Support/validation pages are generated together by `tools/support_matrix.py`; never hand-edit them or add dated narrative reports. Keep task names bilingual, anchors stable, and device states evidence-bound. Run the generation check and template regressions for edits.

- Follow the vLLM reader template: one unit-test row first, then official example task directories. Public/internal CLI modules belong in tutorial navigation, not support rows. Preserve their underlying records. Keep bilingual task names solely in `support/tasks.json`, three accelerator links per support row, and task-first validation sections.

- `support/tasks.json` key insertion order is the sole manual task priority. Keep unit tests first, then core workflows, extensions, scaling and specialized tasks; render both languages and both support/validation pages in that order. Explicitly place new tasks; never alphabetize or sort by validation status.

- The training support matrix displays CUDA, ROCm and Ascend only (`SUPPORT_DEVICES`); evidence validation retains CPU plus all three accelerators (`DEVICES`). Keep CPU runners, CI and validation history. Examples do not require CPU-first acceptance: compare directly on the target hardware with the independent native backend, preserving numerical/gradient and zero-fallback checks.

- In validation task tables, render CPU only when a CPU selection, status or execution record exists; omit empty CPU placeholders while preserving recorded CPU evidence.

- Never use container directories such as `examples/scripts` or `examples/notebooks` as task rows. Flat examples need explicit algorithm ownership and a real representative file link; model variants may share that algorithm task. Preserve per-source evidence when regrouping.

- Review every official example against `tools/task_sources.py`: each script has exactly one semantic task owner. A new nested script requires explicit review, even under an existing directory. Independent algorithms/workflows stay separate; model/device/launcher variants stay together. Order core training/inference before extensions, scaling and specialist benchmarks. Preserve per-source evidence when regrouping.

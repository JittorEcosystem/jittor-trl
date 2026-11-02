# Repository rules

- Own only this downstream integration. General tensor semantics belong in Jittor or jittor-compat.
- Synchronize before editing; preserve local changes and record the source baseline.
- Retain source/version guards and rollback/ownership negative tests.
- Run tools/run_host_tests.py and tools/check_package.py for integration or packaging edits.
- Host contracts do not establish numerical/device support; device claims need real execution.
- Keep Chinese and English user documentation paired. Raw logs, caches and models stay outside this checkout.
- Stage explicit task paths. Do not publish credentials.

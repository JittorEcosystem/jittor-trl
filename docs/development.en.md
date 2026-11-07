# Development

[中文](development.md)

This repository provides version identity, source-guarded minimal adapters, official validation tools and examples. General computation belongs in Jittor; public Torch semantics belong in compat. Add library-private patches only after a minimal reproducer establishes the need.

For upgrades, pin the official tag/full SHA, preserve original files/licenses, regenerate lock/catalog, review test/example targets and refresh support. Source changes to accepted entries block refresh until evidence is explicitly reviewed. New capabilities start unverified.

```bash
python -m pip install -r requirements/host.txt
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
python -m build --outdir "$STATE/dist"
python tools/check_package.py "$STATE/dist"
```

The wheel contains only version identity and source-guarded minimal adapters; the sdist includes docs/originals/tools. Clone the repository to use the tools. CI does not run JIT or download models.

Discovery includes executable Python entries, shell launchers and code-bearing notebooks. Keep notebook and launcher variants grouped under their official task directory; comment-only relocation stubs are excluded.

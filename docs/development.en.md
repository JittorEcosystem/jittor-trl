# Development

[中文](development.md)

An adapter is not presumed necessary. This repository provides version identity, official validation tools and examples with no module_patches registration. General computation belongs in Jittor; public Torch semantics belong in compat. Add library-private patches only after a minimal reproducer establishes the need. The core historical nightly TRL 0.21.0 dependency is not acceptance evidence for this release.

For upgrades, pin the official tag/full SHA, preserve original files/licenses, regenerate lock/catalog, review test/example targets and refresh support. Source changes to accepted entries block refresh until evidence is explicitly reviewed. New capabilities start unverified.

```bash
python tools/upstream_inventory.py
python tools/support_matrix.py
python tools/run_host_tests.py
python -m build --outdir "$STATE/dist"
python tools/check_package.py "$STATE/dist"
```

The wheel contains only version identity; the sdist includes docs/originals/tools. Clone the repository to use the tools. CI does not run JIT or download models.

# Jittor TRL

[中文](README.md) · [Documentation](docs/index.en.md)

Validate a pinned **TRL** release with **Jittor + jittor-compat**, retaining official trainer APIs. This repository owns source-bound tests, capability tracking and workloads; no library-private runtime patch has been established.

## Versions and status

| Component | Compatible version |
|---|---|
| TRL | 0.29.1 |
| Transformers | 4.56.2 |
| Accelerate / Datasets / NumPy | 1.10.1 / 5.0.1 / 2.2.6 |
| Jittor / jittor-compat | 2.0.2 |
| jittor-trl | 2.0.0.dev1 |

Candidate numerical/device acceptance remains pending. Tool checks and native reference runs do not establish Jittor support. See [feature and hardware support](docs/support.en.md).

## Getting started

1. [Install pinned dependencies and enable the frontend](docs/quickstart.en.md).
2. [Follow pinned official APIs and tutorials](docs/upstream-guide.en.md).
3. [Measure common official utility workloads](docs/benchmarks.en.md).

## Documentation

| Task | Guide |
|---|---|
| Installation | [quickstart](docs/quickstart.en.md) |
| Feature and hardware support | [support](docs/support.en.md) |
| Testing and acceptance | [testing](docs/testing.en.md) |
| Latency and throughput | [benchmarks](docs/benchmarks.en.md) |
| Development | [development](docs/development.en.md) |

## Repository layout

```text
jittor_trl/     Version identity; no empty adapter registration
upstream/       Pinned official originals and provenance
tests/          Tool negative controls
examples/       Minimal official API examples
support/        Capabilities, evidence and template
tools/          Validation, benchmark and maintenance tools
docs/           User and maintainer documentation
```

One repository per downstream project. General computation belongs in Jittor; public Torch semantics belong in compat. Other integrations may reuse this layout but must earn their own acceptance.

[License](LICENSE.txt) · [Official TRL](https://github.com/huggingface/trl)

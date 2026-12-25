# Changelog

## Unreleased

### Added

- LinearSpec training recipes for dense Qwen3.5-2B, 4B and 9B targets, including data preparation, capture, projection fitting and evaluation.
- [CPU examples](docs/quickstart.md) for tracing one speculative decoding round and training a tiny draft without downloading model weights.
- [PyTorch reference decoding](docs/reference.md) and [SGLang serving](docs/inference.md), with experimental batched drafting for 4B text and image inputs.
- [Benchmark sweeps](docs/sweep.md), paired comparisons and [ablation guides](docs/ablations.md) for local experiments.
- CPU continuous integration, issue forms and a pull request checklist.

### Fixed

- [Quick Start benchmark preparation](docs/sweep.md#benchmark-the-quick-start-draft) now keeps one request per distinct prompt token sequence and reports duplicates. Training and offline evaluation still use the original splits.
- The sweep now directs conversation inputs to the chat-template rendering step before launch.
- Automatic head selection uses the target configuration as well as the GPU. The [experimental H100 persistent path](docs/hopper.md) is limited to compatible 4B targets.

### Availability

This repository contains code and scripts only. It does not include trained checkpoints, fitted projections or datasets. See [what you can reproduce](docs/reproduction.md).

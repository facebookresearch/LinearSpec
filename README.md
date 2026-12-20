# LinearSpec

[**LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**](https://arxiv.org/abs/2612.02985)

Haiyu Wang, Sai Qian Zhang, Steven Li

LinearSpec uses a hybrid vision-language model's own memory for speculative decoding. Instead of maintaining a separate key-value cache for the long input, the drafter reads the target model's cached keys and values, recurrent states, and convolution states. It proposes a block of tokens for the target model to verify.

This is a **code-only release**. It contains no model weights or datasets. Fit the entry projection using your own local Qwen3.5 target and training inputs. The portable trainer uses precomputed text captures on one device, not the paper's distributed training or multimodal data pipeline. The fused LinearSpec serving path requires SGLang 0.5.21 and a full NVIDIA A100 (108 SMs).

## How the pieces fit

1. [Prepare text and capture decoder inputs](docs/data.md). Each file holds one document, with the target's next-token predictions and inputs to selected layers.
2. [Fit the entry projection](docs/lift.md) on the training split. Its 16 slots share one encoder. DFlash and DSpark skip this step.
3. [Train a draft](docs/training.md) for Qwen3.5-2B, 4B or 9B. The three families have separate recipes; DSpark is a reimplementation, not an official checkpoint.
4. [Evaluate or serve](docs/inference.md). Offline acceptance on held-out captures and measured decoding throughput are different metrics.

## Run a CPU test

The entry projection test uses synthetic tensors, so you can run it without a GPU, checkpoints, or datasets. From the repository root:

```bash
python3.12 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests/integration/test_lift.py
```

## Train or run a draft model

Use **separate environments** for training and serving. The two stacks require different versions of Transformers. Follow the [setup guide](docs/setup.md) for the full installation steps, including the required development revision of Speculators for training.

- **Training:** Run `python -m pip install -e '.[train,test]'`, then install Speculators. [Prepare your data](docs/data.md), [fit the entry projection](docs/lift.md), then [train the drafter](docs/training.md).
- **Inference:** In a fresh environment, run `python -m pip install -e '.[serve]'`. Follow the [inference guide](docs/inference.md) to run the drafter with SGLang 0.5.21.

## Citation

```bibtex
@misc{wang2026linearspec,
  title = {{LinearSpec}: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models},
  author = {Haiyu Wang and Sai Qian Zhang and Steven Li},
  year = {2026},
  eprint = {2612.02985},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2612.02985}
}
```

## Contributing

See the [contribution guidelines](CONTRIBUTING.md) and [code of conduct](CODE_OF_CONDUCT.md).

## License

The majority of LinearSpec is licensed under CC-BY-NC, however portions of the project are available under separate license terms: SGLang is licensed under the Apache 2.0 license.

See [LICENSE](LICENSE) for the full CC BY-NC 4.0 terms. The [third-party notices](THIRD_PARTY_NOTICES.md) identify the code covered by the [Apache 2.0 license](licenses/Apache-2.0.txt).

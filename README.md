# LinearSpec

[**LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**](https://arxiv.org/abs/2612.02985)

Haiyu Wang, Sai Qian Zhang, Steven Li · [arXiv:2612.02985](https://arxiv.org/abs/2612.02985)

**LinearSpec drafts up to 15 tokens without a second prompt prefill or a separate draft key-value (KV) cache.** A hybrid vision-language model has already encoded the prompt in its recurrent states, convolution histories and attention cache. LinearSpec reads that memory directly and lets the target model verify the proposals.

**Code only.** No model weights, fitted projections or datasets are included. Both [CPU checks](#quick-start) use synthetic inputs. For real experiments, supply your own local Qwen3.5 target, tokenizer and data.

## How it works

A round starts with one known token, the **anchor**. The target has processed everything before it. The drafter uses fine-tuned copies of the target's last four layers. A rank-256 projection estimates the input to the first copied layer for the anchor and 15 future positions, so all four layers can run once over the block.

```text
Inputs to one round                  LinearSpec

Anchor + latest KV and conv rows --> Entry projection (16 slots)
                                       |
Recurrent and convolution states --> 3 Gated DeltaNet (GDN) layers
                                       |
Target's final attention cache ----> Causal attention + successor read
                                       |
Anchor, then earlier proposals ----> Sequential GDN head + bigram pointer
                                       |
                                       v
                                     Target verifies the proposed chain
```

The sequential head conditions each proposal on the previous token. The pointer can suggest what followed the same pair of tokens earlier in the text. Only the target commits state; the drafter advances scratch copies of the recurrent states. This avoids storing a second copy of the prompt, but attention and lookups still cost more on longer inputs.

[Walk through a decoding round](docs/method.md) to see how the target accepts a prefix and rejects the rest.

## Results from the paper

On **160 documents supplied as page images at 128K tokens**, LinearSpec decoded **17.1% faster than DFlash** and **8.6% faster than DSpark**. On short text it roughly matched DFlash and trailed DSpark.

| Qwen3.5-4B workload | Prompts | vs. DFlash | vs. DSpark |
| --- | ---: | ---: | ---: |
| Short text | 150 | +0.6% | −7.8% |
| Long text, 8K–128K, excluding synthetic retrieval | 300 | +9.0% | +4.2% |
| Page images, 128K (document QA and GovReport) | 160 | +17.1% | +8.6% |
| All long multimodal, 128K (those documents plus 56 subtitled videos) | 216 | +15.4% | +8.2% |

These are [paper measurements](https://arxiv.org/abs/2612.02985) of **relative decode speed** (LinearSpec / baseline − 1), not end-to-end speedups. The authors used greedy decoding, batch size 1, SGLang 0.5.21 and one A100 80 GB per server. They retrained DFlash and reimplemented DSpark using the same training data and schedule as LinearSpec. Decode speed excludes prefill; including it, total time on the 216-prompt multimodal set was only 2.0% shorter than with DFlash.

## Quick start

Run from the repository root on Linux with Python 3.12. Neither check needs a GPU or a downloaded checkpoint.

### 1. Check the entry projection on CPU

```bash
python3.12 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q tests/integration/test_lift.py
```

This checks the layer layout, document boundaries and the streaming fit against a dense reference.

### 2. Train a tiny draft on CPU

In a fresh shell, follow [Training and capture](docs/setup.md#training-and-capture) to create the **training environment**. It requires `python -m pip install -e '.[train,test]'` **and** the pinned Speculators source revision with its matching `hs_connectors`. Run this example once (skip it here if you already ran it during setup):

```bash
python examples/quickstart.py --work-dir ../linearspec-demo
```

Choose a new directory. The [example](examples/quickstart.py) builds a small random Qwen3.5 model, captures layer inputs, fits the projection, takes four optimizer steps and reloads the draft to evaluate a different synthetic document. See the [quickstart guide](docs/quickstart.md) for expected output. This checks the pipeline, not speed or model quality.

### 3. Choose an inference path

With your own trained draft, run `python -m linear_spec.doctor` to check which text path fits the current software and hardware. Use the [PyTorch reference](docs/reference.md) to inspect token choices without SGLang. For [fused serving](docs/inference.md), the launcher now prepares the temporary DFLASH configuration automatically. **Neither path requires a trained DFlash baseline.**

## Support and known limits

| Area | What this repository supports |
| --- | --- |
| Targets | Dense Qwen3.5-2B, 4B and 9B. The [recipes](configs/e3/arms.json) cover LinearSpec, DFlash and the paper's DSpark reimplementation. |
| Local training | One device and one document per update. Use text captures or [experimental local image captures](docs/multimodal.md). This is not the distributed training pipeline from the paper. |
| PyTorch reference | Single-prompt greedy text generation using a matching target and draft. Recomputes the prefix to inspect correctness; not a speed benchmark. |
| Offline evaluation | Teacher-forced acceptance on held-out captures in the training environment. Use served runs to measure decode speed. |
| Fused LinearSpec worker | Greedy chains in SGLang 0.5.21 on **one full NVIDIA A100 (SM80, 108 SMs)**. No H100, MIG partition or CPU serving path for this worker. See [inference](docs/inference.md) for CUDA build requirements and the token ranking file. |

**GPU output parity:** Greedy verification does not guarantee identical token sequences across GPU execution paths. In a Qwen3.5-4B check, one open-ended image description differed from plain autoregressive decoding. Stock DFlash and LinearSpec produced the same sequence on that example. These checks used synthetic images, not the paper's long-document benchmark.

Use **separate training and serving environments**: they pin different Transformers versions. Install `python -m pip install -e '.[serve]'` in a fresh environment for SGLang. For optional local response generation with vLLM, use `python -m pip install -e '.[regenerate]'` in the training environment. See [setup](docs/setup.md) for the complete instructions.

## Repository guide

1. [Prepare data](docs/data.md) and choose the [capture layers for your recipe](docs/training.md). Split documents before capture and keep the target revision fixed.
2. [Fit the entry projection](docs/lift.md) on the training split only. DFlash and DSpark use different capture layers and skip this fit.
3. [Train a draft](docs/training.md) and [evaluate or serve it](docs/inference.md). See also the [multimodal guide](docs/multimodal.md) and [reference](docs/reference.md).
4. Trace the implementation from the [draft model](src/linear_spec/speculators_ext/model.py) to [offline evaluation](src/linear_spec/eval/evaluate.py) or the [SGLang worker](src/linear_spec/runtime/sglang_gdn.py).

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

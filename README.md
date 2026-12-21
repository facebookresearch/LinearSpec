# LinearSpec

[**LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**](https://arxiv.org/abs/2612.02985)

Haiyu Wang · Sai Qian Zhang · Steven Li

[Paper](https://arxiv.org/pdf/2612.02985) · [Method](#how-it-works) · [Results](#results-from-the-paper) · [Quick start](#quick-start) · [Training](#training-roadmap) · [Serving](#linearspec-serving-hardware) · [Citation](#citation)

**LinearSpec drafts up to 15 tokens per round without a separate draft KV cache.** The target vision-language model processes the prompt once. LinearSpec reads the recurrent states and attention cache that the target already keeps, so the drafter never has to prefill the text and images again.

On **160 documents presented as page images at 128K tokens**, Qwen3.5-4B decoded **17.1% faster with LinearSpec than with DFlash** and **8.6% faster than with DSpark**. These [paper results](https://arxiv.org/pdf/2612.02985#page=21) measure decoding, not end-to-end latency.

![Qwen3.5-4B shares memory with LinearSpec. At 128K the decode gains over DFlash and DSpark are 11.8% and 5.1% for document QA, and 19.4% and 10.1% for GovReport. On a separate multi-page set LinearSpec commits 3.29 tokens per round at 128K, versus 2.93 for DSpark and 2.75 for DFlash.](docs/assets/performance.svg)

*Adapted from [Figure 1](https://arxiv.org/pdf/2612.02985#page=1). Left: decode speed on the two document tasks above. Right: acceptance length on a separate set of multi-page documents. DSpark leads at 8K; LinearSpec leads from 32K onward.*

**Code and scripts only.** Because of the training data terms, this release does not include the trained drafts. We also do not distribute target weights, fitted projections or datasets. [Try the CPU example](#quick-start) without downloading a model, or [train with your own data](docs/training_walkthrough.md).

## How it works

The **anchor** is the token the target just chose but has not yet processed. LinearSpec first estimates hidden states for a whole block, then chooses tokens one at a time. The four inherited layers run **once per block**, not once per token.

![One round on Qwen3.5-4B: entry projection, inherited GDN layers, attention with a successor read, sequential GDN head and context pointer. The target verifies the proposals in one pass.](docs/assets/architecture.svg)

*Adapted from [Figure 2](https://arxiv.org/pdf/2612.02985#page=3). Blue blocks start from the target's weights. Purple blocks are new. Layer numbers below refer to Qwen3.5-4B.*

1. **Estimate 16 slot inputs.** A [rank-256 projection](docs/lift.md) maps the anchor embedding and newest cache rows to the inputs of layer 28: one anchor and 15 proposal slots.
2. **Continue the target's state.** Fine-tuned copies of Gated DeltaNet (GDN) layers 28–30 advance scratch copies of the target's recurrent states and convolution histories.
3. **Read what came next.** Attention layer 31 reads the target's KV cache in place. Four [successor heads](src/linear_spec/models/target_top.py) each find eight matching positions and retrieve the values that followed them.
4. **Condition on earlier proposals.** A [sequential GDN head](src/linear_spec/speculators_ext/markov.py) starts from the target's layer-30 state and combines each slot's hidden state with the preceding token.
5. **Look up repeated text.** The [context pointer](src/linear_spec/models/pointer.py) finds the latest earlier occurrence of the last two tokens. A learned gate controls how much to favor the token that followed them.

The [target verifies the block](src/linear_spec/runtime/sglang_gdn.py) in one pass. If the draft proposes `C D F` and the target chooses `C D E`, the round emits `C D E`. Only the target updates committed memory. [Trace the example in code](docs/method.md).

## Results from the paper

The advantage over retrained DFlash grows with context. Removing synthetic retrieval narrows it. On short text, LinearSpec roughly matches DFlash (+0.6%) and trails our DSpark reimplementation (−7.8%) at 4B.

| Relative decode speed vs. DFlash | 8K | 32K | 128K | 128K without synthetic retrieval |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | +1.3% | +21.7% | +45.6% | +26.3% |
| Qwen3.5-4B | +4.2% | +14.7% | +28.7% | +15.7% |
| Qwen3.5-9B | +2.3% | +16.1% | +32.1% | +19.6% |

[Table 2](https://arxiv.org/pdf/2612.02985#page=5) uses 70 long-text prompts per length. The last column uses the 60 remaining prompts at 128K ([Table 16](https://arxiv.org/pdf/2612.02985#page=25)). The [main comparisons](https://arxiv.org/pdf/2612.02985#page=6) use the same training data, greedy decoding at batch size 1 and SGLang 0.5.21 on one A100 80 GB per server.

**Decode speed excludes prefill.** Across all 216 long multimodal prompts (the 160 documents plus 56 subtitled videos), 4B decoded 15.4% faster than DFlash but total request time fell by only 2.0%. The target still processes the images and prompt. Attention and context lookups also cost more as the prefix grows.

## Quick start

Run from the repository root on Linux with Python 3.12. This CPU example creates a tiny random target, captures its layer inputs, fits the projection, trains a draft and reloads it for evaluation. Choose a **new** work directory outside the checkout.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]' 'speculators==0.9.0'
python -m pip check
python -m linear_spec.doctor train
python examples/quickstart.py --work-dir ../linearspec-demo
```

Expect **4 training steps, 0 skipped documents and 104 held-out anchors**. This checks the pipeline, not model quality or speed. [Expected output](docs/quickstart.md) · [Minimal CPU test](docs/setup.md#core-cpu-check) · [Installation guide](docs/setup.md)

### Train on your own data

For a check of up to two updates, set `MODEL` to a local Qwen3.5-2B target and tokenizer, `INPUT` and `EVAL` to disjoint tokenized JSONL splits, and `RUN` to a new directory. See the [single-GPU guide](docs/single_gpu.md) for the file format and `report.json`. Use `linearspec-4b` or `linearspec-9b` with the corresponding target.

```bash
python examples/train_local.py --model "$MODEL" --arm linearspec-2b \
  --train "$INPUT" --eval "$EVAL" --work-dir "$RUN" --device cuda
```

## Training roadmap

For the full schedule, follow the [walkthrough from raw prompts](docs/training_walkthrough.md). The [paper recipe](docs/paper_training_recipe.md) records the data mixture, optimizer and training budgets separately from the example defaults.

| Phase | What to do | Which checkpoint to use |
| --- | --- | --- |
| Short text · 6 epochs | [Prepare disjoint splits](docs/data.md), capture five layer inputs and fit the entry projection on training data only. | Start the long phase from the final short checkpoint. |
| Long text · 1 epoch | [Continue training](docs/training.md#continue-training) on long examples and replayed short text. Do not refit the projection. | Use the final long checkpoint for **both short and long text**. |
| Images + text · 3 epochs | Continue from the long checkpoint with [single-image captures](docs/multimodal.md) and text replay. | Use the final multimodal checkpoint for **image and long multimodal** evaluation. |

| Target | Capture IDs | Inherited layers | CUDA training loss |
| --- | --- | --- | --- |
| 2B | `19 20 21 22 23` | 20–23 | V3 Triton |
| 4B | `27 28 29 30 31` | 28–31 | V2 chunked |
| 9B | `27 28 29 30 31` | 28–31 | V3 Triton |

For LinearSpec, `--backend paper` selects the compiled training path above. `--backend reference` uses PyTorch; `auto` is the default. [Training backends](docs/training.md#choose-a-training-backend) · [All nine recipes](configs/e3/arms.json) · [Whole-document packing](docs/packing.md) · [Single-node DDP](docs/distributed.md)

## Serving and evaluation

Use the [reference decoder](docs/reference.md) in the training environment to inspect greedy text output. For speed measurements, use a **separate** [serving environment](docs/setup.md#serving). [Launch SGLang](docs/inference.md) with the matching target, trained draft and a token ranking built from training captures only.

**Before installing:** SGLang 0.5.21 requires `cuda-tile==1.6.0rc5`. Our 4B runs on SM80 and SM90 worked with stable `1.6.0`, but it **does not satisfy** that pin. Check [wheel availability](docs/setup.md#serving) and run the [GPU checks](docs/gpu_checks.md).

### LinearSpec serving hardware

The model columns show what `--head-backend auto` selects **without** `--batched`. `torch` is the experimental PyTorch CUDA head, not CPU execution.

| GPU and configuration | 2B | 4B | 9B | `--batched` |
| --- | --- | --- | --- | --- |
| Full A100 (SM80, 108 SMs) | `persistent` | `persistent` | `persistent` | 4B only |
| [Full H100 96 GB](docs/hopper.md) (SM90, 132 SMs) with `LINEAR_SPEC_EXPERIMENTAL_SM90=1` | `torch` | `persistent` | `torch` | LinearSpec 4B only |
| H100 without opt-in, or other NVIDIA GPUs with native BF16 | `torch` | `torch` | `torch` | Not supported |
| CPU or GPU without native BF16 | Not supported | Not supported | Not supported | Not supported |

On H100, only LinearSpec 4B was tested, with text and image inputs. Explicit `persistent` rejects 2B and 9B there before loading weights. Other H100 variants and consumer cards have not been validated. Batched drafting never falls back to `torch`. [Batched LinearSpec](docs/batched_gdn.md) · [Batched images](docs/batched_mm.md) · [Fused baselines on SM80](docs/batched_baselines.md)

### What you can reproduce

You can train and evaluate new drafts on your own inputs. The local pipeline does not reconstruct the paper's data splits, distributed capture system or exact timing runs. See the [paper-to-code guide](docs/reproduction.md) for differences from the original experiments.

| Goal | Start here |
| --- | --- |
| Compare methods (Tables 2–3) | [Train baselines](docs/training.md#choose-a-recipe-and-capture-the-right-layers) · [DSpark V3](docs/dspark_training.md) · [Prepare data](docs/benchmark_data.md) · [Build workloads](docs/workloads.md) · [Paired measurements](docs/paired_runs.md) |
| Test memory and architecture (Tables 4–5) | [Change reads on a trained draft or train a separate control](docs/ablations.md) |
| Measure acceptance, throughput or quality | [Offline acceptance](docs/inference.md#4-offline-al-on-held-out-captures) · [Context and concurrency sweeps](docs/sweep.md) · [Score answers](docs/scoring.md) |
| Inspect the implementation | [Draft model](src/linear_spec/speculators_ext/model.py) · [Offline evaluator](src/linear_spec/eval/evaluate.py) · [Serving worker](src/linear_spec/runtime/sglang_gdn.py) |

[Compare output IDs and stop reasons](docs/inference.md#check-greedy-parity) before interpreting speed. Greedy verification does not guarantee identical outputs across GPU execution paths. In one synthetic image check, both LinearSpec and stock DFlash produced the same description but differed from plain autoregressive decoding.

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

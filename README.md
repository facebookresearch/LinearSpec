<div align="center">

# LinearSpec

**Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**

Haiyu Wang<sup>1,2</sup> · Sai Qian Zhang<sup>2</sup> · Steven Li<sup>1</sup><br>
<sup>1</sup> Meta AI · <sup>2</sup> New York University

[![arXiv: 2612.02985](docs/assets/arxiv.svg)](https://arxiv.org/abs/2612.02985) [![Python 3.12](docs/assets/python.svg)](docs/setup.md) [![Main license: CC BY-NC 4.0](docs/assets/license.svg)](#license)

[Paper](https://arxiv.org/pdf/2612.02985) · [Quick start](#quick-start) · [Method](#how-it-works) · [Results](#results-from-the-paper) · [Training](#training) · [Inference](#inference) · [Evaluation](#evaluation) · [Citation](#citation)

</div>

**LinearSpec drafts directly from a hybrid vision-language model's memory.** It proposes up to 15 tokens per round using the target's recurrent states and key-value (KV) cache. The drafter never needs to prefill the prompt or build a second KV cache.

![Two paths from the same target. DFlash and our DSpark baseline fuse target features and prefill a separate KV cache that grows with the prompt. LinearSpec reads the target's GDN states and KV cache through four inherited layers.](docs/assets/memory-reuse.svg)

## Highlights

- **Decode speed.** On 160 documents presented as page images at 128K tokens, LinearSpec decoded **17.1% faster than DFlash** and **8.6% faster than DSpark** with Qwen3.5-4B, excluding prefill. [Table 11](https://arxiv.org/pdf/2612.02985#page=21)
- **Cache capacity.** With 32K-token inputs, LinearSpec's KV pool held **72.0% more tokens** than DFlash's in the paper's SGLang setup. [Table 24](https://arxiv.org/pdf/2612.02985#page=31)
- **Concurrency.** In a separate test with 32 concurrent 32K-token requests, LinearSpec decoded **29 at once**, versus **17 for DFlash** and **16 for DSpark**. [Table 25](https://arxiv.org/pdf/2612.02985#page=32)

> **Code and scripts only.** Because of the training data terms, this release excludes trained drafts. We also do not distribute target weights, fitted projections or datasets. Both [CPU examples](docs/quickstart.md) run without a model download.

## How it works

1. **Estimate a block.** A rank-256 projection uses the anchor (the token the target just chose) and the newest cache rows to estimate inputs for the anchor and 15 future positions.
2. **Read the target's memory.** Four fine-tuned copies of the target's top layers run once per block. Three Gated DeltaNet (GDN) layers advance temporary copies of the target's states. The attention layer reads the target's KV cache and retrieves values following similar positions.
3. **Propose and verify.** A sequential head chooses tokens in order. A learned pointer can favor the continuation of an exact two-token match. The target verifies the block in one pass and accepts the longest matching prefix, adding its own next token unless generation has ended.

[Architecture and code map](docs/method.md#follow-figure-2-in-the-implementation) · [Worked example](docs/method.md#worked-example-where-acceptance-stops) · [Paper Figure 2](https://arxiv.org/pdf/2612.02985#page=3)

## Results from the paper

**The gain over DFlash grows with context.** On Qwen3.5-4B it rises from +1.9% at 8K to +15.7% at 128K, even after excluding synthetic retrieval. The three panels use the same scale. Each compares LinearSpec with DFlash retrained for that target on the same data.

![Relative decode speed vs. DFlash on long text without synthetic retrieval. From 8K to 128K the 2B result goes from −1.1% to +26.3%, 4B from +1.9% to +15.7%, and 9B from +0.9% to +19.6%.](docs/assets/context-scaling.svg)

[Table 16](https://arxiv.org/pdf/2612.02985#page=25) · Greedy decoding, batch size 1, SGLang 0.5.21, one A100 80 GB per server. Decode speed excludes prefill. [All values, with and without synthetic retrieval](docs/reproduction.md#long-text-by-target-size)

Two limits matter when interpreting the 4B results:

- **Short text:** LinearSpec roughly matched DFlash (+0.6%) and trailed our DSpark reimplementation (−7.8%). [Confidence intervals and workload breakdown](docs/reproduction.md#reading-the-figures-and-tables)
- **End-to-end time:** Across all 216 long multimodal requests, including 56 subtitled videos, LinearSpec decoded 15.4% faster than DFlash but [total request time fell by only 2.0%](https://arxiv.org/pdf/2612.02985#page=29).

## Installation

From the repository root on Linux with Python 3.12, install the core package for the first example:

```bash
python3.12 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -e .
```

For model training and SGLang serving, use [separate environments](docs/setup.md). They require different Transformers versions.

## Quick start

**Trace one round on CPU.** After [installing the core package](#installation), run both cases without weights, a GPU or a training framework:

```bash
python examples/one_round.py
python examples/one_round.py --accept-all
```

The first run prints `Output: C D E | AL: 3`. The draft suggests `C D F`; the target accepts `C D` and supplies `E`. The second run accepts all three proposals and adds `G`, so the acceptance length is 4. The [demo](examples/one_round.py) uses the real pointer and acceptance functions with scripted target predictions. [See the illustrated trace](docs/quickstart.md#trace-a-decoding-round).

**Train a tiny draft on CPU.** In a fresh shell, create the [training environment](docs/setup.md#training-and-capture) and choose a new work directory:

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]' 'speculators==0.9.0'
python -m pip check
python -m linear_spec.doctor train
python examples/quickstart.py --work-dir ../linearspec-demo
```

Expect **4 training steps, 0 skipped documents and 104 held-out anchors**. This exercises capture, fitting, training and evaluation with a random target. [Inspect the outputs](docs/quickstart.md#files-in-the-run-directory).

## Supported models

The recipes target **dense Qwen3.5** models. Each size has LinearSpec, DFlash and DSpark training recipes. The names below select configurations, not downloadable weights.

| Target | LinearSpec recipe | Inherited layers | Batched drafting |
| --- | --- | --- | --- |
| Qwen3.5-2B | `linearspec-2b` | 20–23 | No |
| Qwen3.5-4B | `linearspec-4b` | 28–31 | Experimental, text and images |
| Qwen3.5-9B | `linearspec-9b` | 28–31 | No |

[All nine recipes and capture IDs](docs/training.md#choose-a-recipe-and-capture-the-right-layers) · [Hardware compatibility](docs/inference.md#linearspec-serving-hardware) · [Image inputs](docs/multimodal.md)

## Training

For a single-GPU check of up to two updates, set `MODEL` to your local Qwen3.5-2B target with its tokenizer, `INPUT` and `EVAL` to small, disjoint [tokenized JSONL splits](docs/single_gpu.md#input-checks), and `RUN` to a new directory. Use the training environment, not the core environment.

```bash
python examples/train_local.py --model "$MODEL" --arm linearspec-2b \
  --train "$INPUT" --eval "$EVAL" --work-dir "$RUN" --device cuda
```

This writes `$RUN/short` and `$RUN/report.json`. For a full run, follow the [three-phase walkthrough](docs/training_walkthrough.md): short text (6 epochs), long text (1 epoch), then images and text (3 epochs). Use the **final long checkpoint for all text** and the **final multimodal checkpoint for images**. [Paper settings](docs/paper_training_recipe.md) · [Packing](docs/packing.md) · [Single-node DDP](docs/distributed.md)

## Inference

Check the draft from the single-GPU example against plain greedy decoding in the same training environment:

```bash
python -m linear_spec.runtime.reference --target "$MODEL" --draft "$RUN/short" \
  --prompt 'The first five prime numbers are' --max-new 8 --device cpu --check-greedy
```

`"greedy_match": true` means the verified output IDs match, not that the draft was fast. This FP32 check requires memory for both models. [Reference decoder](docs/reference.md) · [Reading the counters](docs/single_gpu.md#check-the-saved-draft-against-plain-decoding)

For speed measurements, use [SGLang serving](docs/inference.md). The persistent head targets full A100 by default. [H100 96 GB](docs/hopper.md) is opt-in for LinearSpec 4B only. SGLang 0.5.21 requires `cuda-tile==1.6.0rc5`; stable `1.6.0` worked in our checks but does **not** satisfy the pin. [Check wheel availability](docs/setup.md#serving) before installing.

## Evaluation

The sweep compares LinearSpec with **plain autoregressive decoding**, not DFlash. In the serving environment, [set `MODEL`, `RUN`, `DRAFT` and `TOKEN_RANK`](docs/inference.md#1-prepare-serving-inputs). Save held-out requests as `$RUN/eval-requests.jsonl`, one JSON object per line:

```jsonl
{"id":"qa-1","text":"The first five prime numbers are","max_new":32}
```

Use [rendered `text` or prompt-only `input_ids`](docs/sweep.md#inputs-and-safety-checks). If you have `conversations` in `eval-prompts.jsonl`, [apply the target's chat template first](docs/training_walkthrough.md#10-benchmark-held-out-requests). For this check, omit `max_new` or set it to 2–32.

```bash
PROMPTS="$RUN/eval-requests.jsonl"
python -m linear_spec.eval.sweep \
  --target "$MODEL" --draft "$DRAFT" --token-rank "$TOKEN_RANK" \
  --workload "qa:short:$PROMPTS" --methods plain linearspec \
  --context-lengths 40960 --concurrency 1 --warmup 1 --max-new 32 \
  --require-parity --output "$RUN/sweep" --plan-only
```

Inspect `$RUN/sweep/manifest.json`. To [run the comparison](docs/sweep.md#first-run), remove `--plan-only` and choose a new output path. The sweep starts each server in turn. Check [token agreement](docs/inference.md#check-greedy-parity) before interpreting timings. Local runs use your own data and weights, not the original benchmark splits.

## Documentation

- **Understand the method:** [Paper-to-code guide](docs/reproduction.md) · [Memory and architecture ablations](docs/ablations.md)
- **Train a drafter:** [Data preparation](docs/data.md) · [Projection fit](docs/lift.md) · [Training backends](docs/training.md#choose-a-training-backend) · [DSpark V3](docs/dspark_training.md)
- **Benchmark locally:** [Data adapters](docs/benchmark_data.md) · [Workloads](docs/workloads.md) · [Paired runs](docs/paired_runs.md) · [Answer scoring](docs/scoring.md)
- **Serve concurrent requests:** [GPU checks](docs/gpu_checks.md) · [Batched LinearSpec](docs/batched_gdn.md) · [Images](docs/batched_mm.md) · [Baselines](docs/batched_baselines.md) · [Memory policy](docs/memory_policy.md)

<details>
<summary><strong>Repository structure</strong></summary>

```text
LinearSpec/
├── configs/e3/          Training recipes and architecture controls
├── examples/            CPU demos and local training examples
├── src/linear_spec/
│   ├── data/            Prompt preparation, filtering and capture
│   ├── target_model/    Checkpoint loading and state reconstruction
│   ├── models/          Target-layer continuations and context lookups
│   ├── ops/             Reference GDN block operations
│   ├── speculators_ext/ Draft model, training loop and losses
│   ├── runtime/         Reference decoder, SGLang worker and CUDA kernels
│   └── eval/            Acceptance, benchmarking, sweeps and scoring
├── scripts/             Training, evaluation and GPU checks
├── tests/               Unit and integration tests
└── docs/                Guides and paper-to-code references
```

</details>

## FAQ

<details>
<summary><strong>Are pretrained checkpoints available?</strong></summary>

No. The [CPU examples](docs/quickstart.md) need no weights. For real generation, supply a local target and [train a matching draft](docs/single_gpu.md). The tiny CPU verifier does not include a tokenizer.

</details>

<details>
<summary><strong>Which models and GPUs can I use?</strong></summary>

The [recipes](#supported-models) cover dense Qwen3.5-2B, 4B and 9B. The persistent serving head targets a full A100. The experimental H100 96 GB path requires an explicit opt-in and a 4B target. Check the [hardware matrix](docs/inference.md#linearspec-serving-hardware) before using batched drafting.

</details>

<details>
<summary><strong>Can I run LinearSpec without SGLang?</strong></summary>

Yes. Use the [PyTorch reference decoder](docs/reference.md) for greedy text generation and token agreement. It recomputes the prefix, so its timing is not comparable to the fused serving path. The `torch` head in the SGLang launcher is a different option and still requires SGLang.

</details>

<details>
<summary><strong>How can I reproduce the paper's results?</strong></summary>

Use the [paper recipe](docs/paper_training_recipe.md) and [experiment map](docs/reproduction.md) to measure new drafts on your own data. The exact checkpoints, splits and distributed training setup are not included. For each comparison, match the target, prompts, generation limits and concurrency across methods.

</details>

<details>
<summary><strong>Why does LinearSpec need no draft KV cache?</strong></summary>

Each round starts from committed target states and reads the target's attention cache in place. Longer prompts still increase attention and lookup work. SGLang can also reserve an unused initialization pool; the [optional memory policy](docs/memory_policy.md) skips it.

</details>

## Acknowledgements

LinearSpec builds on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B), [PyTorch](https://pytorch.org), [Transformers](https://huggingface.co/docs/transformers/index), [Speculators](https://github.com/vllm-project/speculators), [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) and [SGLang](https://docs.sglang.io). We thank their contributors. See the [third-party notices](THIRD_PARTY_NOTICES.md) for the SGLang code adapted here.

Our comparisons use a retrained [DFlash](https://arxiv.org/abs/2602.06036) and our reimplementation of [DSpark](https://arxiv.org/abs/2607.05147). [Baseline details](docs/inference.md#optional-comparisons) explain how they run in this repository.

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

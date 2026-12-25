<div align="center">

# LinearSpec

**Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**

Haiyu Wang<sup>1,2</sup> · Sai Qian Zhang<sup>2</sup> · Steven Li<sup>1</sup><br>
<sup>1</sup> Meta AI · <sup>2</sup> New York University

[![arXiv: 2612.02985](docs/assets/arxiv.svg)](https://arxiv.org/abs/2612.02985) [![Python 3.12](docs/assets/python.svg)](docs/setup.md) [![Main license: CC BY-NC 4.0](docs/assets/license.svg)](#license)

[Paper](https://arxiv.org/pdf/2612.02985) · [Method](#how-it-works) · [Quick Start](#quick-start) · [Results](#results) · [Documentation](#documentation) · [Citation](#citation)

</div>

**LinearSpec accelerates long-context decoding by drafting directly from the target model's memory.**

The target model processes the prompt once. LinearSpec reuses the target's recurrent states and key-value (KV) cache to propose up to 15 tokens per round. The drafter needs neither a separate prefill nor a KV cache of its own.

![After target prefill, LinearSpec reads the target's recurrent states and KV cache through four inherited layers. The DFlash and DSpark baselines each run six draft layers over the prompt and build a separate KV cache that grows with context length.](docs/assets/memory-reuse.svg)

**Key results on Qwen3.5**

- **128K text:** 15.7%–26.3% faster decoding than retrained DFlash across 2B, 4B and 9B, excluding synthetic retrieval.
- **Document images (4B):** 17.1% faster decoding than DFlash and 8.6% faster than DSpark on 160 prompts.
- **KV cache:** On 32K inputs, SGLang's default pool held 72.0% more tokens for LinearSpec than for DFlash.

Decode speeds exclude prefill. [Full results, settings and limitations →](#results)

## How it works

1. **Estimate a block.** A rank-256 projection uses the token the target just chose (the anchor) and the latest cache rows to estimate inputs for the anchor and 15 future positions.
2. **Run four inherited layers once per block.** Three Gated DeltaNet layers advance temporary copies of the target's states. The attention layer reads the target's KV cache to find what followed similar positions.
3. **Propose and verify.** A sequential head proposes tokens, with a pointer for repeated token pairs. The target verifies the block in one pass, accepts the matching prefix and supplies the next token unless generation has ended.

[Explore the architecture and implementation →](docs/method.md#follow-figure-2-in-the-implementation)

## Quick Start

**Train a draft for Qwen3.5-2B and evaluate it on held-out text.** This example runs on one GPU with native BF16 support and limits training to two updates. Use it to check the pipeline, not to reproduce the paper's results. For full training, follow the [three-phase walkthrough](docs/training_walkthrough.md).

> **Code and scripts only.** We do not distribute trained drafts because of the training data terms. The release also excludes target weights, fitted projections and datasets.

### 1. Install the training environment

Run the commands in the same Bash session from the repository root on Linux with Python 3.12. You only need SGLang for step 5.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]' 'speculators==0.9.0'
python -m pip check
python -m linear_spec.doctor train
```

<details>
<summary><strong>Try it without a GPU or model download</strong></summary>

After step 1, run this instead of steps 2–5. Choose a new output directory.

```bash
python examples/quickstart.py --work-dir ../linearspec-demo
```

This [CPU example](docs/quickstart.md#train-a-tiny-linearspec-draft-on-cpu) creates synthetic data and a tiny random target, fits the projection, trains a draft and reloads it for evaluation. Expect **4 training steps, 0 skipped documents and 104 held-out anchors**. The draft is in `draft/` and the results are in `anchors.jsonl`.

</details>

### 2. Prepare your data

Use a local Qwen3.5-2B checkpoint and tokenizer. Split by source document before generating responses. Choose **one** starting point:

- **Raw prompts:** For inputs such as `{"prompt":"Explain why ice floats."}`, follow [steps 1–4 of the walkthrough](docs/training_walkthrough.md#1-set-up-the-target-and-file-paths), including the vLLM installation. After filtering, keep `MODEL` and run `export DATA="$RUN"` so `DATA` points to the prepared files. Skip the path settings below.
- **Tokenized responses:** Set the paths below. Each [JSONL row](docs/single_gpu.md#input-checks) contains `input_ids` for the prompt and one complete response, plus a `loss_mask` with 0 for prompt tokens and 1 for response tokens.

```bash
# Only if you already have tokenized responses
export MODEL=/path/to/Qwen3.5-2B
export DATA=/path/to/prepared-data
```

In either case, `DATA` must contain `train-short.jsonl` and `eval.jsonl`. Each row must fit within 8,192 tokens and include at least 17 response tokens.

Fitting the projection requires **at least 257 training anchors**. In a response of `n` tokens, a 16-token block can start at `n − 15` positions. The fit uses up to 192 per response. Four 120-token responses therefore provide `4 × (120 − 15) = 420` anchors.

### 3. Train a draft

Choose a **new** output directory outside the checkout. The script creates it. Start with small files: `--max-steps 2` limits training updates, but capture and evaluation still process every row.

```bash
export RUN="$PWD/../linearspec-2b-check"

python examples/train_local.py --model "$MODEL" --arm linearspec-2b \
  --train "$DATA/train-short.jsonl" --eval "$DATA/eval.jsonl" \
  --work-dir "$RUN" --device cuda --max-steps 2 --ce-rows 64
```

The [script](examples/train_local.py) captures target states, fits the rank-256 projection on the training split and trains the draft. It saves the draft to `$RUN/short/`, then reloads it for offline evaluation on `eval.jsonl`.

### 4. Evaluate the saved draft

Read the two acceptance metrics in [`$RUN/report.json`](docs/single_gpu.md#inspect-the-run):

- `anchors.tau` averages acceptance length over **all eligible block starts** (anchors). `$RUN/anchors.jsonl` contains one record per anchor.
- `greedy.al` averages acceptance length over **the anchors visited by greedy speculative decoding**. Each round advances by the number of tokens committed in that round.

To check the generated tokens, compare speculative decoding with plain greedy decoding on the same prompt:

```bash
python -m linear_spec.runtime.reference --target "$MODEL" --draft "$RUN/short" \
  --prompt 'The first five prime numbers are' --max-new 8 --device auto --check-greedy
```

`"greedy_match": true` confirms that the output token IDs matched for this prompt. It does not measure speed.

### 5. Benchmark inference

Keep `MODEL`, `DATA` and `RUN` from steps 2–3. In the training environment, [prepare the timing workload](docs/sweep.md#benchmark-the-quick-start-draft) from `$DATA/eval.jsonl`. The command writes unique prompt-only `input_ids` to `$RUN/eval-requests.jsonl` and reports how many duplicates it removed. Offline evaluation still uses every row.

**Only live timing requires SGLang.** [Check the required wheel](docs/setup.md#serving) before setting up the separate serving environment. Then [compare LinearSpec with plain greedy decoding](docs/sweep.md#time-the-quick-start-draft) on the same requests. If the wheel is unavailable, you can still train, evaluate, [check generated tokens](#4-evaluate-the-saved-draft) and preview the sweep with `--plan-only`.

## Supported models

Each dense Qwen3.5 target has [LinearSpec, DFlash and DSpark recipes](docs/training.md#choose-a-recipe-and-capture-the-right-layers). The names below select configurations, not weights.

| Target | LinearSpec recipe | Inherited layers | Batched drafting |
| --- | --- | --- | --- |
| Qwen3.5-2B | `linearspec-2b` | 20–23 | No |
| Qwen3.5-4B | `linearspec-4b` | 28–31 | Experimental, text and images |
| Qwen3.5-9B | `linearspec-9b` | 28–31 | No |

<a name="results-from-the-paper"></a>

## Results

| Metric | LinearSpec result | Setting |
| --- | --- | --- |
| [Long-text decoding](https://arxiv.org/pdf/2612.02985#page=25) | **15.7%–26.3% faster** than retrained DFlash | 128K text across Qwen3.5-2B, 4B and 9B, excluding synthetic retrieval |
| [Document decoding](https://arxiv.org/pdf/2612.02985#page=21) | **17.1% faster** than DFlash and **8.6% faster** than DSpark | Qwen3.5-4B, 160 page-image prompts in MMLongBench's 128K setting |
| [KV cache capacity](https://arxiv.org/pdf/2612.02985#page=31) | **72.0% more tokens** than DFlash (950,511 vs. 552,658) | 32K-token inputs; [SGLang 0.5.21](docs/reproduction.md#cache-capacity-and-concurrent-requests) caches all six DFlash draft layers at full length by default |
| [Concurrent decoding](https://arxiv.org/pdf/2612.02985#page=32) | **29** requests at once vs. 17 for DFlash and 16 for DSpark | Separate sweep with 32 concurrent 32K-token text requests |

We retrained DFlash for each target and reimplemented DSpark. All decode speeds exclude prefill.

On Qwen3.5-4B, the decode-speed gain over DFlash rose from **1.9% at 8K to 15.7% at 128K** without synthetic retrieval. On 2B, LinearSpec went from 1.1% slower than DFlash at 8K to 26.3% faster at 128K.

![Long-text decode speed relative to retrained DFlash, without synthetic retrieval. From 8K to 128K, the gain rises from −1.1% to +26.3% on 2B, +1.9% to +15.7% on 4B and +0.9% to +19.6% on 9B.](docs/assets/context-scaling.svg)

[Table 16](https://arxiv.org/pdf/2612.02985#page=25) · Greedy decoding, batch size 1, one A100 80 GB, SGLang 0.5.21. [Results with and without synthetic retrieval](docs/reproduction.md#long-text-by-target-size)

**End-to-end gains depend on the workload.** Across all 216 long multimodal requests on 4B, LinearSpec decoded 15.4% faster than DFlash, but [total request time fell by only 2.0%](https://arxiv.org/pdf/2612.02985#page=29). On short text, LinearSpec roughly matched DFlash (+0.6%) and trailed DSpark (−7.8%) in decode speed. [Confidence intervals and workload details](docs/reproduction.md#reading-the-figures-and-tables)

## Documentation

**Training and SGLang serving need [separate environments](docs/setup.md).** Check [GPU support](docs/inference.md#linearspec-serving-hardware) and [wheel availability](docs/setup.md#serving) before installing the serving stack.

| Goal | Start here |
| --- | --- |
| Train on your data | [Try two updates on one GPU](docs/single_gpu.md) or [follow all three training phases](docs/training_walkthrough.md) |
| Check generated tokens | [Compare the PyTorch reference decoder with plain greedy decoding](docs/reference.md) |
| Serve a draft | [Prepare weights and launch SGLang](docs/inference.md#1-prepare-serving-inputs) · [Image inputs](docs/multimodal.md) |
| Measure speed | [Benchmark the Quick Start draft](docs/sweep.md#benchmark-the-quick-start-draft) · [Compare matched runs](docs/paired_runs.md) |
| Understand token acceptance | [Trace one decoding round on CPU](docs/method.md#worked-example-where-acceptance-stops) |
| Reproduce a paper experiment | [Code and limitations](docs/reproduction.md) · [Training settings](docs/paper_training_recipe.md) · [Ablation studies](docs/ablations.md) |

<details>
<summary><strong>More guides by topic</strong></summary>

- **Training:** [Data preparation](docs/data.md) · [Projection fit](docs/lift.md) · [Backends](docs/training.md#choose-a-training-backend) · [Packing](docs/packing.md) · [Single-node DDP](docs/distributed.md) · [DSpark V3](docs/dspark_training.md)
- **Serving:** [GPU checks](docs/gpu_checks.md) · [Batched LinearSpec](docs/batched_gdn.md) · [Batched images](docs/batched_mm.md) · [Baselines](docs/batched_baselines.md) · [Memory policy](docs/memory_policy.md) · [H100](docs/hopper.md)
- **Evaluation:** [Data adapters](docs/benchmark_data.md) · [Workloads](docs/workloads.md) · [Render chat inputs](docs/training_walkthrough.md#10-benchmark-held-out-requests) · [Score answers](docs/scoring.md)

</details>

<details>
<summary><strong>Repository structure and code entry points</strong></summary>

- **Recipes and examples:** [Model configurations](configs/e3/arms.json), [local training](examples/train_local.py) and [tiny CPU training](examples/quickstart.py).
- **Draft model:** [inherited layers](src/linear_spec/models/target_top.py), [Markov head and pointer](src/linear_spec/speculators_ext/markov.py) and [training loop](src/linear_spec/speculators_ext/train.py).
- **Serving and measurement:** [SGLang worker](src/linear_spec/runtime/sglang_gdn.py), [benchmark client](src/linear_spec/eval/benchmark.py) and [CPU tests](scripts/check_cpu.sh).

</details>

## FAQ

<details>
<summary><strong>Which checkpoint should I evaluate?</strong></summary>

We trained on short text (6 epochs), long text (1 epoch), then images and text (3 epochs). Use the **final long-text checkpoint for all text** and the **final multimodal checkpoint for images**. The [checkpoint guide](docs/reproduction.md#which-checkpoint-to-evaluate) explains how these differ from the short training example.

</details>

<details>
<summary><strong>Can I run LinearSpec without SGLang?</strong></summary>

Yes. The [reference decoder](docs/reference.md) checks greedy text generation in the training environment. It recomputes the prefix, so use the SGLang runtime for timing. Its persistent head targets a full A100 by default. The [experimental H100 96 GB path](docs/hopper.md) requires opt-in and a 4B target.

</details>

<details>
<summary><strong>Does reusing the target's cache make drafting independent of context length?</strong></summary>

No. Attention and pointer lookups still read a growing prefix. SGLang can also reserve memory for an unused draft pool at initialization. See the [memory policy](docs/memory_policy.md) and [capacity experiments](docs/reproduction.md#cache-capacity-and-concurrent-requests).

</details>

## Acknowledgements

LinearSpec builds on [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B), [PyTorch](https://pytorch.org), [Transformers](https://huggingface.co/docs/transformers/index), [Speculators](https://github.com/vllm-project/speculators), [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) and [SGLang](https://docs.sglang.io). We thank their contributors. See the [third-party notices](THIRD_PARTY_NOTICES.md) for the SGLang code adapted here.

We thank the authors of [DFlash](https://arxiv.org/abs/2602.06036) and [DSpark](https://arxiv.org/abs/2607.05147) for their work on speculative decoding. See [how to run the baselines](docs/inference.md#optional-comparisons).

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

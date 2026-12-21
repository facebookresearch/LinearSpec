# LinearSpec

**Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**

Haiyu Wang · Sai Qian Zhang · Steven Li

[Paper](https://arxiv.org/abs/2612.02985) · [Quick start](#quick-start) · [Method](#how-it-works) · [Results](#results-from-the-paper) · [Train](#training-roadmap) · [Serve](#serving-and-evaluation) · [Citation](#citation)

LinearSpec proposes **up to 15 tokens per round without a separate draft KV cache**. Only the target model processes the prompt. The drafter reads the target's existing memory instead of reading the same text and images again.

![The target shares its GDN states and KV cache with LinearSpec. In one verification pass, the target accepts C and D, rejects F and supplies E. The output is C D E.](docs/assets/one-round.svg)

On [160 documents presented as page images at 128K tokens](https://arxiv.org/pdf/2612.02985#page=21), Qwen3.5-4B decoded **17.1% faster with LinearSpec than with DFlash** and **8.6% faster than with DSpark**. The advantage depends on the workload. [See where it helps](#results-from-the-paper).

> **Code and scripts only.** Because of the training data terms, this release excludes trained drafts. We also do not distribute target weights, fitted projections or datasets. The CPU example runs without a model download.

## Quick start

From the repository root on Linux with Python 3.12, run a tiny end-to-end example. It creates a random target, captures its layer inputs, fits the projection, trains a draft and reloads it for evaluation. Choose a **new** work directory outside the checkout.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]' 'speculators==0.9.0'
python -m pip check
python -m linear_spec.doctor train
python examples/quickstart.py --work-dir ../linearspec-demo
```

Expect **4 training steps, 0 skipped documents and 104 held-out anchors**. This checks the pipeline, not model quality or speed. [Expected output](docs/quickstart.md) · [Minimal CPU check](docs/setup.md#core-cpu-check) · [Use a local model](#train-on-your-own-data)

## How it works

The **anchor** is the token the target just chose but has not yet processed. LinearSpec separates the work that can run in parallel from the work that depends on earlier proposals.

1. **Draft a block.** A [rank-256 projection](docs/lift.md) estimates the inputs for the anchor and 15 future positions. The drafter runs four inherited layers once: three Gated DeltaNet (GDN) layers advance temporary state, and one attention layer reads the target's KV cache. A [successor read](src/linear_spec/models/target_top.py) retrieves the values following similar positions in the prefix.
2. **Choose tokens in order.** A [sequential GDN head](src/linear_spec/speculators_ext/markov.py) conditions each proposal on the previous token. When the last two tokens have occurred before, a [learned pointer](src/linear_spec/models/pointer.py) can favor the token that followed them.
3. **Verify once.** The [target](src/linear_spec/runtime/sglang_gdn.py) accepts the longest matching prefix and supplies one bonus token. In the example above, `C D F` becomes `C D E`: two accepted proposals plus `E` give an acceptance length of **3**. Only the target updates committed memory.

[Full architecture and five-step code map](docs/method.md#follow-figure-2-in-the-implementation) · [Trace the token example](docs/method.md#worked-example-where-acceptance-stops) · [Paper Figure 2](https://arxiv.org/pdf/2612.02985#page=3)

## Results from the paper

For short text, LinearSpec roughly matched retrained DFlash (+0.6%) and trailed our DSpark reimplementation (−7.8%). At 128K, it decoded faster than both on page images and long text.

![Qwen3.5-4B relative decode speed against DFlash and DSpark respectively: short text +0.6% and −7.8%; 128K page images +17.1% and +8.6%; 128K text including synthetic retrieval +28.7% and +27.1%. Horizontal lines show 95% confidence intervals.](docs/assets/decode-speed.svg)

[Table 11](https://arxiv.org/pdf/2612.02985#page=21) · Greedy decoding, batch size 1, SGLang 0.5.21, one A100 80 GB per server. Zero means equal decode speed. The short-text interval against DFlash crosses zero, so this comparison does not establish a speedup.

- **Task mix matters.** Excluding synthetic retrieval reduces the 128K text gain over DFlash from +28.7% to +15.7%. [Compare 2B, 4B and 9B](docs/reproduction.md#long-text-by-target-size).
- **Decode speed excludes prefill.** Across all 216 long multimodal requests (160 documents and 56 subtitled videos), 4B decoded 15.4% faster than DFlash but [total request time fell by only 2.0%](https://arxiv.org/pdf/2612.02985#page=29).
- **More requests fit in memory.** In a separate [32-request experiment at 32K](https://arxiv.org/pdf/2612.02985#page=32), LinearSpec decoded **29 at once**, compared with **17 for DFlash** and **16 for DSpark**.

[Document results and acceptance curves](docs/reproduction.md#reading-the-figures-and-tables) · [Paper Figure 1](https://arxiv.org/pdf/2612.02985#page=1) · [Capacity vs. concurrency](docs/reproduction.md#cache-capacity-and-concurrent-requests)

## Training roadmap

### Train on your own data

For a single-GPU check of up to two updates, set `MODEL` to a local Qwen3.5-2B target and tokenizer, `INPUT` and `EVAL` to disjoint [tokenized JSONL splits](docs/single_gpu.md#run-with-your-own-data), and `RUN` to a new directory. For other targets use `linearspec-4b` or `linearspec-9b`.

```bash
python examples/train_local.py --model "$MODEL" --arm linearspec-2b \
  --train "$INPUT" --eval "$EVAL" --work-dir "$RUN" --device cuda
```

### Follow the paper schedule

Start with the [walkthrough from raw prompts](docs/training_walkthrough.md). The [paper recipe](docs/paper_training_recipe.md) records the original data mixture, learning rates and token budgets separately from CLI defaults.

| Phase | Training inputs | Use the final checkpoint for |
| --- | --- | --- |
| Short text · 6 epochs | [Prepare splits](docs/data.md), capture five layer inputs and fit the projection on training data only. | Starting the long phase |
| Long text · 1 epoch | [Continue from short](docs/training.md#continue-training) on long examples and replayed short text. Do not refit the projection. | Both short and long text evaluation |
| Images + text · 3 epochs | Continue from long with [single-image captures](docs/multimodal.md) and text replay. | Image and long multimodal evaluation |

LinearSpec captures five layer inputs but copies only the last four. The extra attention layer supplies KV features to the entry projection. Layer indices start at zero.

| Target | Capture IDs | Inherited layers | CUDA loss with `--backend paper` |
| --- | --- | --- | --- |
| 2B | `19 20 21 22 23` | 20–23 | V3 Triton |
| 4B | `27 28 29 30 31` | 28–31 | V2 chunked |
| 9B | `27 28 29 30 31` | 28–31 | V3 Triton |

[Training backends](docs/training.md#choose-a-training-backend) · [All nine recipes](configs/e3/arms.json) · [Whole-document packing](docs/packing.md) · [Single-node DDP](docs/distributed.md)

## Serving and evaluation

Use the [reference decoder](docs/reference.md) in the training environment for greedy text generation without a server. For speed measurements, install the [separate SGLang environment](docs/setup.md#serving) and run the [GPU checks](docs/gpu_checks.md).

**Dependency note:** SGLang 0.5.21 requires `cuda-tile==1.6.0rc5`. Our 4B checks ran on SM80 and SM90 with stable `1.6.0`, but it **does not satisfy the pin**. Check [wheel availability](docs/setup.md#serving) first.

Set `MODEL`, `DRAFT` and `TOKEN_RANK` to the [matching target, trained draft and ranking file](docs/inference.md#1-prepare-serving-inputs). Build the ranking from training captures only.

```bash
python -m linear_spec.runtime.serve --method linearspec --target "$MODEL" \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK" --dry-run
```

`--dry-run` checks files and flags, not GPU support. Remove it to [start the server](docs/inference.md#2-run-a-server-and-generate). LinearSpec does not build a draft KV cache, but SGLang can still reserve memory for an unused initialization stub. The [optional memory policy](docs/memory_policy.md) skips that pool.

### LinearSpec serving hardware

The model columns show how `--head-backend auto` selects a head **without** `--batched`. `torch` is the experimental PyTorch CUDA head, not CPU execution.

| GPU and configuration | 2B | 4B | 9B | `--batched` |
| --- | --- | --- | --- | --- |
| Full A100 (SM80, 108 SMs) | `persistent` | `persistent` | `persistent` | 4B only |
| [Full H100 96 GB](docs/hopper.md) (SM90, 132 SMs) with `LINEAR_SPEC_EXPERIMENTAL_SM90=1` | `torch` | `persistent` | `torch` | LinearSpec 4B only |
| H100 without opt-in, or other NVIDIA GPUs with native BF16 | `torch` | `torch` | `torch` | Not supported |
| CPU or GPU without native BF16 | Not supported | Not supported | Not supported | Not supported |

Only LinearSpec 4B was tested on H100, with text and images. Explicit `persistent` rejects 2B and 9B there before loading weights. Other H100 variants and consumer cards have not been validated. Batched drafting never falls back to `torch`.

### What you can reproduce

You can train and compare new drafts on your own inputs. The release does not reconstruct the paper's data splits, distributed capture system or exact timings. The [paper-to-code guide](docs/reproduction.md#reading-the-figures-and-tables) explains the DSpark candidate set and the pointer setting for the state-swap experiment.

| Goal | Start here |
| --- | --- |
| Compare drafters (Tables 2–3) | [Train baselines](docs/training.md#choose-a-recipe-and-capture-the-right-layers) · [DSpark V3](docs/dspark_training.md) · [Prepare data](docs/benchmark_data.md) · [Build workloads](docs/workloads.md) · [Paired runs](docs/paired_runs.md) |
| Test the design (Tables 4–5) | [Change memory reads on one trained draft or train separate controls](docs/ablations.md) |
| Measure concurrency (Table 25) | [Batched LinearSpec](docs/batched_gdn.md) · [Batched images](docs/batched_mm.md) · [Fused baselines on SM80](docs/batched_baselines.md) · [Run a sweep](docs/sweep.md) |
| Check acceptance and quality | [Offline acceptance](docs/inference.md#4-offline-al-on-held-out-captures) · [Compare verified outputs](docs/inference.md#check-greedy-parity) · [Score answers](docs/scoring.md) |

Compare token IDs and stop reasons before interpreting speed. Greedy verification does not guarantee identical outputs across GPU execution paths. In one synthetic image check, LinearSpec and stock DFlash produced the same description but differed from plain autoregressive decoding.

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

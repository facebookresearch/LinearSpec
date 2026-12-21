# LinearSpec

**Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**

Haiyu Wang · Sai Qian Zhang · Steven Li

[arXiv:2612.02985](https://arxiv.org/abs/2612.02985) · [PDF](https://arxiv.org/pdf/2612.02985) · [Quick start](#quick-start) · [Method](#how-it-works) · [Results](#results-from-the-paper) · [Training](#training-roadmap) · [Serving](#serving-and-evaluation) · [Citation](#citation)

**LinearSpec drafts up to 15 tokens per round without a separate draft KV cache.** Only the target processes the prompt. The drafter reads the target's recurrent states and attention cache instead of prefilling the same text and images again.

On [160 documents presented as page images at 128K tokens](https://arxiv.org/pdf/2612.02985#page=21), LinearSpec decoded **17.1% faster than DFlash** and **8.6% faster than DSpark** with Qwen3.5-4B. These figures exclude prefill.

![LinearSpec reads a hybrid VLM's GDN states and KV cache. At 128K, decode gains over DFlash and DSpark are 11.8% and 5.1% on document QA and 19.4% and 10.1% on GovReport. On a separate multi-page task, LinearSpec leads in acceptance length from 32K onward.](docs/assets/performance.svg)

**Figure 1** · [Adapted from the paper](https://arxiv.org/pdf/2612.02985#page=1) · [Enlarge](docs/assets/performance.svg)

(a) Illustrative inputs. (b) Decode speed by task. (c) Acceptance length (AL) on a separate multi-page set: tokens committed per round, including the target's bonus token. DSpark leads at 8K; LinearSpec leads from 32K onward.

> **Code and scripts only.** We do not distribute the trained drafts because of the training data terms. Target weights, fitted projections and datasets are not included. [Run a CPU example](#quick-start) without downloading a model, or [train on your own data](#train-on-your-own-data).

## How it works

The **anchor** is the token the target chose but has not yet processed. LinearSpec runs four inherited layers **once per block** to predict hidden states in parallel. A smaller head chooses tokens in sequence.

![Qwen3.5-4B: the newest cache rows feed the entry projection. GDN layers 28 to 30 hand off their state, and attention reads layer 31's KV cache. The sequential head and context pointer propose tokens for the frozen target to verify.](docs/assets/architecture.svg)

**Figure 2** · [Adapted from the paper](https://arxiv.org/pdf/2612.02985#page=3) · [Enlarge](docs/assets/architecture.svg) · [Trace the five steps in code](docs/method.md#follow-figure-2-in-the-implementation)

On Qwen3.5-4B, the drafter inherits the blue layers, adds the purple modules and keeps the gray components frozen:

1. **Entry projection.** A [rank-256 projection](docs/lift.md) combines the anchor embedding, the latest KV rows from layers 27 and 31, and the newest convolution rows. It estimates 16 inputs to layer 28.
2. **Inherited layers.** Fine-tuned copies of Gated DeltaNet (GDN) layers 28–30 advance temporary copies of the target's recurrent states and convolution histories.
3. **Attention and successor read.** Layer 31 attends to the target's prefix KV cache. Four [successor heads](src/linear_spec/models/target_top.py) each find up to eight matching keys and read the values that follow those matches in the prefix.
4. **Sequential GDN head.** Starting from the target's layer-30 state, the [head](src/linear_spec/speculators_ext/markov.py) combines the current slot's hidden state with the previous token, beginning with the anchor.
5. **Context pointer.** The [pointer](src/linear_spec/models/pointer.py) finds the latest earlier occurrence of the last two tokens. A learned gate controls how strongly to favor the text token that followed them.

**The target has the final say.** If the draft proposes `C D F` and the target predicts `C D E`, it accepts `C D` and supplies `E`. That round commits **three** tokens. Only the target updates committed memory. [Worked example](docs/method.md#worked-example-where-acceptance-stops) · [Verification code](src/linear_spec/runtime/sglang_gdn.py)

## Results from the paper

The main comparisons use greedy decoding at batch size 1 in SGLang 0.5.21 on one A100 80 GB per server. DFlash was retrained on the same data. DSpark refers to our reimplementation.

**Long text.** Relative decode speed over DFlash grows with context. The first three columns include synthetic retrieval (70 prompts per length). The last column removes it (60 prompts at 128K).

| Target | 8K | 32K | 128K | 128K without synthetic retrieval |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.5-2B | +1.3% | +21.7% | +45.6% | +26.3% |
| Qwen3.5-4B | +4.2% | +14.7% | +28.7% | +15.7% |
| Qwen3.5-9B | +2.3% | +16.1% | +32.1% | +19.6% |

[Table 2: all targets](https://arxiv.org/pdf/2612.02985#page=5) · [Table 11: confidence intervals](https://arxiv.org/pdf/2612.02985#page=21) · [Table 16: retrieval breakdown](https://arxiv.org/pdf/2612.02985#page=25)

**What changes at 4B?**

- **Short text:** LinearSpec roughly matched DFlash (+0.6%) and trailed DSpark (−7.8%) on [150 prompts](https://arxiv.org/pdf/2612.02985#page=6).
- **Long multimodal inputs:** Across 216 requests (160 documents and 56 subtitled videos), LinearSpec decoded 15.4% faster than DFlash, but [total request time fell by only 2.0%](https://arxiv.org/pdf/2612.02985#page=29). Image processing and target prefill still dominated.
- **Concurrency:** In a [separate run with 32 concurrent 32K-token text requests](https://arxiv.org/pdf/2612.02985#page=32), LinearSpec decoded **29 at once**, versus **17 for DFlash** and **16 for DSpark**. The other requests waited in the queue.

## Quick start

From the repository root on Linux with Python 3.12, run the CPU example below. It creates a tiny random target, captures layer inputs, fits the projection, trains a draft and reloads it for evaluation. Choose a **new** work directory outside the checkout.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]' 'speculators==0.9.0'
python -m pip check
python -m linear_spec.doctor train
python examples/quickstart.py --work-dir ../linearspec-demo
```

Expect **4 training steps, 0 skipped documents and 104 held-out anchors**. This checks the pipeline, not model quality or speed. [Expected output](docs/quickstart.md) · [Minimal CPU test](docs/setup.md#core-cpu-check) · [Installation](docs/setup.md)

### Train on your own data

For a single-GPU check of up to two updates, set `MODEL` to a local Qwen3.5-2B target and tokenizer, `INPUT` and `EVAL` to disjoint [tokenized JSONL splits](docs/single_gpu.md#run-with-your-own-data), and `RUN` to a new directory. For other targets use `linearspec-4b` or `linearspec-9b`.

```bash
python examples/train_local.py --model "$MODEL" --arm linearspec-2b \
  --train "$INPUT" --eval "$EVAL" --work-dir "$RUN" --device cuda
```

## Training roadmap

The example above is a smoke test. For a full run, start with the [walkthrough from raw prompts](docs/training_walkthrough.md). The [paper recipe](docs/paper_training_recipe.md) records the original data mixture, learning rates and token budgets separately from CLI defaults.

| Phase | Inputs and initialization | Use the final checkpoint for |
| --- | --- | --- |
| Short text · 6 epochs | [Prepare splits](docs/data.md), capture five layer inputs and fit the projection on training data only. | Starting the long phase |
| Long text · 1 epoch | [Continue from short](docs/training.md#continue-training) on long examples and replayed short text. Do not refit the projection. | **Both short and long text** evaluation |
| Images + text · 3 epochs | Continue from long with [single-image captures](docs/multimodal.md) and text replay. | **Image and long multimodal** evaluation |

LinearSpec captures five layer inputs but copies only the last four. The extra attention layer supplies the entry projection with KV features. Layer indices start at zero.

| Target | Capture IDs | Inherited layers | CUDA loss with `--backend paper` |
| --- | --- | --- | --- |
| 2B | `19 20 21 22 23` | 20–23 | V3 Triton |
| 4B | `27 28 29 30 31` | 28–31 | V2 chunked |
| 9B | `27 28 29 30 31` | 28–31 | V3 Triton |

[Training backends](docs/training.md#choose-a-training-backend) · [All nine recipes](configs/e3/arms.json) · [Whole-document packing](docs/packing.md) · [Single-node DDP](docs/distributed.md)

## Serving and evaluation

For greedy text generation without a server, use the [reference decoder](docs/reference.md) in the training environment. For speed measurements, install the [separate SGLang environment](docs/setup.md#serving) and run the [GPU checks](docs/gpu_checks.md).

**Dependency note:** SGLang 0.5.21 requires `cuda-tile==1.6.0rc5`. Our 4B checks ran on SM80 and SM90 with stable `1.6.0`, but that version **does not satisfy the pin**. Check [wheel availability](docs/setup.md#serving) first.

Set `MODEL`, `DRAFT` and `TOKEN_RANK` to the [matching target, trained draft and ranking file](docs/inference.md#1-prepare-serving-inputs). Build the ranking from training captures only. Check the configuration before starting the server:

```bash
python -m linear_spec.runtime.serve --method linearspec --target "$MODEL" \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK" --dry-run
```

`--dry-run` checks files and flags, not GPU support. Remove it to [launch the server and generate](docs/inference.md#2-run-a-server-and-generate). LinearSpec does not build a draft KV cache. By default SGLang can still reserve memory for an unused initialization stub; the [optional memory policy](docs/memory_policy.md) skips that pool.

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

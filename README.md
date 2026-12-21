# LinearSpec

[**LinearSpec: Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**](https://arxiv.org/abs/2612.02985)

Haiyu Wang, Sai Qian Zhang, Steven Li · [arXiv:2612.02985](https://arxiv.org/abs/2612.02985)

**LinearSpec proposes up to 15 tokens per round without a separate draft key-value (KV) cache.** Only the target vision-language model prefills the prompt. The drafter reads the target's memory instead of processing the same text and images a second time.

**Code and scripts only.** We reviewed the training data terms under our internal release guidelines. The resulting approval covers code and scripts, not the draft checkpoints trained for the paper. We also do not distribute target weights, fitted projections or datasets.

[Try the CPU example](#quick-start) without downloading a model, [test a local model](docs/single_gpu.md) on tokenized data, or [train from raw prompts](docs/training_walkthrough.md) through the short, long and image phases.

## How it works

The **anchor** is the token the target just chose. A rank-256 projection estimates the hidden inputs for the anchor and 15 future positions. Fine-tuned copies of the target's last four layers process all 16 slots in one pass.

![Qwen3.5-4B passes recent cache rows, recurrent states, convolution histories and its final attention cache to LinearSpec. A sequential head returns proposals for target verification.](docs/assets/architecture.svg)

The three Gated DeltaNet (GDN) layers advance scratch copies of the target states. Attention reads the target's KV cache in place. A sequential head uses earlier proposals and a pointer to repeated text to predict each next token. Only the target commits the matching prefix. Attention and lookups still cost more as context grows. [Trace one round in the code](docs/method.md).

## Results from the paper

On **160 documents presented as page images at 128K tokens**, Qwen3.5-4B decoded **17.1% faster with LinearSpec than with DFlash** and **8.6% faster than with DSpark**. On short text, LinearSpec roughly matched DFlash (+0.6%) and trailed DSpark (−7.8%).

![LinearSpec decode speed gains over DFlash at 8K, 32K and 128K tokens: Qwen3.5-2B +1.3%, +21.7%, +45.6%; 4B +4.2%, +14.7%, +28.7%; 9B +2.3%, +16.1%, +32.1%.](docs/assets/performance.svg)

The chart shows **long text**, including synthetic retrieval. Excluding that task reduces the 4B gain over DFlash at 128K from 28.7% to 15.7%.

The [paper](https://arxiv.org/abs/2612.02985) compares against retrained DFlash and a DSpark reimplementation on the same training data. It measures greedy decoding at batch size 1 in SGLang 0.5.21 on one A100 80 GB per server. **Decode speed excludes prefill.** Across all 216 long multimodal prompts, 4B decoded 15.4% faster than DFlash, but total request time fell by only 2.0%.

## What you can reproduce

This repository adapts the research implementation for standalone use. You can train a draft, inspect its proposals and compare it with plain decoding, DFlash and our DSpark reimplementation on your own inputs. Use [one GPU](docs/single_gpu.md) or [single-node DDP](docs/distributed.md) with local captures. Use [whole-document packing](docs/packing.md) to train on fixed-width sequences. The original distributed capture system and data splits are not included. The [workload builders](docs/workloads.md) and [paired measurements](docs/paired_runs.md) support new comparisons, not a rerun of the full benchmark suite.

The [paper reproduction guide](docs/reproduction.md) maps Tables 2–5 to the available scripts. The [paper training recipe](docs/paper_training_recipe.md) separates the reported data mixture, sequence lengths and optimizer settings from the local examples.

- **Explore the model:** [intervene on memory reads or train a design control](docs/ablations.md). These are different experiments: turning off a trained pointer does not produce a draft trained without it.
- **Train baselines:** use the standard DFlash recipe or opt in to [DSpark V3 training](docs/dspark_training.md) with `--backend paper`.
- **Measure concurrency:** run [batched LinearSpec](docs/batched_gdn.md) or [batched DFlash and DSpark](docs/batched_baselines.md) on a full A100 with dense Qwen3.5-4B, including [image inputs](docs/batched_mm.md). Per-request drafting remains the default.
- **Check and compare:** run the [GPU checks](docs/gpu_checks.md), [prepare local benchmark data](docs/benchmark_data.md), then [sweep context limits and concurrency](docs/sweep.md) to compare acceptance and throughput.
- **Measure quality:** [score saved completions](docs/scoring.md) against a separate answer file. Task scores, exact token agreement and decoding speed answer different questions.

## Quick start

Run from the repository root on Linux with Python 3.12. The first two examples need neither a GPU nor a model download.

### Check the entry projection

```bash
python3.12 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -e '.[test]'
python -m pip check
python -m linear_spec.doctor core
python -m pytest -q tests/integration/test_lift.py
```

### Train a tiny draft on CPU

In a fresh shell, follow [Training and capture](docs/setup.md#training-and-capture). Install with `python -m pip install -e '.[train,test]' 'speculators==0.9.0'`. Speculators includes the matching connector dependency. Run the [example](examples/quickstart.py) once, choosing a **new** directory:

```bash
python examples/quickstart.py --work-dir ../linearspec-demo
```

The example captures a random target's layer inputs, fits the projection, trains a draft and reloads it for evaluation. Look for **4 training steps, 0 skipped documents and 104 held-out anchors**. See [expected output](docs/quickstart.md). This checks the pipeline, not speed or model quality.

### Train on your own data

Set `MODEL` to your local target, `INPUT` and `EVAL` to disjoint tokenized JSONL splits, and `RUN` to a new directory. The [single-GPU walkthrough](docs/single_gpu.md) shows the input format. Match `--arm` to your target: `linearspec-2b`, `linearspec-4b` or `linearspec-9b`. For text, the example uses the local tokenizer, not an image processor. It checks the target size and mask ID before capture and records per-stage time and GPU tensor memory in `report.json`.

```bash
python examples/train_local.py --model "$MODEL" --arm linearspec-2b \
  --train "$INPUT" --eval "$EVAL" --work-dir "$RUN" --device cuda
```

For the original LinearSpec training computation, use `--backend paper` on CUDA. It selects the 4B chunked loss or the 2B/9B fused Triton loss and compiles the training forward. `--backend reference` keeps the portable PyTorch implementation. The default, `auto`, chooses between them. See [training backends](docs/training.md#choose-a-training-backend) for supported shapes, memory settings and the difference from serving.

## Training roadmap

**Starting from raw prompts?** Follow the [end-to-end walkthrough](docs/training_walkthrough.md). The command above is a two-update smoke test, not the full schedule.

1. **Prepare data.** Split by source, select prompts, generate responses and filter short and long training rows. Keep evaluation requests separate.
2. **Train on short text.** Capture five target layer inputs, fit the rank-256 projection once, then train the draft for six epochs.
3. **Continue on long text.** Capture longer rows separately and train for one epoch from `short/`. Use `long/` for **both** short- and long-text evaluation.
4. **Optional image phase.** Mix image-conditioned captures with training text and continue from `long/` for three epochs. Use `mm/` for image evaluation.

### Reproduction checklist

| Target | LinearSpec capture IDs | CUDA paper loss |
| --- | --- | --- |
| Qwen3.5-2B | `19 20 21 22 23` | V3 |
| Qwen3.5-4B | `27 28 29 30 31` | V2 |
| Qwen3.5-9B | `27 28 29 30 31` | V3 |

- **You supply:** a local target and tokenizer, disjoint training and held-out inputs, and a processor for images. Use your own data and models under terms that permit your use.
- **You build:** captures, the fit, the draft checkpoints and, for SGLang, a token ranking from training captures only. [Baseline recipes](docs/training.md#choose-a-recipe-and-capture-the-right-layers) use different layers and no projection fit.
- **You measure:** [offline acceptance](docs/inference.md#4-offline-al-on-held-out-captures) on held-out responses or [served speed and token agreement](docs/paired_runs.md) on prompt-only requests.

## Support and known limits

| Path | Scope |
| --- | --- |
| [Recipes](configs/e3/arms.json) | Dense Qwen3.5-2B, 4B and 9B targets. LinearSpec, DFlash and the paper's DSpark reimplementation. |
| [Local training](docs/training.md) | One document per worker per update by default, or one [fixed-width pack](docs/packing.md) with `--pack-length`. Run on a single device or use [torchrun on one node](docs/distributed.md). Supports text and [experimental image captures](docs/multimodal.md). |
| [PyTorch reference](docs/reference.md) | Greedy text generation for one prompt. Recomputes the prefix to inspect token choices, not to benchmark speed. |
| [Offline evaluation](docs/inference.md) | Teacher-forced acceptance on held-out captures. Use served runs to measure decode speed. |
| [SGLang worker](docs/inference.md) | Single-GPU greedy decoding. LinearSpec requires a trained draft and a token ranking. See the selection rules below. |

### LinearSpec serving hardware

The 2B, 4B and 9B columns show what `--head-backend auto` selects **without** `--batched`. `torch` is the experimental PyTorch **CUDA** head, not CPU execution. A backend choice does not mean that every model and device combination has been tested.

| GPU and configuration | 2B | 4B | 9B | `--batched` |
| --- | --- | --- | --- | --- |
| Full A100 (SM80, 108 SMs) | `persistent` | `persistent` | `persistent` | 4B only |
| [Full H100 96 GB](docs/hopper.md) (SM90, 132 SMs) with `LINEAR_SPEC_EXPERIMENTAL_SM90=1` | `torch` | `persistent` | `torch` | LinearSpec 4B only |
| H100 without opt-in, or other NVIDIA GPUs with native BF16 | `torch` | `torch` | `torch` | Not supported |
| CPU or GPU without native BF16 | Not supported | Not supported | Not supported | Not supported |

On H100, explicitly requesting `persistent` for 2B or 9B stops the launch before SGLang loads the weights. Batched drafting never falls back to `torch`. The [fused batched DFlash and DSpark baselines](docs/batched_baselines.md) require full SM80. Only LinearSpec 4B was tested on H100, with text and image prompts. Other H100 variants, 2B/9B on H100 and consumer GPUs have not been validated. For CPU text generation use the [reference decoder](docs/reference.md).

**GPU output parity:** Greedy verification does not guarantee identical token sequences across GPU execution paths. In a Qwen3.5-4B check, one open-ended image description differed from plain autoregressive decoding. Stock DFlash and LinearSpec produced the same sequence on that example. These checks used synthetic images, not the paper's long-document benchmark.

## Repository guide

- **Set up:** Use [separate environments](docs/setup.md) for training and serving (`.[serve]`); their Transformers versions differ. Optional training extras are `.[vision]` for images and `.[regenerate]` for vLLM response generation.
- **Serving dependency:** SGLang 0.5.21 pins `cuda-tile==1.6.0rc5`. We ran LinearSpec 4B text and image checks on SM80 and SM90 with stable `1.6.0`, but that combination fails `pip check`. See [wheel availability and installation checks](docs/setup.md#serving) before installing.
- **Train:** [Split and capture data](docs/data.md), [fit the projection](docs/lift.md) on training documents only, then [train a draft](docs/training.md). DFlash and DSpark use different capture layers and skip the fit.
- **Run:** Check your environment with `python -m linear_spec.doctor`. Use the matching target and trained draft for [reference generation](docs/reference.md) or [fused serving](docs/inference.md). Neither requires a trained DFlash baseline.
- **Check correctness:** Add `--check-greedy` to the reference decoder, or [compare saved token sequences](docs/inference.md#check-greedy-parity) from two servers. Run `bash scripts/check_cpu.sh core` for the [offline CPU suite](docs/setup.md#cpu-tests-and-ci).
- **Measure:** [Prepare short text, long text, exact-length retrieval or page images](docs/workloads.md). [Benchmark paired servers](docs/paired_runs.md#run-two-servers-side-by-side) and report decode speed, end-to-end time, acceptance length and token agreement together.
- **Read the code:** [Draft model](src/linear_spec/speculators_ext/model.py) · [Offline evaluator](src/linear_spec/eval/evaluate.py) · [SGLang worker](src/linear_spec/runtime/sglang_gdn.py)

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

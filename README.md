# LinearSpec

**Drafting from the Target's Memory for Long-Context Speculative Decoding in Hybrid Vision-Language Models**

Haiyu Wang · Sai Qian Zhang · Steven Li

[Paper](https://arxiv.org/abs/2612.02985) · [Quick start](#quick-start) · [Method](#how-it-works) · [Results](#results-from-the-paper) · [Train](#training-roadmap) · [Serve](#serving-and-evaluation) · [Citation](#citation)

LinearSpec proposes **up to 15 tokens per round without a separate draft KV cache**. Only the target model prefills the prompt. The drafter reuses its recurrent states and attention cache instead of processing the same text and images again.

On [160 documents presented as page images at 128K tokens](https://arxiv.org/pdf/2612.02985#page=21), Qwen3.5-4B decoded **17.1% faster with LinearSpec than with DFlash** and **8.6% faster than with DSpark**. These gains exclude prefill. [Compare short and long inputs](#results-from-the-paper).

![The target shares its memory with four inherited layers. In a toy example the last two tokens A B match an earlier A B followed by C D F. The target accepts C D, replaces F with E and commits three tokens.](docs/assets/one-round.svg)

[Run this example](#quick-start) · [See the full architecture](docs/method.md#follow-figure-2-in-the-implementation) · [Reproduce the experiments on your data](docs/reproduction.md)

> **Code and scripts only.** Because of the training data terms, this release excludes trained drafts. Target weights, fitted projections and datasets are not included. Both CPU examples below work without a model download.

## Quick start

### Trace one round on CPU

From the repository root on Linux with Python 3.12, install the core package. No GPU, training framework or model weights are needed.

```bash
python3.12 -m venv .venv-core
source .venv-core/bin/activate
python -m pip install -e .
python examples/one_round.py
```

The [example](examples/one_round.py) runs the real pointer lookup and acceptance rule with fixed target predictions. The last two tokens `A B` appeared earlier, followed by `C`. Each new suggestion provides the next pair to look up. The target accepts `C D` but supplies `E` instead of `F`.

**Expected:** `Output: C D E | AL: 3`. Try `python examples/one_round.py --accept-all` to see why three matching proposals can yield **four** tokens. [Step-by-step explanation](docs/method.md#worked-example-where-acceptance-stops).

### Train a tiny draft on CPU

In a fresh shell, use the training environment. This runs actual capture, projection fitting, training and held-out evaluation on a tiny random target. Choose a **new** directory outside the checkout.

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[train,test]' 'speculators==0.9.0'
python -m pip check
python -m linear_spec.doctor train
python examples/quickstart.py --work-dir ../linearspec-demo
```

Expect **4 training steps, 0 skipped documents and 104 held-out anchors**. [Inspect the outputs](docs/quickstart.md#files-in-the-run-directory) or [use a local Qwen3.5 model](#train-on-your-own-data). The tiny verifier has no tokenizer and is not a speed or quality benchmark.

## How it works

The **anchor** is the token the target chose but has not yet processed. LinearSpec separates the work that can run in parallel from the decisions that depend on earlier proposals.

1. **Run four inherited layers once.** A [rank-256 projection](docs/lift.md) estimates the inputs for the anchor and 15 future positions. Three Gated DeltaNet (GDN) layers advance scratch copies of the target's states. The attention layer reads the target's KV cache, including [values following similar positions](src/linear_spec/models/target_top.py).
2. **Choose tokens in order.** A [sequential GDN head](src/linear_spec/speculators_ext/markov.py) conditions each proposal on the previous token. Unlike the attention lookup, the [context pointer](src/linear_spec/models/pointer.py) matches an exact pair of token IDs. A learned gate decides how much to trust the suggested continuation.
3. **Verify the block once.** The [target](src/linear_spec/runtime/sglang_gdn.py) accepts the longest matching prefix and supplies the next token unless generation has ended. Only the target updates committed memory.

[Five steps mapped to source](docs/method.md#follow-figure-2-in-the-implementation) · [Paper Figure 2](https://arxiv.org/pdf/2612.02985#page=3)

## Results from the paper

On short text, LinearSpec roughly matched retrained DFlash (+0.6%) and trailed our DSpark reimplementation (−7.8%). At 128K it decoded faster than both on page images and long text.

![Qwen3.5-4B relative decode speed against DFlash and DSpark respectively: short text +0.6% and −7.8%; 128K page images +17.1% and +8.6%; 128K text including synthetic retrieval +28.7% and +27.1%. Horizontal lines show 95% confidence intervals.](docs/assets/decode-speed.svg)

[Table 11](https://arxiv.org/pdf/2612.02985#page=21) · Greedy decoding, batch size 1, SGLang 0.5.21, one A100 80 GB per server. The short-text interval against DFlash crosses zero, so that comparison does not establish a speedup.

- **Task mix:** Excluding synthetic retrieval reduces the 128K text gain over DFlash from +28.7% to +15.7%. [Compare 2B, 4B and 9B](docs/reproduction.md#long-text-by-target-size).
- **End-to-end time:** Across 216 long multimodal requests (160 documents and 56 subtitled videos), 4B decoded 15.4% faster than DFlash but [total request time fell by only 2.0%](https://arxiv.org/pdf/2612.02985#page=29).
- **Concurrency:** In a separate [32-request experiment at 32K](https://arxiv.org/pdf/2612.02985#page=32), LinearSpec decoded **29 at once**, versus **17 for DFlash** and **16 for DSpark**.

[Document results and acceptance curves](docs/reproduction.md#reading-the-figures-and-tables) · [Paper Figure 1](https://arxiv.org/pdf/2612.02985#page=1) · [Capacity vs. concurrency](docs/reproduction.md#cache-capacity-and-concurrent-requests)

## Training roadmap

### Train on your own data

In the training environment, set `MODEL` to your local Qwen3.5-2B target and tokenizer, `INPUT` and `EVAL` to small, disjoint [tokenized JSONL splits](docs/single_gpu.md#run-with-your-own-data), and `RUN` to a new directory. Use `linearspec-4b` or `linearspec-9b` with the corresponding target.

```bash
python examples/train_local.py --model "$MODEL" --arm linearspec-2b \
  --train "$INPUT" --eval "$EVAL" --work-dir "$RUN" --device cuda
```

This checks up to two training updates. Capture still reads every input row. The script writes the draft to `$RUN/short` and measurements to `$RUN/report.json`. [Check the input requirements](docs/single_gpu.md#input-checks) before a larger run.

### Check your saved draft

Reuse `MODEL` and `RUN` from the single-GPU check. This compares the verified output with a separate target-only run. No SGLang server or token ranking is needed.

```bash
python -m linear_spec.runtime.reference --target "$MODEL" --draft "$RUN/short" \
  --prompt 'The first five prime numbers are' --max-new 8 --device cpu --check-greedy
```

Look for `"greedy_match": true`. This checks final token IDs, **not** how many proposals were accepted. A draft can pass with zero accepted tokens. CPU mode needs enough memory for both models in FP32. [Read the counters or diagnose a mismatch](docs/reference.md#read-the-result).

### Follow the paper schedule

The two-update check is not the paper schedule. For full training, start with the [raw-prompt walkthrough](docs/training_walkthrough.md) and [paper recipe](docs/paper_training_recipe.md).

| Phase | Training inputs | Use the final checkpoint for |
| --- | --- | --- |
| Short text · 6 epochs | [Prepare splits](docs/data.md), capture five layer inputs and fit the projection on training data only. | Starting the long phase |
| Long text · 1 epoch | [Continue from short](docs/training.md#continue-training) with long examples and short-text replay. Do not refit the projection. | Both short and long text evaluation |
| Images + text · 3 epochs | Continue from long with [single-image captures](docs/multimodal.md) and text replay. | Image and long multimodal evaluation |

LinearSpec captures five layer inputs but copies only the last four. The extra attention layer supplies KV features to the projection. Layer indices start at zero.

| Target | Capture IDs | Inherited layers | CUDA loss with `--backend paper` |
| --- | --- | --- | --- |
| 2B | `19 20 21 22 23` | 20–23 | V3 Triton |
| 4B | `27 28 29 30 31` | 28–31 | V2 chunked |
| 9B | `27 28 29 30 31` | 28–31 | V3 Triton |

[Training backends](docs/training.md#choose-a-training-backend) · [All nine recipes](configs/e3/arms.json) · [Packing](docs/packing.md) · [Single-node DDP](docs/distributed.md)

## Serving and evaluation

Use a [separate SGLang environment](docs/setup.md#serving) for speed measurements. SGLang 0.5.21 requires `cuda-tile==1.6.0rc5`. Our 4B checks ran on SM80 and SM90 with stable `1.6.0`, but it **does not satisfy the pin**. Check wheel availability before installing and run the [GPU checks](docs/gpu_checks.md).

Set `MODEL`, `DRAFT` and `TOKEN_RANK` to the [matching target, trained draft and ranking file](docs/inference.md#1-prepare-serving-inputs). Build the ranking from training captures only.

```bash
python -m linear_spec.runtime.serve --method linearspec --target "$MODEL" \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK" --dry-run
```

`--dry-run` checks files and flags, not GPU support. Remove it to [start the server](docs/inference.md#2-run-a-server-and-generate). SGLang can reserve memory for an unused initialization stub even though LinearSpec builds no draft KV history. The [optional memory policy](docs/memory_policy.md) skips that pool.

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

The [paper-to-code guide](docs/reproduction.md) maps the experiments to commands and explains differences in data preparation, DSpark candidates and state-swap settings. The original splits, distributed capture system and exact timings are not included.

- **Compare methods:** [Prepare workloads](docs/benchmark_data.md) and [measure paired runs](docs/paired_runs.md). [DSpark V3](docs/dspark_training.md) is opt-in.
- **Test a design choice:** [Change a memory read or train a separate control](docs/ablations.md).
- **Measure throughput:** [Run a concurrency sweep](docs/sweep.md) with [batched text](docs/batched_gdn.md) or [images](docs/batched_mm.md).
- **Check correctness:** [Compare token IDs and stop reasons](docs/inference.md#check-greedy-parity) before timing, and [score task answers](docs/scoring.md) separately. Floating-point differences can change greedy outputs across GPU paths.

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

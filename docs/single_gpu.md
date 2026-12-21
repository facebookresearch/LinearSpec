# Train and evaluate on one GPU

Use [train_local.py](../examples/train_local.py) to check a local Qwen3.5
checkpoint and two small text splits before a longer run. One command captures
training labels, fits the rank-256 entry projection, trains a draft, captures
the held-out split, then reloads the saved draft for offline evaluation. It
uses the [training environment](setup.md#training-and-capture), not SGLang.
It does not download weights, generate a dataset or start a server.

For raw prompts, a long-text continuation or a mixed image/text phase, use the [full training walkthrough](training_walkthrough.md) instead. Its `train-short.jsonl` and `eval.jsonl` can also serve as `INPUT` and `EVAL` below. Use a **different** output directory: this example creates its own captures and fit.

## Run with your own data

From the repository root, set `MODEL` to a local dense Qwen3.5 directory with
`config.json`, safetensors and its tokenizer. Set `INPUT` and `EVAL` to separate
[filtered tokenized JSONL files](data.md#filter-complete-responses), not prompts
or capture directories. `RUN` must be a **new path**, not the directory that
contains your inputs. Keep all three outside the checkout.

```bash
export MODEL=/path/to/local/Qwen3.5-2B
export INPUT=/path/to/data/train.jsonl
export EVAL=/path/to/data/held-out.jsonl
export RUN=/path/to/new-run

CUDA_VISIBLE_DEVICES=0 python examples/train_local.py \
  --model "$MODEL" --arm linearspec-2b --train "$INPUT" --eval "$EVAL" \
  --work-dir "$RUN" --device cuda --seed 0 --max-steps 2 \
  --max-anchors 8 --ce-rows 64 --eval-anchors 8
```

Select a GPU with native BF16 support and enough memory for each stage. If a
scheduler already selects your device, omit `CUDA_VISIBLE_DEVICES=0`. Use
`linearspec-4b` or `linearspec-9b` with the corresponding target. The script
chooses the five required [layer inputs](training.md#choose-a-recipe-and-capture-the-right-layers).
Both 32-layer targets use the same capture IDs. Before capture, the example
checks `hidden_size` against `--arm`: 2,560 for 4B and 4,096 for 9B.

For text, the example reads the local tokenizer even when the target is a
vision-language model. Use a complete tokenizer export with `tokenizer.json`;
`tokenizer_config.json` alone has no vocabulary. Image and video processor
files are not needed. The resolved mask ID is recorded in
`report.json` as `options.mask_token_id`.
If you supply `--mask-token-id` and omit `--prompt`, the tokenizer is optional.
See [mask selection](training.md#mask-selection) for the fallback order.

The example explicitly sets `--ce-rows 64` to limit memory. Omit that flag to
use the selected backend's default. The script runs at most one epoch, one
document per update. **`--max-steps` only caps training**: capture
still reads every row, and evaluation visits every eligible held-out anchor.
Start with small files. The seed controls projection sampling, training order
and anchor selection. Keep the target, inputs, software versions and seed fixed
for comparisons. GPU results need not be bitwise identical.

To also try [greedy reference decoding](reference.md), append
`--prompt 'The first five prime numbers are' --max-new 8`. The prompt is raw
text without a chat template. This optional stage prints a completion and
verification counts; it needs the tokenizer and enough memory to load both
models at once. It is not a speed benchmark.

## Input checks

Each UTF-8 line is one document. This synthetic row illustrates the minimum
completion length, not enough data for a fit:

```jsonl
{"id":"sample-a","input_ids":[4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22],"loss_mask":[0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1]}
```

- Use the target's token IDs for the rendered prompt and one complete response,
  at most 8,192 tokens total. The aligned mask starts with at least one zero
  and ends with at least 17 ones. Do not shift it. If present, `finish_reason`
  must be `stop`. Capture computes labels from the verifier, not the sampled IDs.
- Use at least **257 training anchors** for the fit. With `n` completion tokens,
  each document contributes up to `min(192, n - 15)` fit anchors. Four varied
  documents with 8 prompt and 120 completion tokens each give 420 fit anchors.
  Use at least one separate evaluation document. A 120-token completion gives
  104 evaluation anchors because the last 16 positions are excluded.
- Split by source document **before** preparing the files. The script rejects
  the same file, matching token sequences, repeated prompt tokens and shared
  `id` or `primary_id` values across splits. It cannot detect paraphrases or
  related excerpts. Keep inputs unchanged during the run. Only training
  captures go into the fit and optimizer.

## Inspect the run

| Output under `RUN` | What to check |
| --- | --- |
| `captures/`, `eval-captures/` | Separate training and held-out tensors, one file per row |
| `lift.pt` | Fitted initialization, not needed to reload the trained draft |
| `short/` | Draft `config.json` and `model.safetensors`; keep the matching target |
| `anchors.jsonl` | One record per eligible held-out anchor |
| `report.json` | Options, split counts, per-stage measurements and offline metrics |

The trainer prints each loss and the actual update count. In `report.json`,
`stages.<name>.elapsed_seconds` includes process startup, model loading, I/O
and any compilation. Stages run in fresh processes, so the capture model is
released before fitting. `peak_cuda_allocated_bytes` is the stage's PyTorch
peak tensor allocation, **not** total GPU use or reserved memory. It is `null`
on CPU. Compare stage peaks rather than adding them.

`anchors.tau` averages one bonus token plus the leading matches over all
held-out anchors. `greedy.al` follows the chain that advances by that many
tokens each step. Both are teacher-forced diagnostics, not served throughput.
Use greedy target completions for a greedy acceptance estimate. Two updates
check the pipeline, not final draft quality.

## Check the saved draft against plain decoding

If you used a local target with its tokenizer, you can reload the saved draft in the **training** environment without rerunning capture or starting a server. Keep `MODEL` and `RUN` from the command above:

```bash
python -m linear_spec.runtime.reference --target "$MODEL" --draft "$RUN/short" \
  --prompt 'The first five prime numbers are' --max-new 8 --device cpu --check-greedy
```

This uses FP32 on CPU and requires space for both models. Use `--device auto` for native BF16 CUDA when available. The command runs the two decoding paths and compares their output IDs. `greedy_match` checks the **verified output**, not the fraction of proposals the target accepted. Even a draft with zero accepted proposals can pass this check. On a mismatch the command reports `first_mismatch` and exits with status 1. See [the result fields](reference.md#read-the-result).

The random verifier in [the tiny CPU training example](quickstart.md) has no tokenizer. Use its offline `anchors.jsonl` instead of passing it a text prompt.

## Training backend and measurements

The default [backend selection](training.md#choose-a-training-backend) uses the paper training path on supported CUDA LinearSpec layouts with whole-block chunks. For an explicit comparison, run the same splits and seed with `--backend paper` and `--backend reference` in separate new directories. Use the same `--ce-rows` on both sides. Check `stages.train.backend`, `stages.train.paper_version` and `stages.train.ce_rows` in the report. The optional final text generation always uses the reference decoder.

## A measured 2B smoke run

As a sizing example, we ran the reference path (`--backend reference`)
on one 80 GB SM80 GPU with a
local Qwen3.5-2B target, four synthetic training documents and one separate
evaluation document. Each had 8 prompt tokens and 120 completion tokens.
The run used two updates, 8 anchors per batch, 64 CE rows and no optional
reference generation. No documents were skipped. Evaluation covered all 104
eligible anchors in the held-out document.

| Stage | Elapsed (seconds) | Peak allocated tensors (GiB) |
| --- | ---: | ---: |
| Training capture | 77.7 | 4.39 |
| Rank-256 projection fit | 28.7 | 18.95 |
| Two training updates | 166.2 | 10.70 |
| Held-out capture | 26.1 | 4.19 |
| Reload and evaluation | 77.1 | 6.99 |

The stages took about 6 minutes 16 seconds in total. This includes process
startup, model loading and any compilation. The largest allocation came from
fitting, not the training steps. These are **not** minimum VRAM requirements,
steady-state throughput or a training budget for the paper. Larger targets,
longer sequences, kernel caches and storage can substantially change the result.

## CPU check and troubleshooting

To exercise the same driver without a GPU, reuse the [tiny quickstart](quickstart.md)
inputs. If you already ran it, skip the first command. Both output paths must
be fresh when first used.

```bash
python examples/quickstart.py --work-dir ../linearspec-demo
python examples/train_local.py --device cpu --arm linearspec-2b \
  --model ../linearspec-demo/verifier --mask-token-id 511 \
  --train ../linearspec-demo/train.jsonl --eval ../linearspec-demo/eval.jsonl \
  --work-dir ../linearspec-cpu-run
```

Expect two updates and 104 held-out anchors. The tiny verifier has no tokenizer;
omit `--prompt`. Use `--mask-token-id` only with a known, in-vocabulary mask ID.

- **Missing packages or CUDA support:** run `python -m linear_spec.doctor train`
  in the training environment. Check the visible device and BF16 support.
- **Insufficient rank or variance:** add more varied training completions, not
  held-out rows. A single long row contributes at most 192 fit anchors.
- **Out of memory:** use shorter documents for capture, reduce `--max-anchors`
  or `--ce-rows` for training, and reduce `--eval-anchors` for evaluation.
  These flags do not shrink the [projection solve](lift.md); its memory depends
  on target width. Use a smaller target or more GPU memory for that stage.
- **Failed run:** check the last stage name and error. Completed outputs remain
  for inspection. Use a fresh `RUN` to retry; the driver never resumes or
  overwrites a run. For individual steps, see [training](training.md).

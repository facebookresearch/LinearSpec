# From local prompts to a trained LinearSpec draft

This walkthrough connects the existing commands in one Bash session. It uses **Qwen3.5-2B** on a native BF16 CUDA GPU and local files. For a first check with no model or data, use the [CPU example](quickstart.md). For a two-update run with tokenized data, use [train_local.py](single_gpu.md) instead. Do not run all three guides into the same directory.

The commands below follow the paper's phase order and peak learning rates. They use **one document per update**, offline captures and smaller anchor budgets. For several documents per update, keep the same captures and switch to [packed training](packing.md). See the [paper recipe](paper_training_recipe.md) for the original sampling, packing and precision settings. Matching the epoch counts is not enough to recover the paper's checkpoints or results.

## 1. Set up the target and file paths

Run from the repository root in the [training environment](setup.md#training-and-capture). Use a local copy of the same dense Qwen3.5 model and tokenizer throughout. Edit the three absolute paths below. The output directory must not exist. Put it outside the source and model trees. Run each block once in order and stop on any error. Every capture, fit and training command expects a fresh output path.

```bash
export MODEL=/path/to/local/Qwen3.5-2B
export DATA=/path/to/your/data
export RUN=/path/to/new-run
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
ARM=linearspec-2b
IDS=(19 20 21 22 23)
mkdir -- "$RUN"
python -m linear_spec.doctor train
```

For 4B or 9B, change `MODEL`, set `ARM=linearspec-4b` or `ARM=linearspec-9b` and use `IDS=(27 28 29 30 31)`. Start a new run for each target. For DFlash or DSpark, use the [baseline recipes](training.md#choose-a-recipe-and-capture-the-right-layers) instead; do not reuse LinearSpec captures or fit.

| What you have | Where to start after setup |
| --- | --- |
| Local prompt JSONL | Step 2. Install the `regenerate` extra for step 3. |
| Complete target-generated token IDs and masks | Place `train-raw.jsonl` and `eval-raw.jsonl` under `RUN`; skip to step 4. No vLLM needed. |
| Filtered rows | Place `train-short.jsonl`, `eval.jsonl` and, optionally, `train-long.jsonl` under `RUN`; start at step 5. |
| A trained short draft | Set `DRAFT=/absolute/path/to/short` and supply `train-long.jsonl` under `RUN` for step 7. To evaluate only, set `DRAFT` to the draft you want to test and go to step 9. |

**Entering partway through?** `RUN` holds new outputs, not your original checkpoint. Supply these inputs only for the steps you run:

- Step 8 needs the long draft at `DRAFT`, `image-train.jsonl` under `DATA` and the matching short training captures at `$RUN/captures`. You can link an existing directory with `ln -s /absolute/path/to/training-captures "$RUN/captures"` if that path does not exist yet.
- Step 9 needs `eval.jsonl` under `RUN`, or an existing `eval-captures/` directory if you skip its capture command.
- Step 10 needs training `captures/` for ranking (or a precomputed `TOKEN_RANK` if you skip both the `export` and ranking command in step 10), and held-out `eval-prompts.jsonl` for rendering or an already rendered `eval-requests.jsonl`. Never infer benchmark requests from training responses.

## 2. Split by source and select prompts

Prepare two [raw prompt files](data.md#select-first-user-turns) under `DATA`: `train-source.jsonl` and `eval-source.jsonl`. Split by source document or conversation first, including related excerpts and images. Treat the evaluation file as held out. Use an additional, separate validation split if tuning hyperparameters. Select evaluation prompts **first**, then exclude those IDs from training:

```bash
python -m linear_spec.data.prompts --input "$DATA/eval-source.jsonl" \
  --output "$RUN/eval-prompts.jsonl" --tokenizer "$MODEL" --max-tokens 4096
python -m linear_spec.data.prompts --input "$DATA/train-source.jsonl" \
  --exclude "$RUN/eval-prompts.jsonl" --output "$RUN/train-prompts.jsonl" \
  --tokenizer "$MODEL" --max-tokens 38000
```

`--exclude` compares normalized first-user-turn IDs, not near duplicates. The higher training limit allows long prompts when available; it does not create them. Both files must contain prompts after selection. Do not put evaluation rows into the fit, optimizer, replay pool or serving token ranking.

## 3. Generate target responses

Install `python -m pip install -e '.[regenerate]'` as described in [setup](setup.md#training-and-capture). Use a tokenizer with a Qwen chat template. Run each command separately so the first engine releases the GPU. The first command is a one-pass approximation, not the paper's thinking replacement procedure. For offline greedy evaluation, generate the held-out continuations greedily.

```bash
python -m linear_spec.data.regenerate --model "$MODEL" \
  --input "$RUN/train-prompts.jsonl" --output "$RUN/train-raw.jsonl" \
  --batch-size 8 --thinking-fraction 0.25 --seed 0
python -m linear_spec.data.regenerate --model "$MODEL" \
  --input "$RUN/eval-prompts.jsonl" --output "$RUN/eval-raw.jsonl" \
  --batch-size 8 --greedy --seed 0
```

For other generators use the [tokenized schema](data.md#filter-complete-responses). Prompt and response IDs belong in one sequence, with an unshifted mask of zeros followed by ones. The target computes greedy labels during capture; do not substitute the sampled tokens for these labels.

## 4. Filter and split training lengths

```bash
python -m linear_spec.data.regen_filter --input "$RUN/train-raw.jsonl" \
  --output "$RUN/train-short.jsonl" --split-at 8192 \
  --long-output "$RUN/train-long.jsonl" --max-total-tokens 40000 \
  --replay-fraction 0.1 --min-generated-tokens 17
python -m linear_spec.data.regen_filter --input "$RUN/eval-raw.jsonl" \
  --output "$RUN/eval.jsonl" --max-total-tokens 8192 --min-generated-tokens 17
```

**Following the README Quick Start?** Check that `train-short.jsonl` and `eval.jsonl` are nonempty. Keep `MODEL` and run `export DATA="$RUN"` so `DATA` points to the filtered files. Return to [Quick Start step 3](../README.md#3-train-a-draft), where you will set `RUN` to a new training directory.

For the full training recipe, keep the original paths. Check the printed counts. `train-short.jsonl` includes 8,192-token rows. `train-long.jsonl` contains longer rows and a deterministic sample of short training rows. **If `long` is zero or absent, run steps 5–6 and jump to step 9** for a short-only check. Steps 7–8 require actual long data or an existing long draft for step 8. `replay` alone is not long-context training. If the short or evaluation split is empty, add valid examples before continuing. The filter drops over-limit or truncated rows; it does not shorten them.

## 5. Capture and fit on short training data

```bash
python -m linear_spec.data.capture --model "$MODEL" \
  --input "$RUN/train-short.jsonl" --output "$RUN/captures" \
  --ids "${IDS[@]}" --seq-length 8192 --device cuda
python scripts/fit_lift.py --model "$MODEL" --captures "$RUN/captures" \
  --output "$RUN/lift.pt" --rank 256 --anchors 192 --seed 1 --device cuda
```

Each capture contains one document. The [projection fit](lift.md) needs at least 257 usable training anchors with enough independent variation. A response of `n` tokens contributes at most `min(192, n - 15)` fit anchors. A document with only 17 response tokens can be trained on, but cannot supply a rank-256 fit by itself.

## 6. Train the short draft

```bash
python scripts/train/train.py --model "$MODEL" --arm "$ARM" \
  --captures "$RUN/captures" --lift-init "$RUN/lift.pt" \
  --device cuda --backend paper --epochs 6 --lr 8.5e-4 \
  --max-anchors 64 --ce-rows 256 --seed 0 --output "$RUN/short"
DRAFT="$RUN/short"
```

Check the startup log for `paper` and the expected version (`v2` for 4B; `v3` for 2B and 9B). Expect `config.json` and `model.safetensors` in `short/`. For a smoke test add `--max-steps 2` and change **both** `--output` and `DRAFT` to `"$RUN/short-smoke"`. The cap also shortens the LR schedule. Use the uncapped checkpoint for full training. For multiple GPUs see [single-node DDP](distributed.md). Reduce `--max-anchors` and use smaller multiples of 16 for `--ce-rows` if needed. Those controls do not reduce capture or fit memory.

## 7. Continue on long text

Only run this step if you have genuine long training examples. Capture **again** with a larger limit: the default is 8,192, which rejects longer rows. The 40,000-token filter is a per-document limit. The larger capture ceiling below corresponds to the paper's packed length, not a request to pad each input.

```bash
python -m linear_spec.data.capture --model "$MODEL" \
  --input "$RUN/train-long.jsonl" --output "$RUN/long-captures" \
  --ids "${IDS[@]}" --seq-length 40960 --device cuda
python scripts/train/train.py --model "$MODEL" --init-draft "$DRAFT" \
  --captures "$RUN/long-captures" --device cuda --backend paper \
  --epochs 1 --lr 2.8e-4 --max-anchors 64 --ce-rows 256 --seed 0 \
  --output "$RUN/long"
DRAFT="$RUN/long"
```

`--init-draft` replaces `--arm` and `--lift-init`. It restores the learned projection and mask ID and starts a fresh optimizer. Keep `DRAFT` pointing at the text draft for steps 9–10, even if you run the image phase.

## 8. Continue on images and text

This optional phase requires a long draft. Set `DRAFT` to its path if you did not just finish step 7. If you only trained on short text, skip to step 9. Install the [vision extra](setup.md#images-and-synthetic-inputs). Use the same target with its image processor. Prepare `image-train.jsonl` with local image paths, prompts and complete **supplied** responses as in [image capture](multimodal.md#experimental-capture-an-image-conditioned-response). Keep evaluation images separate. The example uses the same layer list as text capture.

```bash
python -m linear_spec.data.multimodal --model "$MODEL" \
  --input "$DATA/image-train.jsonl" --output "$RUN/image-captures" \
  --ids "${IDS[@]}" --seq-length 8192 --min-response-tokens 17 --device cuda
```

The trainer reads a **single flat directory**. The snippet below links all image training captures and a fixed, seeded sample of short training captures. It targets roughly 40:60 by total expanded sequence tokens, not file count. Links have unique prefixes because both input directories contain names such as `hs_0.safetensors`. The source files must remain in place. Use a fresh `mm-captures/` for each mix.

```bash
python - <<'PY'
import os, random
from pathlib import Path
from safetensors import safe_open

root = Path(os.environ['RUN'])
images = sorted((root / 'image-captures').glob('*.safetensors'))
texts = sorted((root / 'captures').glob('*.safetensors'))
if not images or not texts:
    raise SystemExit('Need both image and short text training captures')

def length(path):
    with safe_open(str(path), framework='pt', device='cpu') as f:
        return f.get_slice('token_ids').get_shape()[0]

image_tokens = sum(map(length, images))
random.Random(0).shuffle(texts)
replay, text_tokens = [], 0
for path in texts:
    replay.append(path)
    text_tokens += length(path)
    if text_tokens >= 1.5 * image_tokens:
        break
if text_tokens < 1.5 * image_tokens:
    raise SystemExit('Not enough short training text for the requested mix')
output = root / 'mm-captures'
output.mkdir()
for kind, paths in [('image', images), ('text', replay)]:
    for path in paths:
        (output / f'{kind}-{path.name}').symlink_to(path.resolve(strict=True))
print('Image / text tokens:', image_tokens, text_tokens)
PY
python scripts/train/train.py --model "$MODEL" --init-draft "$DRAFT" \
  --captures "$RUN/mm-captures" --device cuda --backend paper \
  --epochs 3 --lr 2.8e-4 --max-anchors 64 --ce-rows 256 --seed 0 \
  --output "$RUN/mm"
```

Check the printed totals; one large text document can overshoot the ratio on a small split. The trainer weights documents, not tokens, equally per update. The token ratio describes data composition, not a loss weight. No new fit is needed. Leave `DRAFT` pointing to the long-text draft; `mm/` is evaluated separately.

## 9. Evaluate on held-out responses

```bash
python -m linear_spec.data.capture --model "$MODEL" \
  --input "$RUN/eval.jsonl" --output "$RUN/eval-captures" \
  --ids "${IDS[@]}" --seq-length 8192 --device cuda
python -m linear_spec.eval.evaluate --checkpoint "$DRAFT" --verifier "$MODEL" \
  --data "$RUN/eval-captures" --anchors 64 --device cuda \
  --out "$RUN/text-anchors.jsonl"
```

Use `long/` for both short and long text after step 7, or `short/` for a short-only diagnostic. For long evaluation, prepare a disjoint long split without replay, use the longer capture limit and **new** paths. If you ran step 8, supply a separate `image-eval.jsonl` with held-out images and responses, then evaluate `mm/` without changing `DRAFT`:

```bash
python -m linear_spec.data.multimodal --model "$MODEL" \
  --input "$DATA/image-eval.jsonl" --output "$RUN/image-eval-captures" \
  --ids "${IDS[@]}" --seq-length 8192 --min-response-tokens 17 --device cuda
python -m linear_spec.eval.evaluate --checkpoint "$RUN/mm" --verifier "$MODEL" \
  --data "$RUN/image-eval-captures" --anchors 64 --device cuda \
  --out "$RUN/image-anchors.jsonl"
```

Check the number of evaluated anchors against the sum of `n - 16` for the eligible documents, where `n` is the number of response tokens. [Offline acceptance](inference.md#4-offline-al-on-held-out-captures) is not a speed measurement.

## 10. Benchmark held-out requests

**Trained your draft with `train_local.py`?** Follow the [Quick Start benchmark](sweep.md#benchmark-the-quick-start-draft) instead. It times each distinct prompt token sequence once per run, using the filtered evaluation split. The commands below use the original held-out prompts from step 2, including those whose responses were filtered out in step 4. These workloads can differ in size.

For chat, render `$RUN/eval-prompts.jsonl` once in the **training environment**. If you already have `$RUN/eval-requests.jsonl`, skip this block. If your conversations are in another file, replace only `"$RUN/eval-prompts.jsonl"` in the command below. Leave `RUN` unchanged.

```bash
python - "$MODEL" "$RUN/eval-prompts.jsonl" "$RUN/eval-requests.jsonl" <<'PY'
import sys
from pathlib import Path
from transformers import AutoTokenizer
from linear_spec.data._io import json_output, json_rows, write_row

model, source, requests = map(Path, sys.argv[1:])
tok = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
with json_output(requests) as out:
    for row in json_rows([source]):
        text = tok.apply_chat_template(row['conversations'], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        write_row(out, {'id': row['id'], 'text': text})
PY
```

Alternatively, use a [workload builder](workloads.md) with `--output "$RUN/eval-requests.jsonl"`. For retrieval, use `--lengths 8K 32K` with the default 40,960-token context. The builder also generates 128K inputs by default. To include them, [increase the context limit and adjust the memory pools](inference.md#3-measure-served-acceptance-and-speed) for both LinearSpec and plain decoding. Give the benchmark client only held-out prompts, without responses or loss masks.

Switch to the [serving environment](setup.md#serving). Keep `MODEL` and `RUN` set, and set `DRAFT` to the absolute path of the trained text draft. Build the ranking from **training** captures and check the launch configuration. Already have a ranking for this target? Set `TOKEN_RANK` to its absolute path and run only the `runtime.serve` command below.

```bash
export TOKEN_RANK="$RUN/token-rank.safetensors"
python -m linear_spec.runtime.prepare rank --target "$MODEL" \
  --captures "$RUN/captures" --out "$TOKEN_RANK"
python -m linear_spec.runtime.serve --method linearspec --target "$MODEL" \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK" --port 30000 --dry-run
```

Remove `--dry-run` to serve. In a second terminal in the serving environment, set `RUN` to the same path and run:

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/eval-requests.jsonl" \
  --port 30000 --max-new 1024 --warmup 1 --save-generations \
  --out "$RUN/linearspec.jsonl"
```

For a control, stop the server and [start plain decoding](inference.md#optional-comparisons) on the same port. Repeat the client command with `--out "$RUN/plain.jsonl"`, keeping `--save-generations` on. Then [check parity](inference.md#check-greedy-parity):

```bash
python -m linear_spec.eval.parity --baseline "$RUN/plain.jsonl" \
  --candidate "$RUN/linearspec.jsonl"
```

Keep the target, requests and limits fixed. Use [paired runs](paired_runs.md) for repeated timing comparisons. This benchmark measures the held-out prompt list, which may be larger than the filtered response set used in step 9.

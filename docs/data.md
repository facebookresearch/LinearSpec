# Prepare local text data

Start with your own prompts and a local copy of the target model, or skip to
[filtering](#filter-complete-responses) if you already have target-generated
token IDs. These commands do not fetch data or models. Run them from the
repository root with `PYTHONPATH=src` or after installing the package. Use
fresh output paths. Keep all generated data outside the source tree.

For a single sequence of commands covering both training and evaluation, use the [end-to-end walkthrough](training_walkthrough.md). This page describes the individual data tools. See the [paper recipe](paper_training_recipe.md) for the original multi-turn, sampling and overlap policies.

## Shortcut for short-text training captures

The wrapper below selects prompts, runs vLLM, filters and captures. It does **not** fit or train a draft, create a held-out split or collect long-context examples. Give it **training inputs only**, after splitting and removing evaluation overlap. Install `python -m pip install -e '.[regenerate]'` in the [training environment](setup.md#training-and-capture). If you already have target-generated IDs, skip the wrapper.

Use a fresh third argument. The command shows the 4B/9B layer list; use `19 20 21 22 23` for 2B. Inside the wrapper directory, `prompts.jsonl`, `raw.jsonl` and `regen.jsonl` are **training-only** intermediates corresponding to `train-prompts.jsonl`, `train-raw.jsonl` and `train-short.jsonl` below. Use the final `captures/` directly for fitting and training. Do not run the manual commands into the same directory.

```bash
bash scripts/data/prepare.sh /path/to/local/qwen-model /path/to/input.jsonl \
  /path/to/new-work 27 28 29 30 31
```

## Select first user turns

Use disjoint source documents. Select evaluation prompts before training prompts to reserve them. The example limits both splits to **short** prompts. Use [step 2 of the walkthrough](training_walkthrough.md#2-split-by-source-and-select-prompts) instead to include long training prompts.

```bash
export PYTHONPATH=src
export MODEL=/path/to/local/qwen-model
export DATA=/path/to/your/data
export RUN=/path/to/new-run
mkdir -- "$RUN"
python -m linear_spec.data.prompts --input "$DATA/eval-source.jsonl" \
  --output "$RUN/eval-prompts.jsonl" --tokenizer "$MODEL" --max-tokens 4096
python -m linear_spec.data.prompts --input "$DATA/train-source.jsonl" \
  --exclude "$RUN/eval-prompts.jsonl" --output "$RUN/train-prompts.jsonl" \
  --tokenizer "$MODEL" --max-tokens 4096
```

Input is UTF-8 JSON Lines, one object per line. These are synthetic examples
of the accepted alternatives:

```jsonl
{"prompt":"Return the number after 18."}
{"messages":[{"role":"user","content":"Add 3 to 11."}]}
{"conversations":[{"from":"human","value":"Name the smaller number: 8 or 2."}]}
```

Only the first user/human turn is used. No system prompt or previous answer
is carried over. Selection strips outer whitespace but preserves formatting
inside the prompt. The `id` is the SHA-256 hex digest of the prompt with
whitespace runs collapsed to spaces. The first occurrence wins across files
listed after `--input`, in order. Use `--exclude` with a previously selected
prompt file to avoid overlap, or `--limit N` to stop at N unique prompts.
`--min-tokens` and `--max-tokens` count plain prompt tokens before the chat
template; omit them and `--tokenizer` for standard-library-only selection.
The selected file has `id` and `conversations` (one `role`/`content` pair).

## Regenerate responses (optional)

```bash
python -m linear_spec.data.regenerate --model "$MODEL" \
  --input "$RUN/train-prompts.jsonl" --output "$RUN/train-raw.jsonl" \
  --batch-size 32 --thinking-fraction 0 --seed 0
```

This runs vLLM locally, not an HTTP service. Use a local safetensors model
with its tokenizer and a chat template that supports `enable_thinking`.
Generation uses the engine's actual prompt and completion IDs without a
text round trip. The default non-thinking settings are temperature 0.7,
top-p 0.8 and up to 8192 generated tokens. `--thinking-fraction 0.25` uses a
stable prompt-ID split for approximately 25% thinking (temperature 1.0,
top-p 0.95, up to 16384 tokens). Both modes use top-k 20 and presence penalty
1.5. `--greedy` instead uses temperature zero without penalties. Set
`--max-tokens` to override the generation cap. Leave room for the rendered
prompt in the target context window. Match generation mode to deployment;
use the same selected and regenerated files for controlled comparisons. The CLI makes one attempt per prompt, unlike the paper's [retry and replacement policy](paper_training_recipe.md#text).

## Filter complete responses

`train-raw.jsonl` and `eval-raw.jsonl` can also come from your own local generator. Use this schema
(synthetic IDs, not tied to a tokenizer):

```jsonl
{"id":"demo","input_ids":[4,5,6,7,8],"loss_mask":[0,0,0,1,1],"metadata":{"finish_reason":"stop"}}
```

`input_ids` is the exact rendered prompt followed by one completion, with
any generated stop tokens retained. `loss_mask` is **not shifted**: zeros on
the prompt, ones on the generated suffix. Use nonnegative integer token IDs
and equal-length binary masks. A missing finish reason means you have
already checked completeness. Rows flagged as truncated or unsuccessful,
without generated tokens, or over the token budget are dropped, never
clipped. Invalid shapes and values are errors. The short example above
illustrates the schema only: the trainer needs a supervised anchor before
the final block. For a block size of 16, require at least **17 generated
tokens** to avoid capturing unusable documents. The filter's default minimum
is one token for general use.

```bash
python -m linear_spec.data.regen_filter --input "$RUN/train-raw.jsonl" \
  --output "$RUN/train-short.jsonl" --max-total-tokens 8192 --min-generated-tokens 17
```

For two training phases, replace that command with:

```bash
python -m linear_spec.data.regen_filter --input "$RUN/train-raw.jsonl" \
  --output "$RUN/train-short.jsonl" --split-at 8192 \
  --long-output "$RUN/train-long.jsonl" --max-total-tokens 40000 \
  --replay-fraction 0.1 --min-generated-tokens 17
```

If the short-only filter already wrote `train-short.jsonl`, use a **new** short output (for example, `short-check.jsonl`) in the two-phase command. With the wrapper, substitute `--input "$RUN/raw.jsonl"` and keep the original `regen.jsonl`. Re-filter the raw responses, never the short-only output.

The short file includes rows of exactly 8192 tokens. The long file includes
longer rows plus a deterministic fraction of short rows by `primary_id`,
`id`, or token sequence. Replay is training data, not a validation split.
The 40,000-token filter applies to the whole document, not just the generated answer. Check `long` separately from `replay`: a replay-only file has no genuine long rows. [Capture long inputs](training_walkthrough.md#7-continue-on-long-text) with `--seq-length 40960` into `long-captures/`, not `captures/`. For [offline evaluation](training_walkthrough.md#9-evaluate-on-held-out-responses), regenerate and filter the held-out prompts independently, without replay.

## Capture training tensors

```bash
python -m linear_spec.data.capture --model "$MODEL" \
  --input "$RUN/train-short.jsonl" --output "$RUN/captures" \
  --ids 27 28 29 30 31 --seq-length 8192 --device cuda
```

Use `--captures "$RUN/captures"` for the [LinearSpec projection fit](lift.md)
and for [training](training.md). Use the same target and token vocabulary as
for generation. Set `--ids` to the drafter's ordered list
of zero-based decoder layer indices. For the dense Qwen3.5 targets:

| Drafter | 2B | 4B / 9B |
| --- | --- | --- |
| LinearSpec | `19 20 21 22 23` | `27 28 29 30 31` |
| DFlash / DSpark | `2 5 8 11 13 16 19 22` | `2 6 10 14 18 22 26 30` |

Each `hs_<i>.safetensors` contains one unpadded document in input order.
Its `capture_ids` metadata is a JSON array encoded as a string. `T` is the
full sequence length, `L` the number of selected layers, and `H` the target
hidden width.

| Tensor | Shape | Type | Meaning |
| --- | --- | --- | --- |
| `token_ids` | `[T]` | int64 | Unchanged prompt and response IDs |
| `loss_mask` | `[T]` | int64 | 1 at each generated token, 0 elsewhere |
| `aux_hidden_states` | `[T,L,H]` | bfloat16 | Residual stream **entering** each selected decoder layer in `--ids` order |
| `target_ids` | `[T]` | int64 | Target argmax **after** each position, including the last |

For a three-token prompt the first generated token is at index 3. Its mask
is `loss_mask[3]`; the target prediction for that token is `target_ids[2]`.
The sampled token and greedy prediction can differ. Do not shift the mask
or replace target predictions with the sampled response.

Capture uses PyTorch, Transformers and safetensors. It runs one text document
at a time on one device; `--device cpu` uses float32 computation, while
`--device cuda` uses bfloat16. The target must fit on that device. The LM head
runs in chunks to bound temporary logits memory. Plan for roughly `2*T*L*H`
bytes per document for the auxiliary states alone. This path does not
capture images, train a model or require vLLM if you supply tokenized rows.

For CPU capture, run the module in a fresh Python process. Some Transformers
versions select GPU kernels at import time even for CPU models. The CPU CLI
makes `fla` and `causal_conv1d` unavailable during model import so Transformers
uses its PyTorch fallback. If your environment preloads these extensions, use
a separate CPU environment with PyTorch, safetensors and Transformers but
without the GPU extensions. No GPU is needed for `python -m pytest tests/data`.

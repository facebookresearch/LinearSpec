# Score saved completions

`linear_spec.eval.score` grades **task quality**, not throughput, acceptance
length or token parity. It reads local files on CPU. It never generates a
response, runs submitted code, calls a judge or fetches data. Use a held-out
split that you have permission to use. Do not publish private inputs, answer
keys or saved generations.

## From a local question to a score

Run from the checkout with the [target tokenizer installed locally](setup.md).
This toy question illustrates the file format; it is not a benchmark result.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
export MODEL=/path/to/local/Qwen3.5-4B
export RUN="$(mktemp -d)"
printf '%s\n' '{"id":"sum","question":"A bag holds 12 red and 8 blue marbles. How many in total?","answer":"12 + 8 = 20.\n#### 20"}' > "$RUN/questions.jsonl"
python -m linear_spec.eval.workloads short --task gsm8k-boxed \
  --input "$RUN/questions.jsonl" --tokenizer "$MODEL" \
  --output "$RUN/eval-requests.jsonl" --manifest "$RUN/inventory.json" \
  --references "$RUN/refs.jsonl"
```

Only `eval-requests.jsonl` goes to the [benchmark client](inference.md). The
optional inventory contains no answer keys. `refs.jsonl` holds each request's
`id`, `request_sha256`, `task` and validated answer fields. The builder keeps
only the numeric GSM8K reference, not the worked solution. It does not remove
answers from source questions, IDs, images or contexts: check those yourself.

With a [local server](inference.md) running, collect one run:

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/eval-requests.jsonl" \
  --port 30000 --max-new 4096 --save-generations --out "$RUN/plain.jsonl"
python -m linear_spec.eval.score --references "$RUN/refs.jsonl" \
  --candidate "$RUN/plain.jsonl" --tokenizer "$MODEL"
```

For an AR comparison, serve the speculative method with the **same target**
and rerun the benchmark on the same prompt file. For example, on port 30001:

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/eval-requests.jsonl" \
  --port 30001 --max-new 4096 --save-generations --out "$RUN/spec.jsonl"
python -m linear_spec.eval.score --references "$RUN/refs.jsonl" \
  --baseline "$RUN/plain.jsonl" --candidate "$RUN/spec.jsonl" \
  --tokenizer "$MODEL" --draws 2000 --seed 0 --out "$RUN/scores.json"
```

You can also use two corresponding JSONL files from [paired runs](paired_runs.md).
Pass **one file per method**, not a concatenation of repeated measurements.
For an offline end-to-end check without any model files, server or dataset:

```bash
PYTHONPATH=src python -m pytest -p no:cacheprovider -q tests/runtime/test_scoring.py
```

## What to supply and what counts

The [workload guide](workloads.md) lists prompt fields and generation limits.
Add the fields below to each source JSONL row **only when using `--references`**.
Use nonempty strings for scalar answers, including numbers. Use JSON arrays,
not strings containing Python lists. No gold answer is taken from a completion.

| Workload | Reference in source | Per-prompt score |
| --- | --- | --- |
| `short --task gsm8k-boxed` or `gsm8k` | `answer`: number as text or solution ending in `#### number` | First signed number in the **last** balanced `\boxed{…}` after thinking. Ignore thousands separators and common formatting; absolute error below 0.000001. No last-number fallback. Only `gsm8k-boxed` asks for a box. |
| `long --task mcq` or `mcq-thinking` | `answer`: uppercase `A`–`D` | Last explicit answer letter (e.g. `The answer is (B)`), otherwise a lone letter on the last nonempty line. Parentheses, a trailing period and Markdown stars are allowed. No credit for mentioning an option in reasoning alone. |
| `long --task uuid` | Generated with the prompt | Fraction of 20 requested names with the correct UUID. First `Name: UUID` match per name, case-insensitive. Missing names get zero. |
| `long --task tracking` | `answers`: e.g. `{"12345":["ABCDE","FGHIJ"],"54321":["LMNOP"]}` | Mean recall across five-digit values. Take distinct five-capital-letter variables on each value's first `value: ...` line. Missing values get zero; extra guesses are not penalized. Supply the assignments and query in `prompt`. |
| `long --task code` | `answer`: true continuation | Exact first nonempty line, stripping outer whitespace and skipping a leading Markdown fence line. This is not functional correctness. |
| `pages --task docvqa` | `answers`: alternative strings, or one `answer` | Best-span ANLS for multi-page DocVQA, **not** whole-response ANLS. |
| `pages --task qa` | `answer` and optional `answer_format` | Relaxed document match over the entire final text; formats below. |
| `pages --task summary` | `answer`: reference summary | GovReport-style ROUGE-L F1: twice the longest common subsequence length divided by the combined token count. Lowercase `[a-z0-9]+` tokens, whole summary, no stemming. |
| `retrieval` | Generated with the prompt | **Local proxy:** exact single lowercase archive tag after trimming, not multi-key recall. |
| `long --task qa` or `qa-thinking` | `answers`: alternatives, or one `answer` | **Local proxy:** normalized exact match of the first line after the last `Answer:` / `Answer is` marker, otherwise the last line. Not LongBench v2 letter accuracy. |

**Thinking.** The default source is saved `text`. Prefer `--tokenizer` for
thinking tasks: it decodes `output_ids` with special tokens retained using a
local Transformers tokenizer. Some servers strip delimiters in `text`. Only
text after the last `</think>` counts if present. Thinking tasks require that
closing marker even if the opening marker was in the prompt. An unfinished
thinking block, empty final text or no parseable answer scores zero. Qwen
`<|...|>` tokens are removed before scoring. Keep the decoder and tokenizer
revision fixed across methods.

**Document policies.** For DocVQA, compare each alternative to consecutive
whitespace-token spans within two words of its length (the whole response if
shorter). Lowercase, normalize Unicode and whitespace, strip Markdown emphasis
and trim span-edge punctuation. Use the best `1 − edit_distance / max_length`
character similarity, counting normalized distances **at least 0.5** as zero.
The page number and explanation are not graded separately. An answer in a
quotation can earn credit even if the conclusion is wrong.

For `pages --task qa`, the default `String` requires the normalized answer as
contiguous whole tokens. Here and for normalized QA, apply Unicode NFKC,
lowercase, remove grouping commas, replace most punctuation with spaces and
collapse whitespace; retain decimal points, hyphens and `%`. `Integer` matches
the first reference number exactly against any output number; `Float` allows
1% relative error (absolute floor 1e-9). `List` expects a JSON array of
required strings and scores the fraction matched, treating plain numeric items
as floats. `None` expects `"not answerable"` as the reference and looks for that
phrase. These rules and ROUGE-L follow the paper's sampling controls; the
benchmark client still uses greedy decoding. They are not judge-based scores.

## Checks and interpretation

- Use **new** output paths. References and results must have unique IDs.
  Repeated request hashes under different reference IDs are rejected. Each
  result must have the reference's request hash, valid `output_ids`, matching
  `completion_tokens`, a positive `prompt_tokens` and `finish` of `stop` or
  `length`. Timing-only and legacy unhashed results are not scoreable. The
  hash binds the effective request, including inline images and sampling cap,
  not the gold answer, output, tokenizer revision or model. Lowering the
  client's cap below the row's `max_new` changes the hash.
- `tasks` reports `score_pct` as 100 times the mean over **all reference
  prompts** in each task. `parsed`, `unparsed` and `missing` partition the
  denominator. `length_capped` overlaps them: capped outputs are kept and
  scored normally. A single nonempty run may omit IDs; absent rows get zero.
  Unknown IDs, malformed rows and empty files are errors, not wrong answers.
- Paired scoring requires full coverage and equal prompt token counts for
  each ID. `delta_pp` is **candidate minus baseline** in percentage points.
  `wins`, `ties` and `losses` compare their per-prompt scores. `ci95_pp` is
  the percentile interval from resampling paired differences within each
  task in sorted ID order (2,000 draws, seed 0 by default). Tiny samples or
  identical scores can give a degenerate interval; this is not proof of parity.
- The JSON report contains aggregates, not raw answers, prompts or IDs. It
  does not pool unrelated tasks, reconstruct the paper's original splits,
  reproduce the stratified multimodal pool, or score unsupported tasks such
  as MATH-500, HumanEval, chat or video. Use [parity and timing](paired_runs.md)
  separately. Local wording, inputs, and parser edge cases can change scores.

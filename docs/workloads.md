# Build local benchmark workloads

`linear_spec.eval.workloads` writes prompt-only JSONL for the
[benchmark client](inference.md#3-measure-served-acceptance-and-speed). Use it
to compare methods on the **same requests**, not to reconstruct the exact
Table 2 evaluation set. It does not fetch datasets, run models or execute code
from an input. To measure task quality as well as speed, add `--references`
when building a supported task, then [score saved completions](scoring.md).
This writes a **separate, private** answer key; the prompt file and optional
`--manifest` stay answer-key free. No answers are required by default.

For tokenized evaluation data, use the [Quick Start conversion](sweep.md#benchmark-the-quick-start-draft). `workloads held-out` needs no tokenizer, weights or SGLang. It writes one request per distinct prompt token sequence in first-seen order and reports input, duplicate and output counts. It does not create a scoring key or manifest.

For the raw text examples below, use the [training or serving environment](setup.md) and a local copy of the **target tokenizer and chat template**. No weights are needed to make prompts. For pages, only Pillow is needed in addition to the package. Run from the repository root, keep all data outside the checkout and choose new output paths.

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
export MODEL=/path/to/local/Qwen3.5-4B
export RUN="$(mktemp -d)"
```

## Start without a dataset: exact-length retrieval

```bash
python -m linear_spec.eval.workloads retrieval --tokenizer "$MODEL" \
  --lengths 8K 32K 128K --count 2 --seed 7 \
  --output "$RUN/retrieval.jsonl" --manifest "$RUN/retrieval.json" \
  --references "$RUN/retrieval-refs.jsonl"
```

This produces six requests: two cases at each of **8,192, 32,768 and 131,072
input tokens**, including the chat wrapper and assistant prefix. `K` means
1,024. Use `--lengths 8K 16K 32K 64K 128K` for all five length settings, or a
single integer for one size. `--count` is per length.

For each case, a random string appears once near the start of a synthetic
station log. A question at the end asks for that string. Lengths for the same
seed and case share the tag and the start of the log. The builder tokenizes
the two sides of the template and the log separately, then slices only the
log's token IDs. Its last record can be partial. The benchmark consumes those
IDs directly; decoding to text and tokenizing again can change the count.
Only `retrieval` guarantees a particular prompt length.

The random strings and distractors are a new approximation of the paper's
far-back retrieval task, not the original generator or a full long-text suite.
Report this family separately: it rewards copying, and including it can change
a pooled speed comparison substantially.

## Adapt your local text

Use UTF-8 JSONL, one example per line. These examples assume you have already
prepared local files with the fields in the table below. Task names specify
**input formats**, not dataset downloads. `--limit N` uses the first N rows in
file order; no shuffling, padding, length filtering or truncation is applied.

```bash
export DATA=/path/to/local/inputs
python -m linear_spec.eval.workloads short --task gsm8k \
  --input "$DATA/questions.jsonl" --tokenizer "$MODEL" --output "$RUN/math.jsonl"
python -m linear_spec.eval.workloads short --task humaneval \
  --input "$DATA/functions.jsonl" --tokenizer "$MODEL" --output "$RUN/python.jsonl"
python -m linear_spec.eval.workloads long --task qa \
  --input "$DATA/documents.jsonl" --tokenizer "$MODEL" \
  --output "$RUN/qa.jsonl" --manifest "$RUN/qa.json"
```

| Family | `--task` | Required local fields | Thinking | `max_new` |
| --- | --- | --- | --- | ---: |
| `short` | `gsm8k`, `math` | `question` or `problem`, respectively | on | 4,096 |
| `short` | `gsm8k-boxed` | `question`; adds the step-by-step and boxed-answer request | on | 4,096 |
| `short` | `humaneval`, `mbpp` | `prompt` (function stub) or `text` (problem), respectively | on | 4,096 |
| `short` | `chat` | `prompt` (one user turn) | on | 4,096 |
| `long` | `qa`, `qa-thinking` | `context` and an open-ended `question` | off / on | 1,024 / 3,072 |
| `long` | `mcq`, `mcq-thinking` | `context`, `question` and `choice_A` through `choice_D` | off / on | 1,024 / 3,072 |
| `long` | `uuid` | `context` (local prose in which to insert 40 UUIDs) | off | 1,024 |
| `long` | `summary`, `code` | `context` (document or repository excerpt) | off | 1,024 |
| `long` | `chat` | `messages`: alternating `user` and `assistant` objects with `role` and string `content`, starting and ending with `user` | off | 1,024 |
| `long` | `tracking` | `prompt` (your variable-tracking task, including the final question) | off | 512 |
| `retrieval` | — | Generated from `--seed`, `--count` and `--lengths` | off | 1,024 |

Supply nonempty plain strings, not rendered Qwen control tokens. For QA, the
builder requests step-by-step reasoning with verbatim supporting passages;
it does not transform multiple-choice items into open-ended questions for you.
Programming tasks are chat requests for code, not raw continuation or execution
benchmarks. The builder passes `enable_thinking` explicitly to the local chat
template, then encodes the rendered prompt without adding extra special tokens.
Use a template that honors this flag. The text output uses `input_ids` and
must be served with the same tokenizer revision.

### Paper-style alternatives

Use `gsm8k-boxed` for a new scored run. The original `gsm8k` task still sends
only the question. The LongBench v2-style `mcq` tasks retain four choices,
request reasoning with quotations and ask for a single letter on the last
line. They are **not** the separate official CoT run. Supply a context excerpt
that fits the server after adding the wrapper, question and output budget.

For a closer match to the paper's synthetic retrieval than the single-tag
station log, give `uuid` one **local context** per row. The builder inserts 40
station/UUID pairs at sampled depths (preferring sentence breaks) and asks for
20 of them as `Name: UUID` lines. The seed is 100 plus the zero-based input
index. Keep rows in the same order to reuse the keys across different-length
excerpts. The station names, wording and local contexts differ from the paper;
this task adds tokens and does **not** enforce a length budget.

```bash
python -m linear_spec.eval.workloads long --task uuid --tokenizer "$MODEL" \
  --input "$DATA/excerpts.jsonl" --output "$RUN/uuid.jsonl" \
  --references "$RUN/uuid-refs.jsonl" --manifest "$RUN/uuid.json"
```

## Ordered page images

```bash
python -m linear_spec.eval.workloads pages --input "$DATA/page-questions.jsonl" \
  --output "$RUN/pages.jsonl" --manifest "$RUN/pages.json"
python -m linear_spec.eval.workloads pages --task summary \
  --input "$DATA/reports.jsonl" --output "$RUN/reports.jsonl"
```

Each input row needs `images`, a nonempty list of local PNG/JPEG file paths
in reading order. Relative paths resolve next to the input JSONL. The default
`--task qa` also requires a plain `question`. The instruction comes first,
followed by numbered page labels and images, then the question. It asks for an
answer, supporting page numbers, a verbatim quote and a short explanation
(1,024 output tokens maximum). `--task summary` instead asks for about 550
words on a report's purpose, findings and recommendations, without requesting
quotes (2,048 tokens maximum).

For the paper's **multi-page DocVQA** format, use `--task docvqa` with
`images` and `question`. Supply the ordered pages including distractors. The
prompt asks for one page number, a quotation, an answer and an explanation
(1,024 output tokens). Use this task for best-span ANLS, not the relaxed
match used for `pages --task qa`.

All three use the non-thinking [Qwen3.5 image format](multimodal.md), with `text`
and inline `image_data` in the same order. **The JSONL contains the actual
images**, including any metadata on unchanged files. The builder does not
render PDFs, add distractor documents, reorder or sample pages, or ingest
videos. Choose the pages yourself. For a report like the paper's, supply the
first 51 pages or all 50 for a shorter report.

The per-page budget is 2,464 visual tokens for `qa` and `summary`, and 1,024
for `docvqa`. Here a 32 × 32 pixel merged patch is an estimate for Qwen3.5.
Pages over budget are resized down to fit the grid and encoded as PNG. Smaller pages are
not enlarged. The server's processor determines the true expanded length;
the paper's nominal 128K document QA setting was not 131,072 tokens per request.
For unmodified images and an arbitrary question, see the [image example](multimodal.md).

## Check and compare

The builder validates each row with `eval.benchmark.request_body`. IDs include
the family and task, then `id`, `task_id` or the zero-based row index. IDs must
be unique. Extra fields such as solutions and tests are not copied. The optional
`--manifest` records settings, IDs, request fingerprints, input token counts
(`null` before image expansion), image counts and generation caps. It contains
neither prompt bodies nor answer keys. Record your tokenizer revision and input
split separately. Invalid rows or duplicate IDs abort the build.

`--references` also rejects unsupported tasks, invalid answer keys and repeated
rendered requests under different IDs. Keep all output paths distinct. See
[task scoring](scoring.md) for the answer fields and comparison protocol.

With a [local server](inference.md) running, use only the prompt file for
inference. Use `--save-generations` for a scored run; omit it for timing only.

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/retrieval.jsonl" \
  --port 30000 --max-new 4096 --save-generations --out "$RUN/plain.jsonl"
python -m linear_spec.eval.score --references "$RUN/retrieval-refs.jsonl" \
  --candidate "$RUN/plain.jsonl"
```

Use `--multimodal` on the **server** for pages. No client `--tokenizer` or
`--thinking` flag is needed. The lower of each row's cap and the client's
`--max-new` wins. The manifest fingerprints assume no lower client cap.
Budget for input **plus** completion: the paper's server context limits were
40,960 for short text, 135,168 for long text and 141,312 for multimodal runs.
Use separate files per length for per-length summaries. Reuse each file across
methods and [check greedy parity](inference.md#check-greedy-parity) separately
from timing.

The generation caps, thinking modes and broad task structure follow the
paper's evaluation appendix. Instruction wording, local data, document lengths,
selection and task proportions are not the original ones. These builders do
not recreate the full short-text mix, seven-family sampling protocol, video
or agent suites, or the four GPU-swapped measurements. See the
[reproduction guide](reproduction.md) for reporting limits.

For a CPU-only check with a tiny tokenizer built from scratch and generated
page images, run `python -m pytest -p no:cacheprovider -q tests/runtime/test_workloads.py`
with Transformers, Pillow and pytest installed.

# Prepare benchmark data from local sources

`python -m linear_spec.eval.prepare_bench` turns **one dataset at a time** into
prompt-only JSONL for [the benchmark client](inference.md). Use it for source
annotations, split shards, image collections and pre-extracted frames. If you
already have normalized records, see [workloads](workloads.md) instead. Both
commands validate the same request format and produce compatible manifests and
[scoring keys](scoring.md).

These are local task builders, **not the paper's frozen evaluation sets**.
No examples, frames, page images, model files or answer keys are supplied.
Use data you have permission to use. Keep prompts, media, saved completions and
references private. The builder does not fetch files, run dataset scripts,
execute code in records, call tools or start inference.

## Run one task

Run from the checkout. Set `DATA` to your local inputs, `RUN` to an output
directory and `MODEL` to a trusted local target tokenizer directory with its
chat template. The examples use placeholder filenames, not download commands.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
python -m linear_spec.eval.prepare_bench --help
python -m linear_spec.eval.prepare_bench --dataset gsm8k \
  --input "$DATA/gsm8k/test.jsonl" --tokenizer "$MODEL" --limit 30 \
  --output "$RUN/gsm.jsonl" --manifest "$RUN/gsm.json" \
  --references "$RUN/gsm-keys.jsonl"
```

Only the file given to **`--output`** goes to the client. For example, with a
[local server](inference.md) already running:

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/gsm.jsonl" \
  --max-new 4096 --save-generations --out "$RUN/gsm-results.jsonl"
python -m linear_spec.eval.score --references "$RUN/gsm-keys.jsonl" \
  --candidate "$RUN/gsm-results.jsonl" --tokenizer "$MODEL"
```

Text rows contain `id`, `input_ids`, `max_new`. Visual rows contain `id`,
rendered `text`, inline `image_data` in placeholder order and `max_new`. Use
`--multimodal` on the server for those. No additional client chat template is
needed. Do not lower the client's cap below a row's `max_new`: that changes the
request fingerprint. Allow space for the prompt **and** completion. The paper
used context limits of 40,960 for short text, 135,168 for long text and 141,312
for multimodal inputs. Verify actual token counts on your server.

- Choose distinct new paths. A malformed selected record, duplicate output ID
  or invalid reference aborts preparation rather than publishing partial rows.
- `--manifest` writes settings, IDs, request SHA-256 fingerprints, image counts,
  caps and actual text prompt lengths (`null` before visual expansion). Record
  dataset version, file order, tokenizer revision and media preprocessing
  separately. Reuse the same prompt file across methods.
- `--references` writes a separate, request-bound JSONL **only** for tasks
  marked with a scoring key below. Other tasks are for timing or separate
  grading. Repeated requests with different IDs are rejected when scoring,
  including identical short excerpts at multiple nominal lengths. Use one file
  per length for separate scores and throughput summaries.
- Prompt builders select fields, not entire records. They cannot remove answers
  already in the input question, history, ID, context or pixels. Review those
  fields. Unchanged images may still contain metadata.

## Files, selection and local paths

Use a preselected file directly, or request a split explicitly. File extensions
are `.json`, `.jsonl`, `.json.gz`, `.jsonl.gz`, `.parquet` and `.tsv` (header
row). Use UTF-8. JSON accepts an array, a single record, a `data` array, an
ID-to-object map (e.g. GQA), or a top-level split-to-array/object map with
`--split`. JSONL has one object per nonblank line. List columns can be arrays,
JSON-encoded arrays or flat quoted lists of constants. Expressions are not run.
JSONL and Parquet are streamed; JSON is read as a whole. Parquet uses PyArrow
if already available in your environment. Otherwise use a local JSON export.
Text tasks require Transformers and `--tokenizer`; visual tasks require Pillow
and **omit** `--tokenizer`. See [setup](setup.md).

- **File without `--split`:** use the supplied records; there is no automatic
  held-out filtering. Don't point this at a train/test mixture.
- **File with `--split S`:** select exact `split` or `dataset_split` labels,
  a corresponding JSON container, or a file named `S.ext` or
  `S-00000-of-00001.ext`. An unmarked arbitrary filename does not prove a split.
- **Directory with `--split S`:** look directly in the directory and `data/`
  for one `S.ext` or one complete zero-based `S-N-of-M.ext` series. Shards run
  in numeric order. Ambiguous formats, duplicate or missing shards fail. Specify
  a file directly to use just one shard. There is no recursive split search or
  implicit alias between `val`, `validation`, `test`, `test_sft` and `train`.
  The MME category tree below is the one directory input without `--split`.
- `--limit N` takes the first N eligible source items **before** length or
  subtitle-order expansion. Exceptions: DocVQA draws and UltraChat anchors are
  described below. `--seed` defaults to 0 and affects randomized recipes only;
  it does not shuffle ordinary file reads. `--paper-pool` opts into the source
  selection rules below, not a guarantee of identical prompts or membership.
- IDs start with the dataset and use the first available `_id`, `question_id`,
  `questionId`, `task_id`, `unique_id`, `trajectory_id`, `query_id`, `uid`,
  `prompt_id`, `id`, `index`, or the zero-based selected ordinal. MME uses the
  ordinal because question IDs repeat. Generated cases and video summaries
  have their own draw/video IDs. Suffixes distinguish lengths, turns and frames.
  Preserve input order and avoid concatenating independently built shards with
  colliding IDs.
- **Media** must be local, single-frame PNG/JPEG. A field may be a relative
  filename, binary bytes in Parquet, or an image object with `bytes` or `path`
  (`bytes` wins). Paths resolve under `--media-root`, otherwise the input file's
  parent or input directory. No URLs, absolute paths, `..` or escaping symlinks.
  Use a common root and relative paths if annotations and images are separate.
  Source text must not contain chat control markers such as `<|` or `<think>`.

## Short text

Use the held-out test or filtered evaluation tables for each source. The first
five tasks use thinking with a 4,096-token generation cap. The paper's timing
set used 150 turns across these five; `--limit 30` per task selects a local
subset, not the original turn inventory. Tests, solutions and reference dialog
answers are not appended to the prompts.

| `--dataset` | Local source fields and prompt | Scoring key |
| --- | --- | --- |
| `gsm8k` | `question`; ask for steps and a boxed result | `short-gsm8k-boxed`: `answer` as numeric text or a worked solution ending in `#### number` |
| `math500` | MATH-500 `problem`; same box instruction | — |
| `humaneval` | `task_id`, `prompt`; wrap the function prefix in a Python fence. No test harness or execution. | — |
| `mbpp` | Sanitized/filtered `prompt`, otherwise original `text`; use as written | — |
| `mt-bench` | `turns` or filtered `prompt`, an array of user strings. First turn by default. | — |
| `speed-bench` | Local `conversations` or `messages` alternating user/assistant `role,content`, ending with user, or plain `prompt`. Thinking off, 4,096 new. | — |

For MT-Bench turn two, run turn one with `--save-generations` as above. Prepare
again with the same tokenizer, input and selection, adding `--mt-responses
"$RUN/turn1-results.jsonl"` and a new output path. Each `id` and turn-one
`request_sha256` must match. Turn one must finish, not hit the length cap.
The builder decodes `output_ids` with special tokens retained (or uses `text`
if IDs are absent), requires a closing `</think>` and keeps only the final
answer. The next user message is the second string. This is a fixed
history, not an interactive rollout or a prefix-cache measurement. SPEED-Bench
accepts prompt exports, not regenerated token streams. It does not reproduce
the qualitative/8K/16K stratification or the paper's output-dependent exclusions.

## Long text

```bash
python -m linear_spec.eval.prepare_bench --dataset longbench-v2-thinking \
  --input "$DATA/longbench/data.json" --tokenizer "$MODEL" --paper-pool \
  --lengths 8K 16K 32K 64K 128K --output "$RUN/qa-thinking.jsonl" \
  --manifest "$RUN/qa-thinking.json" --references "$RUN/qa-thinking-keys.jsonl"
python -m linear_spec.eval.prepare_bench --dataset ultrachat \
  --input "$DATA/ultrachat" --split test_sft --tokenizer "$MODEL" \
  --lengths 8K 32K 128K --limit 5 --output "$RUN/chat.jsonl"
```

These are the seven long-text families. `--lengths` defaults to `8K`. Nominal
8/16/32/64/128K mean **8,000 / 16,000 / 32,000 / 64,000 / 126,000** input tokens,
including the template and assistant prefix, not exact token counts. The same
selected items are expanded in the given bucket order. Short inputs aren't
padded. Thinking is off and the generation cap is 1,024 unless noted.

| `--dataset` | Input and construction | Scoring key |
| --- | --- | --- |
| `longbench-v2` | `_id`, `context`, `question`, `choice_A` through `choice_D`; ask for reasoning with quotes and a final letter | `long-mcq`: `answer` A–D |
| `longbench-v2-thinking` | Same prompts, thinking on, 3,072 new | `long-mcq-thinking`: `answer` A–D |
| `longbench-v2-summary` | `context` only; request an ordered summary of about 600 words | — |
| `ruler-uuid` | `context` as prose; insert 40 station/UUID pairs, query 20 | `long-uuid`, generated |
| `ruler-tracking` | `context` as prose; interleave six chains of six distinct five-letter variables, one five-digit value per chain; 512 new | `long-tracking`, generated |
| `long-code-arena` | Project completion `repo`, `completion_file.{filename,content}` and parallel `repo_snapshot.filename[]`, `repo_snapshot.content[]` | `long-code`, first nonempty continuation line, not functional correctness |
| `ultrachat` | UltraChat-200k `test_sft` conversations in `messages[]` (`role`, `content`); return to the first question after more dialogue | — |

For LongBench v2, truncate the **context prefix only** and re-render until it
fits. The question and choices stay intact, but the evidence may be outside the
excerpt. This is not the separate official CoT run. RULER-style prompts shrink
the prose, not the facts: regenerate with the same per-row randomness at every
length, inserting facts near sentence ends at sampled depths. These are not
standard RULER files. For exact-length single-tag retrieval use
[`workloads retrieval`](workloads.md).

`--paper-pool` on the five document/prose tasks expects the **same full**
LongBench v2 file for each command. Keep contexts over 700,000 characters outside
`Code Repository Understanding`; shuffle with the seed. Use the first ten for
both QA modes and the next ten for summaries. Exclude those 20 `_id`s from
`Single-Document QA` and `Multi-Document QA`, shuffle the remainder in source
order with seed + 1 and take ten each for UUID and tracking. A short pool may
produce fewer cases. With ten per family at five lengths the seven families
would give 350 prompts. For a smaller nested subset of these five tasks, use the same seed and
`--limit` after pool selection.

Long Code Arena splits the target at `max(20, floor(2 * line_count / 5))` with
lines separated by `\n`. Exclude the target path and exact copies of the
completion file from snapshot context; only its prefix is shown. Keep whole nonempty files below 60,000 characters
with suffix `.py`, `.md`, `.rst`, `.txt`, `.cfg`, `.toml`, `.yaml`, `.yml`,
`.ini`, `.sh` or `.json`. Rank Python first, then common directory depth,
shorter files and filename. Consider a ranked prefix of about 130K tokens;
place the most relevant fitting files last. No continuation or an oversized
target prefix is an error. `--paper-pool` takes up to ten distinct repositories
with target length 6,000–30,000 characters and at least 600,000 other eligible
characters. No checkout is read from repository filenames.

UltraChat shuffles complete alternating conversations of at least two pairs
(seed + 3). The first `--limit` (default ten) are anchors. Pack whole histories
from up to 600 other conversations in seeded order, then ask for a correction
and expansion of the first answer, quoting up to 400 characters of the opening
question. The anchor must fit intact. Changing the number of anchors changes
the filler pool. This task reads the conversation pool into memory.

### Static agent prefixes

These are **history replay**, not agents running tools. Supply a local JSON
array of tool definitions in `tools` (also accepted as a JSON string), or via
`--tools FILE`. A definition is a function schema or a `function` wrapper.
Call arguments may be objects or serialized JSON objects. Missing/null arguments
become `{}` and non-JSON strings become a single `input` field. For each bucket,
keep a fitting prefix immediately before an assistant action
following a user or tool message. Omit that action and everything after it.
The local chat template must support tools. Thinking is off, 1,024 new, no
scoring. There is no cross-session packing, per-domain balancing, minimum
bucket occupancy or recreation of the 288-prompt sample.

| `--dataset` | Source schema |
| --- | --- |
| `swe-rebench` | OpenHands `trajectory_id`, `trajectory[]` with `role`, `content`, optional `tool_calls[].function.{name,arguments}` or tool `name` |
| `browsecomp-plus` | Local rollout `query_id`, `history[]` in the same message schema; supply the matching tool definitions yourself |
| `apigen-mt` | `system`, `tools`, `conversations[]` with `from` and `value`: `human`, `gpt`, `observation` map to user, assistant, tool; `function_call` holds JSON `name,arguments`. Consecutive calls are grouped. |

## Single images

All use one image, thinking off and 1,024 new tokens. The estimated image cap
is 1,024 merged 32×32 patches, except HR-Bench's high-resolution 16,384 cap.
These are prompt adapters, **not** VQA scoring implementations. The paper used
80 MM-Vet, 80 GQA, 80 VizWiz and 84 MME questions. This command does not
reconstruct capability, answer-type, image or category quotas.

| `--dataset` | Expected source; fields used |
| --- | --- |
| `mmvet` | MM-Vet test table or ID-keyed JSON; `image` or `imagename`, `question` as written |
| `gqa` | Balanced testdev questions: `id`, `question`, `imageId` → `<imageId>.jpg`, or embedded `image`. For separate tables use `--image-index FILE` with `id,image`; for image shards use `--image-index DIR --image-split S`. Index paths resolve next to that table or under that directory. |
| `vizwiz` | Validation `image`, `question`; request an explanation and allow “Unanswerable” |
| `mme` | Table with `image`, `question`, or `--input DIR` with `category/images/stem.jpg` and `category/questions_answers_YN/stem.txt` or flat pairs in `category/`. Each nonblank line is question, tab, yes/no. Use every question, never the label. |
| `hr-bench` | HR-Bench 8K `index`, `image` (also raw base64), `question`, `A`…`D`; keep `cycle_category` 0 if present |
| `scienceqa-img` | Test `image`, optional `hint`, `question`, `choices`; skip null images and letter the options |
| `textvqa` | Validation `question`, `image` or `image_id` → `<image_id>.jpg`; JSON `data` wrapper supported |
| `chartqa` | Test `imgname,query` or `image,question`; ignore labels |

## Page images

```bash
python -m linear_spec.eval.prepare_bench --dataset mmlongbench-doc \
  --input "$DATA/mmlongdoc_K128.jsonl" --media-root "$DATA/mmlb_image" \
  --paper-pool --lengths 128K --output "$RUN/docs.jsonl" --manifest "$RUN/docs.json"
python -m linear_spec.eval.prepare_bench --dataset docvqa \
  --input "$DATA/docvqa" --split validation --lengths 8K 32K 64K 128K \
  --limit 32 --seed 0 --output "$RUN/mixed.jsonl" --references "$RUN/mixed-keys.jsonl"
```

All page tasks put a label before each image and the query last. These use
**estimated** visual budgets, not the text limits above. No PDFs are rendered.
Thinking is off; QA allows 1,024 new tokens. Use the following source layouts:

- **`mmlongbench-doc`, `longdocurl`, `slidevqa`**: use each MMLongBench K128
  question list separately. Required: `doc_name`, `page_list` of relative paths
  including distractors in the intended order, zero-based `ans_page_list`,
  `question`; preserve `id` if present. Match the parent folder to `doc_name`.
  `*_page0.jpg` denotes the first page; SlideVQA `*-1-1024.jpg` denotes the
  first slide. Labels show one-based, document-relative numbers. For each
  `--lengths` bucket (default 128K), reserve 1,500 tokens out of K × 1,024;
  begin with the entire evidence interval, then grow alternately right and
  left while pages fit. Each page costs at most 2,464 patches without upscaling.
  Missing evidence or an over-budget evidence interval fails instead of silently
  scoring a partial answer. `--paper-pool` groups rows with complete evidence
  by document and takes one seeded question per shuffled document, up to
  60/20/20 respectively (seed offsets 0/1/2). Media must exist for chosen items.
- **`mmlongbench-doc` without a K128 list**: original table `doc_id` (PDF
  filename), `question`, one-based `evidence_pages`. Supply page renders under
  `<doc_id stem>/p001.jpg`, `p002.jpg`, …, numbered consecutively. This variant
  has no distractor documents, uses a 1,024-patch cap and does not use
  `--paper-pool`. Empty evidence lists are unsupported.
- **`govreport`**: use the MMLongBench summarization table, not report text.
  `image_list` is the page order. Take the first 3/6/12/25/51 pages at
  8/16/32/64/128K (default 128K), or all if shorter. Fit pages to a 2,464-patch
  grid, including enlargement. `--paper-pool` samples up to 60 reports with at
  least 50 pages after sorting by string ID. Ask for about 550 words on purpose,
  findings and recommendations, up to 2,048 tokens. `pages-summary` uses `summary`
  as a string or a list of sections with `paragraphs` arrays joined by newlines.
- **`docvqa`**: validation pages with `image`, `question`, `answers`. Group by
  `ucsf_document_id,ucsf_document_page_no` or filename when both are absent.
  Fit the first image per page to 1,024 patches. Shuffle distinct pages for
  each seeded draw, charging 8 extra tokens per page and reserving 1,500. Stop
  at the first page that would exceed the budget; require at least two. Ask a
  random question about a random included page. Default `8K`, **`--limit`
  means draws per length** (default one). The fitted page pool is held in
  memory; use one validation shard for smaller runs.
- **`mp-docvqa`**: keep a single document's `page_ids` order. Read the matching
  `image_1` … `image_N` slots, an aligned `images` list, or `<page_id>.jpg`
  files. Use `questionId`, `question`, `answers`. One to 20 pages are accepted,
  capped at 1,024 patches each. Select 8–20 pages upstream for the paper's
  range. No random mixing or `--lengths`.

Document QA uses `pages-qa` with `answer` and optional `answer_format`
(`String`, `Integer`, `Float`, `List`, `None`). An array or serialized array implies `List` unless you specify an explicit format:
items are **all required**, not alternatives. Supply an explicit format when
needed; no external label join is inferred. The two DocVQA tasks use
`pages-docvqa` with alternative `answers` or a single `answer`. See
[scoring](scoring.md) for the distinction between relaxed match and best-span
ANLS. These are not official evaluator runs.

## Video sources as ordered image proxies

**Not native video.** The benchmark accepts `image_data`, not a video tensor.
Use `--frames N` to opt into a sequence of individual image placeholders.
There is no video decoder, temporal patch merging, video timing embedding or
video scorer. Do not compare these measurements to the paper's native video
throughput or claim the same visual token count.

```bash
python -m linear_spec.eval.prepare_bench --dataset video-mme-subtitles \
  --input "$DATA/video-questions.parquet" --media-root "$DATA/extracted" \
  --video-metadata "$DATA/timing.json" --frames 128 --subtitle-order both \
  --limit 1 --output "$RUN/dialogue.jsonl" --manifest "$RUN/dialogue.json"
```

Use an ordered `frames` list of relative image paths or put consecutive files
such as `f00001.jpg` under `<media-root>/<video key>/`. Numeric basenames and
`frame_1.png` also work. For N requested frames from M ≥ N inputs, select
zero-based indices `floor((2i+1)M/(2N))` for `i=0…N-1`. No repeating to pad,
no lexical sorting of frame numbers. Each image is capped at 210 patches for
N ≤ 128, otherwise 104, to approximate a visual budget, not native geometry.
The paper used 128 frames around 896×480 or 1,152 around 608×352. Start small:
inline JSONL can be very large and the benchmark client reads it into memory.

| `--dataset` | Source and task |
| --- | --- |
| `video-mme` | Test `duration` exactly `long`, key `videoID`, `question_id`, `question`, `options` (keep existing letter prefixes). One MCQ per selected question; 1,024 new. |
| `video-mme-subtitles` | Same long split, first record per `videoID`. Chronological dialogue summary with verbatim quotes, 2,048 new. No MCQ or answer appended. |
| `lvbench` | `key` identifies frames, `uid` identifies the question; `question` already contains options. MCQ with reasoning, 1,024 new. The source table may be named `train`; choose the intended evaluation records explicitly. |
| `vdc` | `video_name` basename without extension identifies frames. Request a detailed chronological description, 2,048 new. Ignore `detailed_caption`. |

For subtitled Video-MME, supply a UTF-8 SRT file at `subtitle/<videoID>.srt`
or a relative path in `subtitle`. Specify the **extracted sequence's** `fps`
(not the source movie's), or `duration_s`, or `--video-metadata` with a JSON
object keyed by `videoID` whose values contain `duration` in seconds and
optional `frames` count. Use sampled source index `j` at `j/fps` or
`j × duration / M`, assuming uniform coverage starting at zero. Keep each cue
active at any selected instant once (inclusive endpoints), without timestamps.
Empty matches fail. `--subtitle-order both` (default) creates two requests,
`after` then `before` the images; the instruction is always last. This models
the two orders, not the original 28-video selection. Irregular timestamps,
MLVU, alternate thinking-video prompts, and native video serving are not covered.

## Offline checks

```bash
PYTHONPATH=src HF_HUB_OFFLINE=1 python -m pytest -p no:cacheprovider -q \
  tests/runtime/test_prepare_bench.py tests/runtime/test_workloads.py \
  tests/runtime/test_scoring.py
```

The checks create synthetic inputs locally, including a tiny tokenizer and
solid-color images. They test shape, selection, ordering, truncation, reference
binding and failure handling, not paper scores or performance.

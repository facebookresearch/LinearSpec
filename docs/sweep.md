<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Sweep local benchmarks on one GPU

`python -m linear_spec.eval.sweep` runs **one server at a time**. It starts
[the launcher](inference.md), waits for its loopback listener, sends prepared
requests through `eval.benchmark`, stops that server, and compares methods at
matching settings. Do **not** start a server separately. Use a new output
directory outside the checkout for each invocation.

## Benchmark the Quick Start draft

After step 4 of the [Quick Start](../README.md#quick-start), stay in the **training environment** and run these commands from the repository root. If you opened a new shell, activate `.venv-train` and restore the paths from steps 2–3: `MODEL` is the 2B target, `DATA` holds the prepared splits and `RUN` is the **existing** directory created by `train_local.py`.

Build a text workload from the same held-out rows you evaluated offline. The `held-out` command copies `input_ids` up to, but not including, the first `1` in `loss_mask`. It keeps the first occurrence of each exact prompt token sequence, even if the rows have different IDs or answers. It never writes the response, mask or source metadata to the request file.

```bash
export DRAFT="$RUN/short"
export PROMPTS="$RUN/eval-requests.jsonl"
export TOKEN_RANK="$RUN/token-rank.safetensors"

python -m linear_spec.eval.workloads held-out \
  --input "$DATA/eval.jsonl" --output "$PROMPTS"
```

For example, if two of three rows share a prompt, the command prints:

```json
{"input_rows": 3, "duplicates_removed": 1, "unique_prompts": 2}
```

**Only the timing workload changes.** Offline evaluation still uses every row in `eval.jsonl`. Report the unique prompt count with your timings. Use `--runs 3` on the sweep to time the whole workload three times; do not duplicate rows. For concurrent runs, prepare at least as many distinct requests as the peak concurrency.

If you already have a [prompt-only request file](#inputs-and-safety-checks), keep the `DRAFT` and `TOKEN_RANK` exports, set `PROMPTS` to your file and skip the conversion. The sweep still rejects duplicate requests. For this example, omit `max_new` or set it to 2–32 in each row.

Check the requests in the training environment. The command below writes `$RUN/plan/manifest.json` without SGLang, model weights or a running server. Check `requests_per_run` against `unique_prompts`. This is a plan, not a speed measurement.

```bash
python -m linear_spec.eval.sweep \
  --target "$MODEL" --draft "$DRAFT" --token-rank "$TOKEN_RANK" \
  --workload "qa:short:$PROMPTS" --methods plain linearspec \
  --context-lengths 40960 --concurrency 1 --warmup 1 --max-new 32 \
  --require-parity --plan-only --output "$RUN/plan"
```

### Time the Quick Start draft

Check [GPU support](inference.md#linearspec-serving-hardware) and [set up `.venv-serve`](setup.md#serving) in a separate shell. Return to the original shell so `MODEL`, `RUN`, `DRAFT`, `PROMPTS` and `TOKEN_RANK` keep their values. Use your 2B target and `short/` draft here. The [inference guide](inference.md#1-prepare-serving-inputs) uses a different pair: a 4B target and a `long/` draft.

```bash
source .venv-serve/bin/activate
python -m linear_spec.runtime.prepare rank --target "$MODEL" \
  --captures "$RUN/captures" --out "$TOKEN_RANK"

python -m linear_spec.eval.sweep \
  --target "$MODEL" --draft "$DRAFT" --token-rank "$TOKEN_RANK" \
  --workload "qa:short:$PROMPTS" --methods plain linearspec \
  --context-lengths 40960 --concurrency 1 --warmup 1 --max-new 32 \
  --require-parity --output "$RUN/sweep"
```

In `$RUN/sweep/results.md`, check that **Matched** equals **N** for LinearSpec before comparing **Decode tok/s**. The JSON report also gives the mismatch count (`different`). With `--require-parity`, a mismatch returns status 1 after writing the report.

This short run caps generation at 32 tokens. It checks the serving path, not the paper's timings. To repeat it with unchanged inputs, reuse the requests and ranking and run only the sweep with a new output directory.

## First run

Use this example for a **different checkpoint or workload**. If you ran the Quick Start above, skip to [reading the results](#read-the-results) or [building a matrix](#build-a-matrix).

In the [serving environment](setup.md#serving), set `MODEL`, `DRAFT` and `TOKEN_RANK` as in [Prepare serving inputs](inference.md#1-prepare-serving-inputs). Set `PROMPTS` to a held-out file of rendered text or prompt-only token IDs and `RUN` to a private working directory. This command measures plain decoding followed by LinearSpec. The default generation limit is 4,096 tokens. For a smaller test, omit `max_new` or set it to 2–32 in each row and add `--max-new 32`.

```bash
python -m linear_spec.eval.sweep \
  --target "$MODEL" --draft "$DRAFT" --token-rank "$TOKEN_RANK" \
  --workload "qa:short:$PROMPTS" --methods plain linearspec \
  --context-lengths 40960 --concurrency 1 --warmup 1 --output "$RUN/sweep"
```

For an offline CPU check, append `--plan-only` and choose another new output
path. This reads the prompt files and writes only `manifest.json`. Model
arguments are still required for the selected methods, but their paths can
be placeholders. Planning neither opens model files nor starts subprocesses,
connects to a server or checks GPU compatibility. Use `runtime.serve --dry-run`
for the separate checkpoint checks. **A plan is not a measurement.**

## Build a matrix

Each `--workload TASK:LENGTH:FILE` is one independently timed set. Repeat
it for other tasks or length buckets. Keep labels short and non-sensitive:
use letters, digits, `-`, `_` and `.`, starting with a letter or digit.
Use a unique task/length pair for each set. A label such as `8K` is **not** a
request to truncate, pad or select rows. The reports show the actual range of
server-reported input token counts. `--context-lengths` sets server capacities,
not prompt lengths.

For example, prepare two separate [synthetic retrieval](workloads.md#start-without-a-dataset-exact-length-retrieval)
files, using `--lengths 8K` and `--lengths 32K`, each with `--count 8`.
Set `DFLASH` and `DSPARK` to the [converted local baseline directories](inference.md#optional-comparisons).
This one command measures **32 cells**: two workloads × two context limits ×
two client concurrencies × four methods. Each cell has two timed repeats.
These would be local measurements on synthetic inputs, not results from the paper.

```bash
python -m linear_spec.eval.sweep \
  --target "$MODEL" --draft "$DRAFT" --token-rank "$TOKEN_RANK" \
  --dflash-draft "$DFLASH" --dspark-draft "$DSPARK" \
  --workload "retrieval:8K:$RUN/retrieval-8k.jsonl" \
  --workload "retrieval:32K:$RUN/retrieval-32k.jsonl" --synthetic \
  --methods plain dflash dspark linearspec --baseline plain \
  --context-lengths 40960 135168 --concurrency 1 4 --min-running-requests 4 \
  --mem-fraction-static 0.85 --warmup 1 --runs 2 --max-new 1024 \
  --output "$RUN/retrieval-sweep"
```

- `--synthetic` labels **all** workloads in the invocation. It does not
  simulate serving. Keep synthetic and other data in separate sweeps.
- Each method runs once per context/concurrency pair, baseline first; all
  workload files run in command-line order on that server. The default baseline
  is `plain`. To measure relative to a drafter, use e.g. `--baseline dflash`
  and include `dflash` in `--methods`. `stock-dflash` shares `--dflash-draft`.
  `--stub`, `--token-rank`, `--head-backend` and `--memory-efficient` are
  forwarded only to LinearSpec. The memory-efficient path needs the default
  or a prepared dummy stub, not a trained DFlash checkpoint as the stub.
- The server running-request limit is `max(--min-running-requests, concurrency)`.
  Its floor defaults to 1. The paper's main concurrency experiment used a floor
  of 4. Neither this limit nor the client worker count establishes the actual
  scheduled batch size. The example above uses default per-request replay for
  fused drafts. On supported full SM80 hardware, add `--batched` for experimental
  dense 4B draft kernels at server limits 2–32. It does not change `plain`,
  `stock-dflash` or limit-one launches. Check first-use logs as described for
  [LinearSpec](batched_gdn.md) and [the baselines](batched_baselines.md).
  On an [opted-in H100 96 GB](hopper.md), limit the batched sweep to `plain`
  and `linearspec`; fused batched baselines require full SM80.
- Use `--multimodal` for [prepared inline images](multimodal.md). On supported
  4B configurations it can be combined with `--batched`. Choose context and
  memory settings that fit **every** set and
  method. The paper used 40,960 / 0.75 for short text, 135,168 / 0.85 for
  long text and 141,312 / 0.60 for multimodal runs, with exceptions for some
  baseline comparisons. Run separate commands for different memory budgets.

## Inputs and safety checks

Use **`eval-requests.jsonl`**, not `eval-prompts.jsonl`. Each line must contain
one request with exactly one of `text` (the final prompt string) or `input_ids`
(prompt tokens only). Do not include responses or `loss_mask`. For example:

```jsonl
{"id":"qa-1","text":"The first five prime numbers are","max_new":32}
```

For chat, [render the conversations once](training_walkthrough.md#10-benchmark-held-out-requests)
with the target's tokenizer in the training environment. Pass the resulting
`eval-requests.jsonl` to every method. The [standalone client](inference.md#3-measure-served-acceptance-and-speed)
can render `conversations` via `--tokenizer`; `eval.sweep` cannot. The sweep
checks the same format during `--plan-only` and live runs. A diagnostic such as
`qa:short request 2` refers to the second nonblank JSONL request in that workload.

- Use the target's tokenizer revision. For images, supply rendered `text` and
  inline `image_data` with `--multimodal`. Within each file, use distinct requests and unique
  string or integer IDs; omitted IDs default to row indices. Each file needs
  at least as many distinct requests as the largest concurrency. Use `--runs`
  to repeat a workload rather than duplicating rows.
- A row's `max_new` defaults to `--max-new`. Explicit caps must be between 2
  and that limit. Unlike the standalone client, the sweep **rejects** larger
  caps instead of lowering them silently. Every input plus its requested output
  budget must fit the smallest context. Leave headroom for runtime limits.
  The plan can check token IDs exactly; rendered text and expanded image lengths
  are checked from server metadata at measurement time. An unexpected early
  length cap, inconsistent token count, or changed workload aborts the sweep.
- The live runner requires Linux with readable procfs for its own child. It
  chooses a fresh loopback port per launch by default. `--port` selects a fixed
  port; a busy listener is not reused or stopped. The runner checks that the
  launcher owns the listening socket before sending any requests. It waits for
  the SGLang 0.5.21 readiness log line and makes one `/health` check (startup
  budget: `--startup-timeout`, default 900 seconds). Keep INFO logs enabled.
  It rechecks the listener around each run. Shutdown and interruption target
  only the new server's process group. Logs stream to the terminal; treat logs
  and workload files as private.

## Read the results

`manifest.json` records settings, launch order, request counts, effective cap
ranges and an ordered workload digest covering IDs and effective request bodies.
The measured run adds `results.json` and `results.csv` (one aggregate row per
cell) and `results.md` (rounded display table). No prompts, generations, media,
individual request IDs or checkpoint paths are written to the report. Record
model revisions, actual hardware, resolved head and software versions separately.
Use the [saved-generation workflow](paired_runs.md) for per-request inspection,
bootstrap intervals or task scoring.

Each repeat sends `--warmup` copies of the first request before starting the
clock. Measurement includes the full workload in file order, with up to the
requested number of client threads. Rates pool **sums across timed repeats**,
not request rates or rounded table entries. Let `N` be measured requests,
`C` completion tokens, `V` verification rounds, `D` summed first-to-last token
times and `W` the sum of timed workload wall times.

| Field | Interpretation |
| --- | --- |
| `al` | Served acceptance length `C / V`, including each prefill token. Undefined without verification rounds. |
| `decode_tok_s` | `(C − N) / D` at concurrency one, excluding prefill. Undefined under concurrency or without decode time. |
| `throughput_tok_s` | `C / W`, including prefill, queuing and client overhead, excluding startup and warmup. Use this for concurrent load. |
| `mean_ttft_s`, `mean_e2e_s` | Mean request time to first and final tokens, in seconds. |
| `length_finishes`, `single_token` | Counts of outputs reaching the requested length and one-token completions. Both are retained; a single token contributes no decode interval. |
| `matched`, `different` | Exact output token **and** finish-reason comparisons against the corresponding baseline request and repeat. |
| `decode_speedup`, `throughput_speedup`, `al_ratio` | Candidate divided by baseline, at full precision, for that workload, context and concurrency. Not percentages. |

Ratios are blank (`null` in JSON) for baseline rows, undefined metrics and any
cell with a parity difference. Absolute measurements remain visible. Differences
are not a diagnosis: greedy BF16 runs can diverge. `--require-parity` requires at least one method besides the baseline and returns
status 1 **after** publishing the report on differences; otherwise a successful
sweep returns 0. Invalid or incomplete runs do not publish a partial directory.
A sequential sweep is not the paper's four GPU-swapped timing runs, and neither
speed nor exact agreement with a chosen baseline proves task quality.

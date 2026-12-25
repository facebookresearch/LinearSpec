# Compare matched benchmark runs

Use [report.py](../scripts/eval/report.py) to compare **batch-one** streamed runs on the same prompts. It reports decode speed, request time, served acceptance length (AL), and exact output parity together. It reads existing local JSONL files; it does not launch a server, load a model or score task quality.

Use **held-out, prompt-only** `eval-requests.jsonl` for the examples below. [Render conversations once](training_walkthrough.md#10-benchmark-held-out-requests) or use a [workload builder](workloads.md). `eval.paired` does not accept raw `conversations`; the single-server client can render them if given `--tokenizer`. Keep training prompts, response IDs and loss masks out of both inputs.

This paired timing tool is for **batch one**. To exercise the [batched drafter](batched_gdn.md), use the single-server benchmark with overlapping requests or run a [multi-method sweep](sweep.md). To grade task answers on saved outputs, see [task scoring](scoring.md).

## Collect one file per method and run

Use the [serving guide](inference.md) to start each server. Keep the target revision, tokenizer, prompt rendering, generation settings, memory budget, warmups and concurrency fixed. Save each measured run under a new name outside the checkout. For example, with the plain server running:

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/eval-requests.jsonl" \
  --port 30000 --max-new 1024 --warmup 1 --concurrency 1 \
  --save-generations --out "$RUN/plain-1.jsonl"
```

Repeat for each method and run. The example cap is not universal: set it for the workload before collecting results. Use `--save-generations` consistently on **all** sides. It records sensitive completions; keep the input files private. If collecting timing-only runs separately, use [compare.py](../scripts/eval/compare.py) for those runs, not this report. Timing-only files cannot establish output parity. `compare.py` validates any saved request fingerprints and rejects a mix of fingerprinted and unverified rows. With no fingerprints it checks only IDs and prompt token counts, so verify the inputs independently. Both tools sort IDs before bootstrapping.

Record the run order, hardware assignments, model and software revisions, and benchmark settings separately. The paper used four timing runs with GPUs swapped between methods. For a two-GPU comparison, alternate the two assignments and repeat. Supply files in **matched run order**, not grouped by physical GPU. A file's first, second, etc. position on the command line sets its run slot; the JSONL cannot certify the assignment. Do not substitute a different prompt subset or a different baseline job for a missing slot.

## Run two servers side by side

Start two [local servers](inference.md#2-run-a-server-and-generate) with the same target and **one GPU per server**. For this example serve DFlash on port 30000 and LinearSpec on 30001. Build `eval-requests.jsonl` once with the [workload builder](workloads.md) using the same target tokenizer. Use rendered text, token IDs or inline pages, not raw chat messages. Choose a context length that fits the longest prompt **plus** the generation budget.

```bash
python -m linear_spec.eval.paired --servers dflash:30000 linearspec:30001 \
  --prompts "$RUN/eval-requests.jsonl" --output "$RUN/placement-a" \
  --runs 2 --warmup 1 --max-new 1024 --seed 0
```

Stop both servers, swap their GPU assignments, and restart them with the same method on each port. The client never starts servers or changes GPU assignments itself. Run again with a fresh output directory:

```bash
python -m linear_spec.eval.paired --servers dflash:30000 linearspec:30001 \
  --prompts "$RUN/eval-requests.jsonl" --output "$RUN/placement-b" \
  --runs 2 --warmup 1 --max-new 1024 --seed 0
python scripts/eval/report.py \
  --method dflash "$RUN"/placement-{a,b}/dflash-00{0,1}.jsonl \
  --method linearspec "$RUN"/placement-{a,b}/linearspec-00{0,1}.jsonl \
  --draws 2000 --seed 0 --out "$RUN/paired-report.json"
```

The client sends each request to both loopback ports concurrently and waits for both completions before sending the next pair. Each run uses the same shuffled order on both servers (`seed + run index`) and repeats the first requests as warmups. Timings exclude warmups and waiting between pairs. This measures batch-one requests, not independent peak throughput. The client saves generated text and token IDs in per-method files, plus a manifest of method labels, ports, run files and settings. A failed pair does not publish a partial output directory. The method labels are yours to verify, as are server versions, hardware and checkpoint identity.

## Generate the report

Run from the checkout after installation, or set `PYTHONPATH=src`. For a two-way original vs. release comparison:

```bash
python scripts/eval/report.py \
  --baseline "$RUN/original-1.jsonl" "$RUN/original-2.jsonl" \
  --candidate "$RUN/release-1.jsonl" "$RUN/release-2.jsonl" \
  --require-parity --out "$RUN/original-vs-release.json"
```

For named methods, repeat `--method LABEL FILE...`. Each later method is the candidate against **every** earlier method. Put LinearSpec last to see its gains over all three baselines. This Bash example expands four file names per method:

```bash
python scripts/eval/report.py \
  --method plain "$RUN"/plain-{1,2,3,4}.jsonl \
  --method dflash "$RUN"/dflash-{1,2,3,4}.jsonl \
  --method dspark "$RUN"/dspark-{1,2,3,4}.jsonl \
  --method linearspec "$RUN"/linearspec-{1,2,3,4}.jsonl \
  --draws 2000 --seed 0 --out "$RUN/paired.json"
```

Arbitrary labels such as `original` and `release` also work. Do not mix `--method` with the two-way shorthand. The CLI prints JSON and optionally writes the same report to a **new** `--out` file. Reports include method labels but not input paths, request IDs, fingerprints, token IDs or generated text. Use descriptive labels without private data.

- **Exit 0:** valid report. By default differences are reported, not fatal.
- **Exit 1:** `--require-parity` found at least one token or finish difference between methods in corresponding runs. The report is still emitted.
- **Exit 2:** invalid arguments, unreadable or incomparable inputs, or an existing output file. Fix the inputs; there is no legacy fingerprint bypass.

## What is paired

Every method must have the same positive number of distinct run files. Every file must contain the same nonempty set of unique request IDs, with identical `request_sha256` and `prompt_tokens` for each ID across **all** slots. File row order does not matter. The digest covers the effective request, including rendered prompts, inline media and sampling parameters, **not** the checkpoint, server configuration or GPU. Do not relabel repeated copies of one request as independent prompts; duplicate fingerprints under different IDs are rejected.

Each row needs `output_ids` matching `completion_tokens`, a `stop` or `length` finish, and finite positive `ttft_s`, `decode_s` and `e2e_s` consistent with `ttft_s + decode_s`. A one-token response has no measurable decode interval and is rejected. Do not drop a bad row from just one method. If an exclusion is necessary, apply it to every run on both sides and disclose the rule and count. Length-capped completions with measurable decode time are **kept**, not silently filtered.

`verify_ct` must be an integer between zero and `completion_tokens - 1`. `plain` requires zero; `linearspec`, `dflash`, `stock-dflash` and `dspark` require positive counts. Other labels must consistently have either zero or positive counts throughout the method. A zero-only file labeled `original` cannot prove that speculative decoding was enabled.

## Read the estimates

`methods` contains pooled and `by_run` summaries. Let `N` be the number of requests across runs, `C` the total completion tokens, `V` the total verification rounds, `D` the summed decode seconds and `T` the summed request seconds. All ratios use unrounded measurements.

| Field | Meaning |
| --- | --- |
| `decode_tok_s` | `(C − N) / D`. Prefill produces the first token. Decode time runs from the first to the last streamed token. |
| `al` | `C / V`, **including** prefill tokens. `null` without verification rounds. This is served AL, not offline teacher-forced AL. |
| `e2e_s`, `mean_e2e_s` | `T` and `T / N`, including prefill and decode. Summed request times are **not** concurrent throughput or a wall-clock measurement of the whole job. |
| `mean_ttft_s` | Mean time from request submission to the first streamed token. |
| `finish_counts` | Separate counts of natural stops and length caps. |

`comparisons` gives each baseline/candidate pair. Positive percentages favor the candidate:

- `relative_decode_speed_pct` is `100 × (candidate decode_tok_s / baseline decode_tok_s − 1)`, pooling all slots as in `compare.py`. It is not an average of per-request speeds.
- `geomean_relative_decode_speed_pct` first pools prompts **within** each run, then takes the geometric mean of the paired run speed ratios, subtracts one and multiplies by 100. This gives each GPU-swapped slot equal weight. The two estimators can disagree; choose and report the estimator before comparing results.
- `e2e_time_reduction_pct` is `100 × (1 − T_candidate / T_baseline)`, **not** a tokens/s gain. Different output lengths can change this number even at equal decode rates.
- `relative_al_pct` is `100 × (AL_candidate / AL_baseline − 1)` or `null` when either AL is undefined.

`parity.matched` requires identical token IDs **and** the same finish reason. `different` counts request/run pairs, while `prompts_with_differences` counts distinct affected prompts. `first_mismatch_index_counts` is a zero-based histogram: a strict prefix first differs at its length. A finish-only change counts in `finish_only`, not in the token histogram. `finish_mismatches` and `length_mismatches` can overlap with token mismatches. `repeat_parity_vs_first` compares a method's later slots with its first. Inspect warnings and completion lengths before attributing a timing difference to implementation speed. To locate individual divergent requests use [the parity CLI](inference.md#check-greedy-parity) on the corresponding two files.

## Uncertainty and limits

The report uses a paired bootstrap over individual prompts (default: 2,000 draws, seed 0). It sorts IDs, samples the original number of prompts with replacement and uses the **same sampled IDs and multiplicities for every method and every slot**. Each draw recomputes each ratio. `paired_95pct_intervals` uses the sorted values at zero-based indices `floor((draws − 1) × q)` for `q = 0.025, 0.975`, as in `compare.py`. With one prompt the intervals are `null`, even with repeated timings. Use small `--draws` only for smoke tests.

**Repeated videos.** For the [paper's benchmarks](https://arxiv.org/abs/2612.02985), we also computed video-clustered speed intervals for Video-MME with subtitles and the long multimodal pool in the main comparisons, and for pooled speed under the recommended sampling settings. That analysis uses 10,000 draws (seed 0), keeping all prompts for each video together and treating each document prompt as a separate unit. This tool does not group prompts by video. Increasing `--draws` alone does not reproduce those intervals.

These are pointwise intervals conditional on the observed runs and checkpoints. Runs are not resampled as independent prompts. The intervals do not capture retraining, new hardware, or dependence among related prompts, and are not adjusted for multiple comparisons. An interval spanning zero does not establish equivalence. No timing interval establishes output correctness, and a synthetic run does not reproduce the paper's measurements.

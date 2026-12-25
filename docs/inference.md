# Local inference and evaluation

## LinearSpec serving hardware

The model columns show how `--head-backend auto` selects a head **without** `--batched`. `torch` is the experimental PyTorch CUDA head, not CPU execution.

| GPU and configuration | 2B | 4B | 9B | `--batched` |
| --- | --- | --- | --- | --- |
| Full A100 (SM80, 108 SMs) | `persistent` | `persistent` | `persistent` | 4B only |
| [Full H100 96 GB](hopper.md) (SM90, 132 SMs) with `LINEAR_SPEC_EXPERIMENTAL_SM90=1` | `torch` | `persistent` | `torch` | LinearSpec 4B only |
| H100 without opt-in, or other NVIDIA GPUs with native BF16 | `torch` | `torch` | `torch` | Not supported |
| CPU or GPU without native BF16 | Not supported | Not supported | Not supported | Not supported |

Explicit `persistent` rejects 2B and 9B on H100 before loading weights. Only LinearSpec 4B was tested on H100 with text and images. The [fused batched DFlash and DSpark workers](batched_baselines.md) require full SM80.

For `--method linearspec`, the launcher checks both the target configuration and the first visible GPU before starting SGLang. Automatic selection does not guarantee that your weights and context will fit.

`--dry-run` checks files and flags without querying CUDA. It leaves per-request `auto` unresolved. `--batched` requires the persistent head and a supported 4B configuration; it never falls back to `torch`.

- `--head-backend persistent` requires full SM80 unless you opt in to the 4B H100 path. The paper used an A100 80 GB. The CUDA pointer kernel is compiled for the selected architecture and launches one cooperative block per SM.
- `--head-backend torch` keeps the paged KV and recurrent-state path but runs the sequential head with PyTorch operations. It avoids building the persistent extension and disables the drafter's CUDA graphs. It still needs SGLang, FlashInfer, Triton and a token ranking. The PyTorch head does not use the persistent head's quantization, so proposals and acceptance can differ. Use this path to test compatibility, not to reproduce the paper's speedups.

H100 2B/9B, other H100 configurations, RTX 4090/5090 and partitioned GPUs have not been validated. Kernel support and available memory vary. The worker does not support tensor parallelism or CPU serving.

For portable text-only generation, run `python -m linear_spec.runtime.reference` in the **training environment**; see the [reference CLI](reference.md). It does not need a token ranking, stub or server. It is a separate command, not an automatic fallback from `runtime.serve` or a substitute for fused throughput measurements. The configuration checks below work without a GPU.

Use the [separate environments](setup.md). For serving, the reference stack is Linux, Python 3.12, PyTorch 2.13.0 with CUDA 13.0, Triton 3.7.1, FlashInfer 0.6.18, Transformers 5.12.1, SGLang **0.5.21** and sglang-kernel 0.4.7. For the persistent head you also need a CUDA toolkit with `nvcc`, a compatible C++ compiler, Ninja and writable local build caches. Its first launch builds the pointer extension and captures CUDA graphs. The experimental head uses PyTorch for the vocabulary projection and pointer loop. It does not bypass the other serving dependencies. Serving reads safetensors directly. **Speculators is not needed for SGLang**; use it in the training environment for training, reference generation and offline draft evaluation.

This is a code-only release. Supply your own local Qwen3.5 target, tokenizer, trained draft directories and inputs. No checkpoints, token rankings, responses, media or benchmark assets are included. Use trusted local files and put all outputs outside the checkout. Commands below run from the repository root after installation.

## 1. Prepare serving inputs

**Using the [Quick Start](../README.md#quick-start) draft?** Follow the [benchmark for Qwen3.5-2B](sweep.md#benchmark-the-quick-start-draft) to compare your `short/` draft with plain decoding. The example below uses a 4B target and a `long/` draft instead.

Use the target that produced your [training checkpoint](training.md). The LinearSpec `tc20` path for 2B continues layers 20–23 and reads KV from 19 and 23. The `tc28` paths for 4B and 9B continue layers 28–31 and read KV from 27 and 31. All use the rank-256 entry projection, three GDN copies, an attention copy and the learned bigram pointer. The 2B kernel uses 16 V heads and grouped copy attention (four lag heads over two KV heads); 4B and 9B use 32 V heads and four KV heads. The 9B vocabulary projection need not be tied to the embedding.

```bash
export MODEL=/path/to/local/Qwen3.5-4B
export RUN=/path/to/local/run
export DRAFT="$RUN/long"                 # use short/ for a smoke test, mm/ for images
export TOKEN_RANK="$RUN/token-rank.safetensors"

python -m linear_spec.runtime.prepare rank \
  --target "$MODEL" --captures "$RUN/captures" --out "$TOKEN_RANK"
```

- **Rank:** use [training captures](data.md), not evaluation prompts. Supervised token counts determine the ordering, with smaller ids first on ties. You may instead supply a safetensors file with `token_rank`, a 1-D int32 or int64 tensor whose first 65,536 entries are distinct in-vocabulary ids. LinearSpec quantizes those bias rows to FP8 with per-row scales. The base LM head still scores the full vocabulary.
- **Storage:** LinearSpec and DSpark drafts require one `model.safetensors` plus `config.json`. The target and standard DFlash loader can use a local safetensors index with its shards. Use the original training directories for offline AL.

**LinearSpec needs no trained DFlash checkpoint.** SGLang initializes a DFLASH runner and its pools even though the overlay uses the trained LinearSpec draft for proposals. By default the launcher creates a temporary, one-layer DFLASH config and passes `--speculative-draft-load-format dummy` to SGLang 0.5.21. Only the unused runner gets random weights. The target and `--draft` still use your real local weights. The config stays available to spawned workers until the server exits.

To inspect or reuse that config, write it to a **new** directory and add `--stub "$STUB"` to the LinearSpec commands below:

```bash
export STUB="$RUN/linearspec-stub"
python -m linear_spec.runtime.prepare stub --target "$MODEL" --out "$STUB"
```

Keep this directory unchanged: it contains only `config.json`, not a trained model. The launcher checks it against the target and rejects it as a baseline. `--stub` also accepts a compatible local SGLang DFlash checkpoint (16 slots, matching target width, vocabulary and depth); that path uses the ordinary weight loader. LinearSpec rejects a stub containing `mask_embedding.pt` because the baseline loader could otherwise change the target's embedding table.

## 2. Run a server and generate

In the serving environment, check the local configuration with `--dry-run` first. This does not start SGLang, check CUDA or write a stub. The printed `<temporary-stub>` stands for the directory created at launch. Remove the flag to serve on loopback:

```bash
python -m linear_spec.runtime.serve --method linearspec --target "$MODEL" \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK" --port 30000 --dry-run

python -m linear_spec.runtime.serve --method linearspec --target "$MODEL" \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK" --port 30000
```

In a second terminal, use a raw text prefix or a prompt already rendered by the target's chat template:

```bash
python -m linear_spec.eval.benchmark --port 30000 \
  --prompt 'The first five prime numbers are' --max-new 32
```

### Optional comparisons

Only the DFlash and DSpark baselines need separately trained checkpoints. Convert the ones you intend to run:

```bash
python -m linear_spec.runtime.prepare baseline \
  --target "$MODEL" --checkpoint "$RUN/dflash" --out "$RUN/dflash-serve"
python -m linear_spec.runtime.prepare baseline \
  --target "$MODEL" --checkpoint "$RUN/dspark" --out "$RUN/dspark-serve"
```

`prepare baseline` copies `model.safetensors` unchanged to a new directory and writes an SGLang DFLASH `config.json`. Training captures decoder **inputs**; SGLang names the corresponding layer **outputs**, so the conversion subtracts one from each capture id. Use a vanilla DSpark checkpoint with two `markov.markov_w{1,2}.weight` tables of shape `[vocab_size, 256]`. This is the fused DSpark chain in the DFLASH worker, not SGLang's native DSPARK format.

For matched comparisons stop the previous server, then launch **one** of these methods with the same target and serving settings:

```bash
python -m linear_spec.runtime.serve --method plain --target "$MODEL"
python -m linear_spec.runtime.serve --method dflash --target "$MODEL" --draft "$RUN/dflash-serve"
python -m linear_spec.runtime.serve --method dspark --target "$MODEL" --draft "$RUN/dspark-serve"
python -m linear_spec.runtime.serve --method stock-dflash --target "$MODEL" --draft "$RUN/dflash-serve"
```

`plain` is autoregressive decoding. `dflash` uses fused paged attention and the full greedy head. `dspark` adds a sequential vanilla Markov head, considering the top 256 base logits and the latest 256 context ids per step, deduplicated. `stock-dflash` leaves the draft forward unchanged. The paper's main DSpark comparisons used 2B and 4B. **The 65,536-token frequency subset applies to LinearSpec, not the fused DSpark candidate chain.** DSpark keeps the full-vocabulary BF16 Markov matrices and indexes the rows for the dynamic candidates. No token ranking is passed to DSpark. This release focuses on greedy chains: slot zero is the anchor and slots 1–15 are proposals. Tree verification and stochastic sampling experiments are not implemented.

## 3. Measure served acceptance and speed

The commands here use **`eval.benchmark`**, the client for an already running server. The [multi-method sweep](sweep.md#inputs-and-safety-checks) starts its own servers and takes only rendered `text` or prompt-only `input_ids`. For the sweep, [render chat conversations first](training_walkthrough.md#10-benchmark-held-out-requests).

Start with a [workload builder](workloads.md) for local text, exact-length synthetic retrieval or page images. For a two-GPU experiment, the [paired client and report](paired_runs.md) measure the same requests on two loopback servers and compare repeated runs. The single-server command below also works with your own prompts.

Use a local JSONL file containing one prompt per line. Each row takes a unique `id` and **one** of `text` (already rendered), `input_ids` (prompt only), or `conversations` in the [prompt preparation](data.md) format. Supply `--tokenizer "$MODEL"` for conversations; `--thinking` enables thinking in the template. A row's optional `max_new` can lower the command-line limit. Do not feed sequences with generated answers or loss masks to the benchmark.

```bash
python -m linear_spec.eval.benchmark --prompts "$RUN/eval-requests.jsonl" \
  --port 30000 --warmup 1 --max-new 4096 \
  --out "$RUN/linearspec-timing.jsonl"
```

Here `eval-requests.jsonl` contains [rendered held-out requests](training_walkthrough.md#10-benchmark-held-out-requests). For `eval-prompts.jsonl` with `conversations`, change the path and add `--tokenizer "$MODEL"` to this single-server command. The paired client requires rendered requests. Never reuse the data wrapper's `prompts.jsonl`: those are training prompts.

The client sends greedy streaming `/generate` requests only to `127.0.0.1`. Warmups repeat the first prompt and are excluded. `--out` is a new per-request metrics file; add `--save-generations` to include text and token ids for local comparison with plain decoding. The printed summary reports ratios of sums, not averages of request-level rates:

| Metric | Calculation |
| --- | --- |
| Served AL | All completion tokens, **including** the prefill token, divided by total `spec_verify_ct`. `null` without verification rounds. |
| `decode_tok_s` | Sum of completion tokens **after** each first token divided by summed first-to-last streamed token times. This is the batch-one decode metric. |
| `throughput_tok_s` | All completion tokens divided by measured wall time, including prefill, queuing and client overhead. Use this rate for concurrent requests. |
| `mean_ttft_s` | Mean time from request submission to the first streamed token. |

For concurrency, increase server `--max-running-requests` and client `--concurrency` together. By default, drafting runs per request. The persistent head can replay a draft graph; the PyTorch head runs without one. On full SM80 (108 SMs), or an [opted-in H100 96 GB](hopper.md) for LinearSpec only, add `--batched --max-running-requests 4` on the server for the experimental dense 4B kernels (also add `--multimodal` for [image prompts](batched_mm.md)); send at least four distinct requests with `--concurrency 4`. Check the first live batched-draft log message, not just graph capture. See [LinearSpec](batched_gdn.md) and the [fused baselines](batched_baselines.md) for limits. The scheduler can form smaller batches. Report wall-clock throughput, not batch-one decode speed, under concurrent load.

For a [matrix of context limits, methods and client counts](sweep.md), start from prepared local prompts. The optional [LinearSpec memory policy](memory_policy.md) shares vocabulary tensors and avoids allocating the unused stub KV pool. Keep that flag fixed across comparable runs. Run the [GPU checks](gpu_checks.md) before interpreting performance.

For repeated runs at batch size 1, use the same request IDs and matching input lengths across methods and runs. Supply one file per run after each flag. The paired bootstrap resamples requests jointly across methods and runs. It does not group requests by video. See [uncertainty and limits](paired_runs.md#uncertainty-and-limits) for prompts from the same video.

```bash
python scripts/eval/compare.py --baseline "$RUN/dflash-timing.jsonl" \
  --candidate "$RUN/linearspec-timing.jsonl" --draws 2000 --seed 0
```

Create `dflash-timing.jsonl` by repeating the same benchmark against the DFlash server with a fresh `--out` path. These timing-only files lack output token IDs; for parity, use the separate runs below.

The paper used four GPU-swapped timing runs, BF16 weights/KV, FP32 recurrent state, FlashInfer, CUDA graphs, a disabled prefix cache and chunked prefill of 8,192 tokens. [Table 10](https://arxiv.org/pdf/2612.02985#page=20) lists the default settings: `--context-length 40960 --mem-fraction-static 0.75` for short text, `135168` and `0.85` for long text and agent workloads, and `141312` and `0.60` for multimodal inputs.

**Exception: Qwen3.5-4B at batch size 1.** For comparisons with DSpark on short text, long text and agent workloads, both drafters used `--mem-fraction-static 0.50`. The context lengths stayed the same. Size the pools for your hardware and keep the memory fraction matched across methods. A single run with a different prompt distribution or training set does not reproduce the paper's numbers.

For multimodal checkpoints add `--multimodal` to the server. LinearSpec applies the request's M-RoPE offset to draft positions and to the inverse rotation of lift keys, not to KV page indices. A new prefill (zero prefix length) starts with a clean offset even if the request ID is reused. An explicit offset, including zero, replaces the old one. Later prefill chunks and decode steps without fresh metadata keep the request's last offset. DFlash-based drafts use 1-D positions.

For images, supply a nonempty `image_data` list in prompt order alongside `text` or `conversations`, not `input_ids`. After chat-template rendering, the client requires one `<|image_pad|>` token per image, normally written as `<|vision_start|><|image_pad|><|vision_end|>`. Missing or extra placeholders are rejected, including placeholders without `image_data`. Each entry must be a `data:image/png;base64,` or `data:image/jpeg;base64,` URL followed by valid Base64 without whitespace. The client checks the decoded file signature against the declared type before sending; it does not decode pixels or verify the entire file. Prepare images and the chat template locally. The CLI does not ingest videos, extract frames, or reconstruct the long-video benchmark.

### Check greedy parity

Run the benchmark once per server with the **same** prompts, local target revision, tokenizer, template, token limit and decoding settings. Add `--save-generations` to both invocations. Use `--out "$RUN/plain.jsonl"` and `--out "$RUN/linearspec.jsonl"`, respectively, as in the [walkthrough](training_walkthrough.md#10-benchmark-held-out-requests). If you have both files already, run only the comparison. These files contain model responses; keep them outside the repository.

```bash
python -m linear_spec.eval.parity --baseline "$RUN/plain.jsonl" \
  --candidate "$RUN/linearspec.jsonl"
```

The comparator pairs unique request IDs, checks fingerprints of the rendered requests (including media and sampling parameters), and compares every output token and finish reason. A fingerprint does not identify the model revision or runtime. Exit codes: 0 for exact parity, 1 for differences, 2 for invalid or incomparable inputs. Only use `--allow-legacy` if both files predate fingerprints and you independently checked the prompts. `first_mismatch_index` is zero-based; `null` with different stop reasons means the token IDs match.

For a mismatch, replay the request alone and after another request. Compare the target's top two log probabilities at the first differing token before attributing a change to the draft. In a short 4B image example, plain decoding and block verification ranked the same two candidates in opposite order at output token 5. The gap was 0.125 in both paths. Stock DFlash and LinearSpec agreed, even with a five-token limit. This identifies a difference in target scores, not a specific numerical cause. A speed comparison is not a correctness check.

## 4. Offline AL on held-out captures

In the **training environment**, create [labeled captures](data.md) on a disjoint evaluation split with the ids for the draft family. Each document must contain `token_ids`, `loss_mask`, `target_ids` and `aux_hidden_states` of shape `[T, L, H]` with `capture_ids` metadata. The evaluator selects layers in the checkpoint's order. For an estimate of greedy decoding, use greedy target responses; teacher forcing on unrelated continuations is a different diagnostic.

```bash
python -m linear_spec.eval.evaluate --checkpoint "$DRAFT" --verifier "$MODEL" \
  --data "$RUN/eval-captures" --anchors 64 --out "$RUN/offline-anchors.jsonl"
```

`--anchors` bounds the number of blocks per forward, not the number evaluated. The evaluator visits every supervised anchor before the last 16 tokens. At slot `j > 0`, it compares the draft with `target_ids[a+j-1]`. The first mismatch or masked slot ends acceptance. `anchors` summarizes all blocks; `greedy.all.al` pools the walk that advances each anchor by `1 + leading matches` (bonus included). This full-logit, teacher-forced estimate is not the served metric: it uses no persistent FP8 subset or DSpark candidate pruning, and ignores prefill and truncated tails. Use `--device cpu` only for tiny test models.

## Implementation and attribution

`linear_spec.runtime.serve` installs process-local import hooks in its launcher and spawned workers. Importing the package does not patch an installation. The drafter reads committed target state, convolution histories and paged KV. The target overwrites the proposed block's temporary KV rows during verification and commits only the accepted prefix and bonus according to SGLang's own protocol.

The target verification, acceptance and state-commit section of `LinearSpecGDNWorker.forward_batch_generation` in [runtime/sglang_gdn.py](../src/linear_spec/runtime/sglang_gdn.py) adapts **SGLang 0.5.21 `sglang/srt/speculative/dflash_worker_v2.py`**. The multimodal position hook in [runtime/multimodal.py](../src/linear_spec/runtime/multimodal.py) adapts `sglang/srt/model_executor/forward_batch_info.py`. These SGLang portions are separately licensed under [Apache-2.0](../licenses/Apache-2.0.txt); see [third-party notices](../THIRD_PARTY_NOTICES.md).

For offline synthetic tests, run `OMP_NUM_THREADS=1 python -m unittest discover -s tests/runtime` in an environment with PyTorch, Triton and safetensors. They check the CPU-side contracts, not CUDA execution or speed.

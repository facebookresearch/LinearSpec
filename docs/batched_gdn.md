# Batched LinearSpec drafting

`--batched` runs one LinearSpec draft pass for all live decode requests. Without it, raising `--max-running-requests` still allows concurrent serving, but the drafter replays its single-request pass once per request. The flag does not change how the target verifies proposals or commits accepted tokens.

## Run a text server

Use the [serving environment and local checkpoints](inference.md). Set `MODEL` to the local Qwen3.5-4B directory, `DRAFT` to its trained LinearSpec checkpoint and `TOKEN_RANK` to the response-token ranking. In the example, up to four requests can share a draft pass.

```bash
python -m linear_spec.runtime.serve --method linearspec --batched \
  --max-running-requests 4 --context-length 40960 \
  --target "$MODEL" --draft "$DRAFT" --token-rank "$TOKEN_RANK" --dry-run
```

Remove `--dry-run` to launch. The dry run checks configuration, not available GPU memory or kernel compilation. First startup builds two CUDA extensions and captures graphs. In another terminal, send multiple overlapping requests from a [local text workload](workloads.md):

```bash
python -m linear_spec.eval.benchmark --port 30000 --concurrency 4 \
  --prompts "$RUN/eval-requests.jsonl" --max-new 256 \
  --out "$RUN/batched-4.jsonl"
```

Look for **`LinearSpec batched draft executed: batch=… bucket=… graph=…`** in the worker log. It appears once, after the first live multi-request draft launch, not during warmup. A graph capture message alone does not prove that the scheduler formed a multi-request decode batch. Compare `throughput_tok_s` at equal concurrency and with identical requests; do not interpret it as single-request decode speed.

## Supported configuration

- One full A100 (SM80, 108 SMs) or an [opted-in H100 96 GB](hopper.md), BF16 weights and KV, FP32 recurrent state, SGLang 0.5.21, FlashInfer, greedy decoding. Use `--head-backend auto` or `persistent`; the batched launcher requires `persistent`. The PyTorch head and tensor parallelism are not supported here. For images use [batched multimodal serving](batched_mm.md). [Vocabulary sharing and stub-pool removal](memory_policy.md) are separate, opt-in choices via `--memory-efficient`.
- Dense Qwen3.5-4B only: hidden width 2,560, 32 layers, vocabulary 248,320. The causal attention copy uses 16 query heads, four KV heads, four top-8 lag heads, head dimension 256 and 64 rotary dimensions. The learned bigram pointer and the 65,536-token bias subset are required.
- Context length 17–141,312. Each decode row needs a nonempty committed prefix and 16 distinct reserved verification slots. The last slot of each reservation must fit in the request table. Pool capacity and graph memory can limit the number of long requests well before the configured maximum. Lower the concurrency or context length if the server runs out of memory.
- `--max-running-requests` is 2–32. The launcher rounds **only the graph capacity** up to 2, 4, 8, 16 or 32. A live batch of one still uses the original persistent loop. Larger batches use the smallest fitting graph bucket. With graphs disabled the same kernels run eagerly, not as sequential replays. Invalid configurations and over-cap batches fail rather than switching algorithms.

## Execution and numerical checks

The entry lift gathers the anchor embedding, inverse-rotated keys and values at the last committed position of layers 27 and 31, and the last convolution rows for layers 28–30. The three GDN copies read each request's convolution history and recurrent state in place. Layer 31 uses each request's own split-KV plan and writes draft KV only to that request's verification slots. Padding has no attention splits or KV writes, and its outputs are discarded. Target verification overwrites the temporary rows before commit.

Each request owns 16 contiguous rows, including its anchor. The final normalization shifts by one row **within** that block. The head starts from the committed layer-30 state, updates private FP32 scratch for 15 steps and scores up to eight requests per matrix instruction. A second CUDA stream searches each request's own history for repeated bigrams and computes successor features. It rejoins the main stream before the gate and token selection on every step. No draft state is committed to the target's recurrent pool.

The serving configuration uses stacked lift and head projections, Triton projection kernels below 128 block rows, and cuBLAS from 128 rows onward. Their rounding can differ from per-request projections. Exact proposal equality to a single-request replay is therefore **not** a production invariant. For a fixed batch shape and identical inputs, compare eager runs with graph replay, permute requests together with their pool indices, and check that committed KV and recurrent states are unchanged. For end-to-end checks, compare the [verified output tokens](inference.md#check-greedy-parity) separately from draft acceptance and throughput.

The pointer shares the original persistent head's FP16 scaling. The scale is based on the recurrent output projection, before the pointer adds its value correction. It does not guarantee that an arbitrary checkpoint's corrected values fit in FP16. For a new or modified checkpoint, compare against the `torch` head at batch one before measuring speed. If the fast head is unstable, omit `--batched` and use the `torch` head.

SGLang 0.5.21 keeps the request's pool row across prefill chunks. Token histories rely on that behavior and reset at a new zero-length prefix. A failed GPU pool check indicates invalid engine state, not a recoverable request error; restart the worker. This option does not remove SGLang's initialization runner or change the target's pool allocation policy. A matching draft algorithm alone does not reproduce a particular server's memory capacity or throughput.

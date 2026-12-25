# Batched fused DFlash and DSpark

Use `--batched` for the **fused** `dflash` and `dspark` draft forwards. This path targets greedy Qwen3.5-4B text and [image-conditioned serving](batched_mm.md) on one full A100 (SM80, 108 SMs) with the six-layer, 9,216-wide feed-forward baseline recipe. It is not `stock-dflash` or SGLang's native DSPARK implementation. The launcher defaults to one running request.

Prepare the local target and converted baseline directories as in [Local inference](inference.md#optional-comparisons). Start one server at a time in the serving environment:

```bash
python -m linear_spec.runtime.serve --method dflash --target "$MODEL" \
  --draft "$RUN/dflash-serve" --batched --max-running-requests 4

python -m linear_spec.runtime.serve --method dspark --target "$MODEL" \
  --draft "$RUN/dspark-serve" --batched --max-running-requests 4
```

Send overlapping greedy requests, for example with `--concurrency 4` on the [benchmark client](inference.md#3-measure-served-acceptance-and-speed). Concurrency is not the actual draft batch size. Check the worker's first-use INFO message, for example `LinearSpec fused DFlash: first batched draft B=3 cap=4 mode=cuda_graph`. This is logged once per worker after dispatching a multi-request draft, not during graph capture. It does not establish correctness or throughput.

## Execution contract

- The launcher enables the worker with `LINEAR_SPEC_BATCHED=1` and rounds the requested maximum **up** to a `LINEAR_SPEC_BATCH_MAX` of 2, 4, 8, 16 or 32. This is a buffer and graph capacity, not padding: an actual batch of three runs as three. Setting the capacity alone does not enable batching. Without `--batched`, concurrent requests keep the original per-request replay, logged as `serial batch-one replay` on first use. With `--batched`, a draft above capacity raises an error; there is no serial fallback for a multi-request batch.
- Batch one keeps the original fused step. With CUDA graphs enabled, the worker captures one graph for each size from two through the cap in a shared pool. Without graphs, it runs the same batched kernels eagerly. A larger cap increases startup work and memory requirements.
- Both methods use a 16-token block, the full LM head, unsplit QKV projection and a non-compact draft KV cache. Each request reads its own page-table row and uses its own sequence length plus positions 0–15. The worker leaves committed KV appends and target verification to SGLang.
- **DFlash** returns the full-vocabulary argmax at slots 1–15. **DSpark** uses each slot's top 256 base logits and 256 recent token IDs including the anchor. It deduplicates candidates within that request and slot, then scores the greedy chain using the two rank-256 Markov tables. Chain steps are sequential across positions, parallel across requests. Neither method returns the anchor as a proposal.

## Checks

From the repository root, run `python -m pytest tests/runtime/test_batched_baselines.py` with PyTorch, Triton and safetensors installed. The CPU tests exercise dispatch, graph selection with mocks, request reordering, partial commits and candidate construction. They do not execute CUDA. For a GPU regression, compare each request's draft tokens against its own batch-one run with the same weights, page mapping, sequence length and committed history. Reorder the batch and change just one request; check that the other requests' proposals stay unchanged. Check final greedy outputs separately against the same target and prompts before interpreting timings.

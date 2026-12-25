<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Batched drafting with image prompts

Use **both** `--batched` and `--multimodal` with a local Qwen3.5-4B vision-language target, its processor and a matching trained draft. Image and text requests can share a decode batch. SGLang runs the vision encoder and target prefill; the draft proposes text after the prompt. The last committed token must already be on the text part of the sequence. The [image prompt builder](multimodal.md) includes that text suffix.

## Run a comparison

Follow [Local inference](inference.md) to prepare the serving environment and checkpoints. Use SGLang 0.5.21, one full A100 (SM80, 108 SMs), FlashInfer and greedy decoding. Only the LinearSpec path also supports the [H100 96 GB opt-in](hopper.md). The launcher uses BF16, disables the prefix cache and sets a prefill chunk size of 8,192. Set `MODEL`, `DRAFT`, `TOKEN_RANK` and `RUN` as in the inference guide. Start **one** server at a time:

```bash
common=(--target "$MODEL" --multimodal --batched --max-running-requests 4 \
        --context-length 40960 --mem-fraction-static 0.60)

python -m linear_spec.runtime.serve "${common[@]}" --method linearspec \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK"

python -m linear_spec.runtime.serve "${common[@]}" --method dflash \
  --draft "$RUN/dflash-serve"

python -m linear_spec.runtime.serve "${common[@]}" --method dspark \
  --draft "$RUN/dspark-serve"
```

Add `--dry-run` to check the launch arguments without starting a server. The supported methods are [LinearSpec with the persistent pointer head](batched_gdn.md) and the [six-layer fused DFlash and DSpark baselines](batched_baselines.md), not the stock worker. The request limit is 2–32 and the context length is 17–141,312. Budget for expanded visual tokens, the completion and the verification block. The paper's long multimodal sweep used context length 141,312, static memory fraction 0.60 and up to eight concurrent clients. The scheduler may admit fewer requests than the limit.

In a second terminal, use several [local image requests](multimodal.md#generate-synthetic-workloads). Use a different output path for each run:

```bash
python -m linear_spec.eval.benchmark --port 30000 --concurrency 4 \
  --prompts "$RUN/documents.jsonl" --max-new 128 --save-generations \
  --out "$RUN/linearspec-batched-images.jsonl"
```

Check the worker log for `batched draft executed` or `first batched draft` with a live batch larger than one. Graph capture alone does not establish that requests shared a draft pass. Compare [verified greedy token sequences](inference.md#check-greedy-parity) against the same target with `--method plain --multimodal` and no `--batched`. Check acceptance and throughput separately. Omitting `--batched` on a speculative server preserves per-request execution.

## Rotary positions versus cache addresses

For each live request, let `T` be its committed **physical** length, `d` its signed M-RoPE offset and `j` a slot from 0 to 15. A text-only row has `d = 0`. The target has already rotated visual keys at their distinct temporal, height and width coordinates. On the text suffix the three coordinates coincide, so a scalar per request is sufficient **only there**.

| Operation | Coordinate or address |
| --- | --- |
| LinearSpec lift, layers 27 and 31 | Read physical `T - 1`; undo key rotation at `T - 1 + d`. Values are not rotated. |
| LinearSpec attention, layer 31 | Rotate block queries and keys at `T + j + d` and the lag query at `T + d`. |
| DFlash and DSpark draft | Rotate at `T + j`, including after an image prompt. |
| Target verification, all methods | Apply `d` once to the physical block positions on all three axes. |
| Page lookup, causal bounds, split selection, pointer and candidate histories | Use physical lengths, slots and request rows. Never add `d`. |

For example, if `T = 100` and `d = -24`, the lift reads slot 99 but undoes rotation at 75. LinearSpec and the target rotate the block at 76–91. The two baseline drafts rotate it at 100–115, consistent with their own 1-D draft KV. Their batched embedding kernel already takes one position per flattened token and the paged attention kernel addresses each request separately. Applying the target offset there would mismatch the prefix keys. Neither the baseline attention kernels nor the GDN pointer head needs a second rotary path.

LinearSpec stages one delta per live request in the same transfer as the attention controls. A missing vector, wrong count, non-integer offset or negative lift coordinate is invalid. Buckets copy the first live row's inputs, including its offset, into padding, but set the padding's validity and attention split count to zero. Padded rows never write verification KV and their outputs are discarded. The fused baselines use exact batch sizes without padding. A live batch of one uses each method's original single-request kernel.

Out-of-vocabulary media placeholders become zero **only in the private token histories** used by the pointer and DSpark. The target receives the original prompt. DSpark snapshots the IDs before target prefill and checks their range before converting to 32 bits. A new prompt resets its row; later chunks extend it. The bonus token and draft masks must already be in the vocabulary.

## CPU regression check

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1 \
  OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' python -m pytest -p no:cacheprovider -q \
  tests/runtime/test_batched_mm.py tests/runtime/test_batched_gdn.py \
  tests/runtime/test_batched_baselines.py tests/runtime/test_multimodal.py
```

With Triton installed, the interpreter checks the inverse lift and compares batched rotary preparation, KV writes and baseline paged attention with single-request computations. The dispatch tests also cover request reordering, mixed offsets, padding, reused buffers, multi-request to single-request transitions and chunked histories. These tests do not execute CUDA graphs, the persistent CUDA head or a live server.

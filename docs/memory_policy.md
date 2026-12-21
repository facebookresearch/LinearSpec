<!-- Copyright (c) Meta Platforms, Inc. and affiliates. -->

# Share the target vocabulary and skip the stub KV pool

`--memory-efficient` is optional and applies only to `--method linearspec` on
one GPU with SGLang **0.5.21**. It changes what stays allocated, not which
weights, tokens or states the drafter reads. Omit the flag to keep the default
allocation policy. This is separate from the [offline memory ablations](ablations.md).

## Launch

Use the [serving environment](setup.md) and the local `MODEL`, `DRAFT`,
`TOKEN_RANK` and `RUN` paths from [local inference](inference.md). Start with:

```bash
python -m linear_spec.runtime.serve --method linearspec --target "$MODEL" \
  --draft "$DRAFT" --token-rank "$TOKEN_RANK" --memory-efficient --dry-run
```

The launcher sets `LINEAR_SPEC_MEMORY_EFFICIENT=1` for the worker processes
(`0` without the flag), not an extra SGLang argument. The launch plan still
uses `--speculative-draft-load-format dummy`. Use the default temporary stub
or a config-only directory from `runtime.prepare stub`. A trained DFlash
checkpoint as `--stub` is supported only with the policy **off**.

Remove `--dry-run` to start the server. A dry run checks local inputs, not the
loaded tensors, GPU, pool allocation or generation. An incompatible worker
stops startup instead of silently switching to a different memory policy.

## What changes at startup

- **Vocabulary.** After loading the draft but before sizing KV, the worker
  compares the anchor embedding and verifier LM head to the corresponding
  target tensors, bit for bit. Both must be full, contiguous, aligned BF16
  matrices of the expected shape on the same device. A mismatch in either
  rejects both aliases. Frozen draft parameters and the cached projection in
  `LiftPass` then point to the target storage. Tied weights can share one
  table; untied heads remain distinct. The final norm, learned pointer,
  token subset and trained layers are not replaced. This saves resident
  memory, **not** the initial cost of loading both copies for comparison.
- **Stub.** SGLang still constructs the one-layer dummy DFLASH runner for
  initialization. LinearSpec never forwards it or appends draft KV. The
  worker removes its layer count and per-token cost from the target's KV
  budget and skips the stub's KV pool, attention backend and CUDA graphs.
  Cache management and post-capture resizing see no draft KV sidecar.
  The target still owns the request table, KV allocator, verification block
  and recurrent state. The real LinearSpec drafter attaches to those pools
  and follows the same graph policy as before. Verification, acceptance and
  the target's GDN commit are unchanged; missing commit support is an error.

Use fixed, fully loaded target weights. Do not use sharding, quantized weights,
LoRA, overlapping weight loading, live weight replacement or a draft window.
The [usual head and batching restrictions](inference.md) still apply.

## Check that it ran

1. Look for **both** startup messages below, then wait for the server to be
   ready and issue a generation request. A `DFLASH draft runner ready` line
   alone only confirms construction of the stub.

   ```text
   LinearSpec memory policy: vocab_alias_bytes=... cuda_allocated_drop_bytes=... previous_stub_bytes_per_token=...
   LinearSpec memory policy active: stub_kv_pool=off stub_backend=off stub_graphs=off target_commit=on
   ```

   `vocab_alias_bytes` counts distinct draft table payloads replaced, not
   allocator savings. One BF16 table costs `2 × vocab_size × hidden_size`
   bytes. `cuda_allocated_drop_bytes` is the change in live PyTorch CUDA
   allocations around aliasing, before KV sizing. The last field is the old
   stub budget per token (normally 512 bytes: K and V, one head, 128 BF16
   values each; `None` means SGLang used layer-count accounting). The second
   message follows the pointer and stub checks, **before** LinearSpec capture.
2. Run once without the flag and once with it, restarting on the same idle
   GPU. Hold model revisions, head, prompts, request limit, context length and
   `--mem-fraction-static` fixed. Compare the final `max_total_num_tokens`
   in the SGLang logs. Freed memory can become extra target KV capacity,
   so total device usage need not fall. A capacity cap can also hide gains.
3. Save greedy completions with the [benchmark client](inference.md#check-greedy-parity)
   using `--save-generations` and a fresh `--out` for each run. Check output
   token IDs and finish reasons before comparing speed or acceptance:

   ```bash
   python -m linear_spec.eval.parity --baseline "$RUN/default.jsonl" \
     --candidate "$RUN/efficient.jsonl"
   ```

## Read-only GPU preflight and H100 limits

Run `python -m linear_spec.doctor serve` in the serving environment to inspect
package versions, tool availability, compute capability, SM count and BF16
support without starting the server or compiling the head. It should **reject**
an H100 for the persistent path. `python -m linear_spec.doctor serve-torch`
checks prerequisites for the existing experimental, non-batched PyTorch head;
it does not establish end-to-end compatibility or performance.

For an existing local extension, this optional check lists its native code
without importing it or executing kernels. Set `EXT` to that specific shared
library. It uses `cuobjdump` from the CUDA toolkit, not a Python dependency.

```bash
cuobjdump --list-elf "$EXT"
```

An `sm_80` image is not native Hopper (`sm_90`) code. A matching image alone
would not prove that the kernels are safe or correct. This release builds the
persistent head for SM80 and requires 108 SMs. Its blocks wait for one another
and must be resident together. The batched head also fixes its score grid at
108 blocks. Changing a build flag or using a different FlashInfer cache does
not validate those assumptions. **H100 persistent and batched execution remain
unsupported.** The memory flag never selects or enables a kernel.

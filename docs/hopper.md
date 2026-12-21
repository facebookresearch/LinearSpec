# Experimental H100 support for LinearSpec 4B

This is a correctness-tested path for the dense Qwen3.5-4B LinearSpec draft on **one full H100 96 GB** (SM90, 132 SMs, about 95 GiB visible). It is not a generic switch for Hopper. Other GPU configurations, MIG partitions, other model sizes, the fused batched DFlash and DSpark baselines and the optional memory policy are outside this test. The paper's A100 measurements do not describe H100 performance.

## Before running

Use the [serving environment](setup.md#serving), a CUDA 13 toolkit with `nvcc`, a compatible C++ compiler, Ninja and a writable cache. The device must support cooperative launches. Use a fresh cache for the selected architecture, not a prebuilt A100 extension or an A100-only FlashInfer cache. Set `MODEL`, `DRAFT` and `TOKEN_RANK` as in [local inference](inference.md). Use the multimodal training checkpoint for image inputs.

Set the variable in the server shell only for this test. Without it, the H100 persistent path stays disabled. With it, `--head-backend auto` selects `persistent` for dense Qwen3.5-4B only. It selects `torch` for 2B and 9B even if the variable is still set. The launcher reads the target configuration, not the directory name: 4B and 9B both have 32 layers but differ in hidden width (2,560 vs. 4,096).

Use `--head-backend persistent` explicitly to require the native path. On H100, a 2B or 9B target then fails before SGLang starts. For those targets, omit `--batched` and use `auto` or `torch`; this selects an experimental fallback, not a validated H100 configuration. See the [hardware matrix](../README.md#linearspec-serving-hardware).

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
export LINEAR_SPEC_EXPERIMENTAL_SM90=1
export TORCH_EXTENSIONS_DIR="$(mktemp -d)"
python -m linear_spec.doctor serve
python scripts/checks/serving.py
```

Resolve installation issues before proceeding. A device match is not a package check. The launcher validates the selected GPU at execution time, not during `--dry-run`. Start with [kernel checks](gpu_checks.md) before launching a server:

```bash
python scripts/checks/batched_gdn.py --target "$MODEL" --draft "$DRAFT" \
  --token-rank "$TOKEN_RANK" --cap 4 --longest 4097
```

Use `--mrope` on this check to exercise mixed rotary offsets. It does not run the vision encoder. For a live server, start with a short context and small request limit:

```bash
python -m linear_spec.runtime.serve --method linearspec \
  --head-backend persistent --target "$MODEL" --draft "$DRAFT" \
  --token-rank "$TOKEN_RANK" --context-length 4096 \
  --mem-fraction-static 0.62 --max-running-requests 4 --batched
```

Omit `--batched` for per-request persistent replay. Add `--multimodal` for [image-conditioned generation](batched_mm.md), including when launching the plain baseline. Submit overlapping requests, confirm the log reports a live batched draft with `graph=True` and [compare verified output tokens](inference.md#check-greedy-parity) to `plain` before measuring throughput. For longer inputs increase the context limit to fit the expanded prompt, generation and verification block. Unset `LINEAR_SPEC_EXPERIMENTAL_SM90` when done.

## What was checked

The native persistent kernel uses a cooperative grid. The host checks native code, shared-memory demand and occupancy before launching, because the blocks wait on one another. The batched kernel sizes its scoring grid, intermediate storage and reduction from the same SM count. Native `sm_90` images were verified for both heads.

In a small greedy check, six synthetic text prompts and six one- or two-image prompts were run against plain decoding, per-request replay and batched drafting. The text runs matched 192 output token IDs per method and the image runs matched 144 per method, with matching stop reasons. Both batched runs observed a live batch of four. This checks a specific setup, not arbitrary checkpoints, larger batches, long-context stability or speed. The test used SGLang 0.5.21 with stable `cuda-tile==1.6.0`; this [does not satisfy the exact dependency pin](setup.md#serving).

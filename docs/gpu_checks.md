# GPU checks before benchmarking

The three scripts below test different parts of the stack. Run them from the checkout without Python's `-O` flag, with one visible GPU. No script downloads a model or contacts a generation service. A CPU test or a server plan cannot establish kernel correctness.

## Check the serving installation

Start in the [dedicated serving environment](setup.md#serving), not the training environment. Use absolute paths in `PYTHONPATH` so spawned workers import the same checkout.

```bash
export PYTHONPATH="$PWD/src" HF_HUB_OFFLINE=1
python scripts/checks/serving.py
```

This checks transitive requirements with `pip check`, exact versions and device geometry with `linear_spec.doctor`, then the imported worker hooks, a native BF16 operation and the SGLang dummy-draft loader in isolated processes. A missing or skipped loader test fails the check. Require `ok: true`; a successful CUDA operation does not resolve a dependency conflict. The probe does not start a server or prove that a particular checkpoint fits. For the experimental PyTorch head use `--head-backend torch`. This does **not** enable the persistent or batched kernels on other GPUs.

## Test fused baselines without checkpoints

```bash
python scripts/checks/batched_baselines.py --max-batch 4 --vocab 248320
```

Use a full A100 for the baseline check. Only the LinearSpec check below supports [experimental H100 96 GB execution](hopper.md). This script synthesizes weights, a page table, history and two representative layers (windowed and full attention). It runs the real fused DFlash and DSpark draft code, not a target verifier. It compares eager logits and proposals to batch-one replay and checks CUDA graph proposals after changing only one row and permuting the batch. The smaller default vocabulary uses less memory. Start at batch four before increasing the cap.

## Test the 4B LinearSpec kernels

Supply the local target, trained draft and response-token ranking from the [inference guide](inference.md). This test generates **random** paged KV, convolution history and recurrent state. It is not testing output quality. It JIT-compiles the pointer kernels and captures graphs by default.

```bash
python scripts/checks/batched_gdn.py --target "$MODEL" --draft "$DRAFT" \
  --token-rank "$TOKEN_RANK" --cap 4 --longest 2049
python scripts/checks/batched_gdn.py --target "$MODEL" --draft "$DRAFT" \
  --token-rank "$TOKEN_RANK" --cap 16 --longest 32769 --mrope
```

`--mrope` mixes different text-suffix rotary offsets. It does not run a vision encoder. `--cap 32 --longest 131072` exercises a larger mixed batch with one long prefix and can use substantial memory. `--eager` skips graph capture and cannot establish graph parity.

The check requires unchanged committed state, no writes outside live verification slots, permutation invariance and exact graph/eager equality at fixed shape. It also compares the batched kernels to serial replay with **test-only** per-request projection arithmetic, including all 15 pointer gates. `production vs replay differing rows` counts requests with any different proposal under the actual stacked projections. It can be nonzero even on a passing run. Do not treat this count as target token mismatches.

Finally, use [a local sweep](sweep.md) or [greedy parity](inference.md#check-greedy-parity) to compare **verified** output tokens and stop reasons against `plain`. Test text and [image-conditioned prompts](batched_mm.md) separately. Record the actual live batch size, GPU, package versions, memory settings and workload. Correctness checks are not throughput measurements.

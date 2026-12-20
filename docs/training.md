# Training on local captures

Install the training dependencies in [setup](setup.md), then run the commands
below from the repository root. All inputs are local: a dense Qwen3.5 target
with its tokenizer, `config.json` and safetensors, a directory of training
captures, and (for a fresh LinearSpec draft) a fitted entry projection. No
checkpoint, dataset, or fitted initialization ships with this code.

## Choose a recipe and capture the right layers

The keys below refer to [`configs/e3/arms.json`](../configs/e3/arms.json).
Layer IDs are zero-based **inputs** of decoder layers, before the input norm.
Use the same target for capture, fitting, training and evaluation. Split the
documents before capture and use only the training split for fitting.

| Target | LinearSpec key | Capture IDs |
| --- | --- | --- |
| Qwen3.5-2B | `tc20_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q2_nh` | `19 20 21 22 23` |
| Qwen3.5-4B | `tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256v3_nh` | `27 28 29 30 31` |
| Qwen3.5-9B | `tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256q9_nh` | `27 28 29 30 31` |

| Target | DFlash key | DSpark key | Capture IDs |
| --- | --- | --- | --- |
| Qwen3.5-2B | `dflash_zlab_q2` | `dspark_zlab_q2` | `2 5 8 11 13 16 19 22` |
| Qwen3.5-4B | `dflash_zlab` | `dspark_zlab` | `2 6 10 14 18 22 26 30` |
| Qwen3.5-9B | `dflash_zlab` | `dspark_zlab_q9` | `2 6 10 14 18 22 26 30` |

The 4B and 9B DFlash runs use the same recipe; the verifier supplies the
hidden and feed-forward widths. The baselines use six DFlash layers with
32 query heads, eight KV heads and head dimension 128. DSpark here is the
paper's reproduction: the same network with a vanilla rank-256 Markov bias
from Speculators. All arms use the full vocabulary and 16 positions per block:
one known anchor followed by 15 supervised slots.

## Example: 4B LinearSpec

Set `MODEL` to the local target directory, `INPUT` to the prepared training
JSONL and `RUN` to a local workspace. Use new paths for the outputs.

```bash
export PYTHONPATH="$PWD/src"
export HF_HUB_OFFLINE=1
python -m linear_spec.data.capture --model "$MODEL" --input "$INPUT" \
  --output "$RUN/captures" --ids 27 28 29 30 31 --device cuda
python scripts/fit_lift.py --model "$MODEL" --captures "$RUN/captures" \
  --output "$RUN/lift.pt" --device cuda
python scripts/train/train.py --model "$MODEL" --captures "$RUN/captures" \
  --arm tc28_0l_ftk_lr1_lag_mkg_tconv_ptr_r3_ml256v3_nh \
  --lift-init "$RUN/lift.pt" --device cuda --epochs 6 --lr 8.5e-4 \
  --max-anchors 64 --ce-rows 256 --output "$RUN/short"
```

For a smoke run, add `--max-steps 1` and use a separate output directory.
For a baseline, recapture using the baseline IDs, change `--arm`, and omit
both fitting and `--lift-init`. See [entry projection fitting](lift.md) for
the training-only fit. An explicit `--mask-token-id` overrides tokenizer
resolution (useful for local synthetic fixtures without a tokenizer).

To continue with local long-context captures of the **same** layers, pass the
saved draft instead of `--arm` and `--lift-init`. This starts a fresh optimizer
and LR schedule, not an exact mid-step resume:

```bash
python scripts/train/train.py --model "$MODEL" --captures "$RUN/long-captures" \
  --init-draft "$RUN/short" --device cuda --epochs 1 --lr 2.8e-4 \
  --output "$RUN/long"
```

## Input and output contracts

Each `*.safetensors` file contains one document and `capture_ids` metadata
encoded as a JSON list in the exact order above. With `T` tokens, `L` layers
and hidden width `H`:

| Tensor | Shape | Meaning |
| --- | --- | --- |
| `token_ids` | `[T]` | Integer input tokens |
| `loss_mask` | `[T]` | Binary token mask: 0 for prompt, 1 for completion |
| `aux_hidden_states` | `[T,L,H]` | Captured residual streams, normally bfloat16 |
| `target_ids` | `[T]` | Verifier argmax **after** each position, not the next observed token |

A supervised anchor at `a` must precede the final 16 tokens. Documents without
such a position are skipped. Slot `j > 0` uses `loss_mask[a+j]` and the label
`target_ids[a+j-1]`. During teacher forcing, the Markov head reads the previous
token and the pointer may only read a successor already present in the prefix.

The output directory contains `config.json` and `model.safetensors`. The
trained lift and its normalization buffers are saved. The frozen token
embedding, verifier head, final norm and prefix-state recomputation weights
are reconstructed from the local target. Reload with
`LinearSpecDraftModel.from_pretrained(draft_dir, verifier=model_dir)` from
`linear_spec.speculators_ext.model`. The saved draft is not a standalone
language model.

## Scope and resource controls

LinearSpec uses a rank-256 projection of the anchor embedding, two attention
layers' previous K/V rows and three previous pre-convolution rows. The three
GDN layers continue the target's recurrent states and convolution histories;
the last attention layer reads the frozen target KV path and adds four lag
heads with eight matches each. The head combines a rank-256 GDN Markov bias
with a gated bigram pointer. The loss is D-PACE-weighted argmax cross-entropy
(`alpha=0.5`) plus 0.1 times the anchor's cosine distance to the first copied
layer's input. Copied trainable parameters use 0.1 times the base learning
rate. Training uses AdamW without weight decay, a cosine schedule with 4%
warmup and no input noise.

This is a single-device reference trainer, not a replication of distributed
batching or throughput. Each update uses one document, shuffled by `--seed`
(default 0). It does not pack documents, generate captures online, or select
a best epoch. The example learning rates are starting points, not a claim
of identical optimization at this batch size. The default is one epoch on
CPU. For real targets use a sufficiently large CUDA device with bfloat16,
FLA and Triton. Reduce `--max-anchors` to bound state and activation memory,
and `--ce-rows` to limit vocabulary projections. Block checkpointing is on
by default. Checkpointed PyTorch CE trades extra computation for bounded
logit memory. `--max-steps` caps the schedule as well as the update count.
For short inputs the inherited attention layer uses masked PyTorch SDPA when the context or the draft queries occupy less than one 128-token tile. This avoids a FlexAttention compilation failure on small CUDA batches. To check outputs and input gradients for those shapes on a GPU, run `python -m pytest -q tests/model/test_short_cuda.py` in the training environment.

CPU is intended for small correctness checks:

```bash
OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 PYTHONPATH=src python -m pytest tests/model
```
